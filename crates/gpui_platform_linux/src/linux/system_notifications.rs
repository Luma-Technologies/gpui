//! System notifications over the XDG notifications D-Bus interface, via
//! `notify-rust`.

use gpui_util::collections::FxHashMap;
use std::cell::RefCell;
use std::rc::Rc;

use futures::StreamExt as _;
use futures::channel::{mpsc, oneshot}; // GAIA PATCH
use futures::future::{Either, select}; // GAIA PATCH
use gpui::{
    BackgroundExecutor, ForegroundExecutor, SharedString, SystemNotification,
    SystemNotificationResponse, Task,
};

/// The XDG action key invoked when the user activates the notification body
/// rather than a specific action button.
const DEFAULT_ACTION: &str = "default";

type ResponseCallback = Rc<RefCell<Option<Box<dyn FnMut(SystemNotificationResponse)>>>>;

// GAIA PATCH: each outstanding post owns its own close request and acknowledgement.
type Dismissal = oneshot::Sender<()>;

pub(crate) struct SystemNotificationState {
    pending: Vec<(SharedString, oneshot::Sender<Dismissal>)>, // GAIA PATCH
    response_sender: mpsc::UnboundedSender<SystemNotificationResponse>,
    response_receiver: Option<mpsc::UnboundedReceiver<SystemNotificationResponse>>,
    callback: ResponseCallback,
    _response_task: Option<Task<()>>,
}

impl SystemNotificationState {
    pub(crate) fn new() -> Self {
        let (response_sender, response_receiver) = mpsc::unbounded();
        Self {
            pending: Vec::new(), // GAIA PATCH
            response_sender,
            response_receiver: Some(response_receiver),
            callback: Rc::new(RefCell::new(None)),
            _response_task: None,
        }
    }

    pub(crate) fn show(
        &mut self, // GAIA PATCH
        executor: &BackgroundExecutor,
        app_id: Option<&str>,
        app_name: Option<&str>,
        notification: SystemNotification,
    ) {
        let (built, action_ids) = build_notification(app_id, app_name, &notification);

        let sender = self.response_sender.clone();
        let tag = notification.tag;
        // GAIA PATCH: register before delivery so dismissal also covers an in-flight Notify.
        let mut dismiss = self.track(tag.clone());
        executor
            .spawn(async move {
                if !matches!(dismiss.try_recv(), Ok(None)) {
                    return;
                }
                let handle = match built.show_async().await {
                    Ok(handle) => handle,
                    Err(error) => {
                        log::warn!("failed to show system notification: {error}");
                        return;
                    }
                };
                // Both futures borrow the same handle, keeping the original D-Bus connection.
                let action = async {
                    use notify_rust::NotificationResponse;
                    let mut response = None;
                    handle
                        .wait_for_action_async(|event| {
                            response = match event {
                                NotificationResponse::Default => Some(None),
                                NotificationResponse::Action(key) => {
                                    response_action_id(key, &action_ids)
                                }
                                NotificationResponse::Closed(_)
                                | NotificationResponse::Reply(_) => None,
                            };
                        })
                        .await;
                    response
                };
                match select(dismiss, std::pin::pin!(action)).await {
                    Either::Left((Ok(done), _)) => {
                        handle.close_async().await;
                        done.send(()).ok();
                    }
                    Either::Right((Some(action_id), _request)) => {
                        sender
                            .unbounded_send(SystemNotificationResponse { tag, action_id })
                            .ok();
                        // Some daemons leave the alert visible after ActionInvoked.
                        handle.close_async().await;
                    }
                    Either::Left((Err(_), _)) | Either::Right((None, _)) => {}
                }
            })
            .detach();
    }

    fn track(&mut self, tag: SharedString) -> oneshot::Receiver<Dismissal> {
        self.pending.retain(|(_, request)| !request.is_canceled());
        let (request, dismiss) = oneshot::channel();
        self.pending.push((tag, request));
        dismiss
    }

    pub(crate) fn dismiss(&mut self, executor: &BackgroundExecutor, tag: &str) -> Task<()> {
        // Send synchronously. Dropping the returned task only stops waiting for completion.
        let mut replies = Vec::new();
        for (_, request) in self.pending.extract_if(.., |(key, _)| key.as_ref() == tag) {
            let (done, reply) = oneshot::channel();
            if request.send(done).is_ok() {
                replies.push(reply);
            }
        }
        executor.spawn(async move {
            for reply in replies {
                reply.await.ok();
            }
        })
    }

    pub(crate) fn on_response(
        &mut self,
        executor: &ForegroundExecutor,
        callback: Box<dyn FnMut(SystemNotificationResponse)>,
    ) {
        *self.callback.borrow_mut() = Some(callback);

        // GAIA PATCH: forward background responses to the callback on the main thread.
        if let Some(mut receiver) = self.response_receiver.take() {
            let callback = self.callback.clone();
            self._response_task = Some(executor.spawn(async move {
                while let Some(response) = receiver.next().await {
                    // Take the callback out for the call: it may re-enter the
                    // platform or replace itself.
                    let taken = callback.borrow_mut().take();
                    if let Some(mut taken) = taken {
                        taken(response);
                        callback.borrow_mut().get_or_insert(taken);
                    }
                }
            }));
        }
    }
}

fn build_notification(
    app_id: Option<&str>,
    app_name: Option<&str>,
    notification: &SystemNotification,
) -> (notify_rust::Notification, FxHashMap<String, SharedString>) {
    let mut builder = notify_rust::Notification::new();
    if let Some(app_id) = app_id.filter(|id| !id.is_empty()) {
        builder.hint(notify_rust::Hint::DesktopEntry(app_id.to_string()));
    }
    if let Some(app_name) = app_name.filter(|name| !name.is_empty()) {
        builder.appname(app_name);
    }
    builder
        .summary(&notification.title)
        .body(&notification.body)
        .action(DEFAULT_ACTION, DEFAULT_ACTION);
    let mut action_ids = FxHashMap::default();
    for (index, action) in notification.actions.iter().enumerate() {
        let transport_id = format!("gpui-action-{index}");
        builder.action(&transport_id, &action.label);
        action_ids.insert(transport_id, action.id.clone());
    }
    (builder.finalize(), action_ids)
}

fn response_action_id(
    transport_id: &str,
    action_ids: &FxHashMap<String, SharedString>,
) -> Option<Option<SharedString>> {
    if transport_id == DEFAULT_ACTION {
        Some(None)
    } else {
        action_ids.get(transport_id).cloned().map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // GAIA PATCH: a later post may reuse a tag while the first close is in flight.
    #[gpui::test]
    async fn dismissal_targets_only_existing_posts_with_the_tag(executor: BackgroundExecutor) {
        let mut state = SystemNotificationState::new();
        let first = state.track("thread".into());
        let mut other = state.track("other".into());
        let mut completion = state.dismiss(&executor, "thread");
        let mut next = state.track("thread".into());
        let done = first.await.unwrap();
        assert!(futures::poll!(&mut completion).is_pending());
        done.send(()).unwrap();
        completion.await;
        assert!(other.try_recv().unwrap().is_none());
        drop(state.dismiss(&executor, "thread"));
        assert!(next.try_recv().unwrap().is_some());
        assert!(other.try_recv().unwrap().is_none());
    }

    #[test]
    fn caller_action_ids_do_not_collide_with_transport_action_ids() {
        let action_ids = FxHashMap::from_iter([
            ("gpui-action-0".to_string(), SharedString::from("default")),
            ("gpui-action-1".to_string(), SharedString::from("__closed")),
        ]);

        assert_eq!(response_action_id(DEFAULT_ACTION, &action_ids), Some(None));
        assert_eq!(
            response_action_id("gpui-action-0", &action_ids),
            Some(Some("default".into()))
        );
        assert_eq!(
            response_action_id("gpui-action-1", &action_ids),
            Some(Some("__closed".into()))
        );
        assert_eq!(response_action_id("unknown", &action_ids), None);
    }

    #[test]
    fn desktop_entry_hint_is_set_from_app_id() {
        let notification = SystemNotification {
            tag: "test-tag".into(),
            title: "Title".into(),
            body: "Body".into(),
            actions: Vec::new(),
        };

        let (built, _) = build_notification(Some("dev.zed.Zed"), Some("Zed"), &notification);
        assert!(
            built
                .hints
                .contains(&notify_rust::Hint::DesktopEntry("dev.zed.Zed".to_string()))
        );
        assert_eq!(built.appname, "Zed");

        let (without_id, _) = build_notification(None, Some("Zed"), &notification);
        assert!(
            !without_id
                .hints
                .iter()
                .any(|hint| matches!(hint, notify_rust::Hint::DesktopEntry(_)))
        );

        let (empty_id, _) = build_notification(Some(""), Some("Zed"), &notification);
        assert!(
            !empty_id
                .hints
                .iter()
                .any(|hint| matches!(hint, notify_rust::Hint::DesktopEntry(_)))
        );
    }
}
