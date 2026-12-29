//! One process per configuration. See script/stroke-board for the comparison driver.
#[cfg(target_os = "linux")]
#[path = "stroke_board/linux.rs"]
mod linux;

fn main() -> anyhow::Result<()> {
    #[cfg(target_os = "linux")]
    linux::run()?;
    Ok(())
}
