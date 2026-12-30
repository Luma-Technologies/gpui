//! Storage-buffer shaders shared by the build script and the WGSL fallback.

/// Subpixel text rendering requires dual-source blending, so it gets its own variants.
pub(super) const SUBPIXEL_STORAGE: &str = concat!(
    "enable dual_source_blending;\n",
    include_str!("../shaders_common.wgsl"),
    include_str!("../shaders.wgsl"),
    include_str!("../shaders_storage.wgsl"),
    include_str!("../shaders_subpixel.wgsl"),
);

pub(super) const STROKES: &str = concat!(
    include_str!("../shaders_common.wgsl"),
    include_str!("../strokes.wgsl"),
);
