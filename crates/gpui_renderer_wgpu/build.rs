#![allow(clippy::disallowed_methods, reason = "build scripts are exempt")]

#[cfg(feature = "prepared-shaders")]
#[path = "src/wgpu_renderer/sources.rs"]
mod sources;

fn main() {
    // The compiler tracks the WGSL files through include_str! in sources.rs.
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rustc-check-cfg=cfg(prepared_shaders)");
    #[cfg(feature = "prepared-shaders")]
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo::rustc-cfg=prepared_shaders");
        prepare_shaders();
    }
}

#[cfg(feature = "prepared-shaders")]
fn prepare_shaders() {
    use naga::valid::{Capabilities, ValidationFlags, Validator};
    use std::{collections::HashSet, env, fmt::Write as _, fs, path::PathBuf};

    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let mut names = HashSet::new();
    let mut generated =
        String::from("fn prepared_bytes(name: &str) -> &'static [u8] { match name {\n");
    // The dual-source variant is a superset. Compaction removes the extra
    // outputs for every entry except the subpixel text shader.
    for source in [sources::SUBPIXEL_STORAGE, sources::STROKES] {
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(source)));
        let mut validator =
            Validator::new(ValidationFlags::all(), Capabilities::DUAL_SOURCE_BLENDING);
        validator
            .validate(&module)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(source)));
        for entry in &module.entry_points {
            let name = &entry.name;
            assert!(names.insert(name.clone()), "duplicate shader entry {name}");
            let mut stage = module.clone();
            stage.entry_points.retain(|ep| ep.name == *name);
            naga::compact::compact(&mut stage, naga::compact::KeepUnused::No);
            validator
                .validate(&stage)
                .unwrap_or_else(|error| panic!("{name}: {}", error.emit_to_string(source)));
            let bytes = postcard::to_allocvec(&stage).unwrap();
            fs::write(out.join(name), bytes).unwrap();
            writeln!(generated, "{name:?} => include_bytes!({name:?}),").unwrap();
        }
    }
    generated.push_str("_ => panic!(\"unknown shader {name}\") } }");
    fs::write(out.join("prepared.rs"), generated).unwrap();
}
