//! Write a model out as a Wavefront `obj`, so the reference renderer can draw
//! the SAME spacecraft scryer does.
//!
//! ```text
//! cargo run -p scene-io --example dump-model -- bskSat target/models/scryer_bsk_sat
//! ```
//!
//! Two files come out of `<stem>`: the plain `obj`, and an `obj` plus `mtl`
//! whose six axis-facing materials are painted distinctly
//! (`face_pz` red, `face_nz` cyan and so on). The plain pair answers "does the
//! reference lose a closed box's array when its back is turned"; the painted
//! pair answers "which face is that, in this frame" — which neither renderer
//! can say about flat grey, and which the yard's back-lit half turns entirely
//! on.
//!
//! No `y` mirror is applied. Both renderers mirror an `obj` at import — the
//! convention is measured, see `ObjMesh::mirrored_y` — so a file written in
//! true coordinates lands the same way in each, and the un-mirrored file is
//! also the honest thing to hand to a person.

use std::path::Path;
use std::{env, fs, io, process};

fn main() -> io::Result<process::ExitCode> {
    let args: Vec<String> = env::args().skip(1).collect();
    let [key, stem] = args.as_slice() else {
        eprintln!("usage: dump-model <bskSat|6USat|3USat> <output stem, no extension>");
        return Ok(process::ExitCode::FAILURE);
    };
    let Some(mesh) = scene_io::builtin::builtin(&key.to_ascii_lowercase()) else {
        eprintln!("error: no built-in model named {key}");
        return Ok(process::ExitCode::FAILURE);
    };
    if let Some(parent) = Path::new(stem).parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(format!("{stem}.obj"), mesh.to_obj())?;
    let (faceted, palette) = mesh.to_obj_faceted(&format!("{stem}_faceted"));
    fs::write(format!("{stem}_faceted.obj"), faceted)?;
    fs::write(format!("{stem}_faceted.mtl"), palette)?;
    let [x, y, z] = extents(&mesh);
    println!(
        "{stem}.obj and {stem}_faceted.obj: {} triangles, {:.2} x {:.2} x {:.2} m",
        mesh.indices.len() / 3,
        x,
        y,
        z
    );
    Ok(process::ExitCode::SUCCESS)
}

fn extents(mesh: &scene_io::obj::ObjMesh) -> [f64; 3] {
    let (lo, hi) = (mesh.bounds_min().unwrap_or([0.0; 3]), mesh.bounds_max().unwrap_or([0.0; 3]));
    [f64::from(hi[0] - lo[0]), f64::from(hi[1] - lo[1]), f64::from(hi[2] - lo[2])]
}
