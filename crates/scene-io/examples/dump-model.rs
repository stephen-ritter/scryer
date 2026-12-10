//! Write a built-in model out as Wavefront `obj` files: `<stem>.obj`, plus a
//! `<stem>_faceted.obj`/`.mtl` pair with a distinct material per axis-facing
//! side.
//!
//! Files hold true coordinates with no `y` mirror; import-side mirroring is
//! `ObjMesh::mirrored_y`.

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
