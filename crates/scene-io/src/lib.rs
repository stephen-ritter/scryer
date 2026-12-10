//! Scene input files: Wavefront `obj` meshes, the `mtl` materials they name,
//! and built-in solids requested by name. Parsing is CPU-side; upload is the
//! renderer's job.

pub mod builtin;
pub mod mtl;
pub mod obj;
pub mod primitives;

#[cfg(test)]
mod testing;
