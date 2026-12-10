//! # scene-io
//!
//! Scene *input* files: meshes and, later, the Basilisk visualization
//! recording format (a `.bin` stream of length-prefixed `VizMessage`
//! records written by `vizInterface` when `saveFile` is set).
//!
//! [`obj`] parses Wavefront meshes — the spacecraft format the wire
//! names in `CustomModel.modelPath` — and [`mtl`] parses the paint those files
//! name for themselves. [`primitives`]/[`builtin`]
//! cover the shapes it asks for without a file: named solids and the
//! procedural stand-ins for the dictionary's default models. All of them are
//! CPU-side and Vulkan-free; upload is the renderer's job.

pub mod builtin;
pub mod mtl;
pub mod obj;
pub mod primitives;

#[cfg(test)]
mod testing;
