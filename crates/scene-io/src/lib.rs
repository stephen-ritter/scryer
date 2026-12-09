//! # scene-io
//!
//! Scene *input* files: meshes and, later, the Basilisk visualization
//! recording format (a `.bin` stream of length-prefixed `VizMessage`
//! records written by `vizInterface` when `saveFile` is set).
//!
//! [`obj`] parses Wavefront meshes — the spacecraft format the wire
//! names in `CustomModel.modelPath` — and [`primitives`]/[`builtin`]
//! cover the shapes Vizard draws without a file: named solids and the
//! procedural stand-ins for its AVT-licensed default models. All three
//! are CPU-side and Vulkan-free; upload is the renderer's job.

pub mod builtin;
pub mod obj;
pub mod primitives;

#[cfg(test)]
mod testing;
