//! Renderer-agnostic model of a Basilisk scene: frame math, the celestial body
//! table, camera geometry, and the tick-indexed scene store built from `VizMessage`s.
//! Nothing here depends on Vulkan, `ZeroMQ` or file formats.

pub mod bodies;
pub mod camera;
pub mod math;
pub mod scene;
pub mod sun;
