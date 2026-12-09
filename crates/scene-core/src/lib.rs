//! # scene-core
//!
//! The renderer-agnostic model of a Basilisk scenario: coordinate and
//! attitude math in the simulation's right-handed SI frame, the celestial
//! body dictionary, instrument camera geometry, and the tick-indexed scene
//! store fed by decoded `VizMessage`s.
//!
//! Nothing here knows about Vulkan, `ZeroMQ`, or file formats; a renderer
//! consumes this model, a transport produces it.

pub mod bodies;
pub mod camera;
pub mod math;
pub mod scene;
pub mod sun;
