//! # renderer-vk
//!
//! The Vulkan renderer: headless device ownership, texture and buffer
//! management, the pipeline set (skybox, lit celestial bodies, lit models,
//! atmosphere, depth), offscreen render targets, and synchronous readback.
//!
//! This crate is where the workspace's `unsafe` lives, confined to `ash`
//! device discipline: every raw handle is owned, created and destroyed in
//! documented order, and the public surface is safe.
