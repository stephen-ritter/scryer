//! A window on the renderer: winit for the window, Vulkan for the showing,
//! egui for the interface drawn over the frame.
//!
//! scryer's real job is to answer image requests over a wire. This crate is for
//! the moments when a person wants to *see* the thing instead: a window that
//! shows each rendered frame as it is produced, with an interface on top of it
//! that drives the same scene assembly the wire drives. The renderer is the same
//! device, the scene path is the same code, and the pixels the wire answers with
//! are unchanged by a window being open — the window copies them, it does not
//! route them.
//!
//! Three pieces:
//!
//! - [`Window`]: the surface, the swapchain, the copy that puts a
//!   [`Frame`][renderer_vk::Frame] on screen, and the present.
//! - [`overlay`]: egui's triangles, blended over that frame.
//! - [`exec`]: the one way this crate submits work and waits for it.
//!
//! # What a window is held to
//!
//! - **The frame is shown as it was rendered.** A window the size of the frame
//!   copies it texel for texel. Only a genuine change of scale resamples, and
//!   the image the wire answers with is a separate render, never a resample of
//!   what is on screen.
//! - **The interface cannot lose the picture.** If egui's triangles fail to
//!   draw, the frame is still shown and the failure is logged. A control room
//!   whose panel vanished should not also go dark.
//! - **Idle costs nothing.** egui says when it next wants a frame; a window
//!   nobody is touching draws nothing until an event arrives.
//! - **Everything is torn down in order, on purpose.** The window holds raw
//!   Vulkan handles and no borrow of the device, so [`Window::destroy`] is
//!   explicit and must run before the renderer goes away.

mod error;
mod exec;
mod overlay;
mod window;

pub use error::GuiError;
pub use window::{device_extensions, instance_extensions, open_renderer, Drawn, Window};
