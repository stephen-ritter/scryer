//! A winit window that presents renderer frames through Vulkan with an egui overlay.
//!
//! [`Window::destroy`] must run before the renderer is dropped: the window holds raw
//! Vulkan handles on the renderer's device.

mod error;
mod exec;
mod overlay;
mod window;

pub use error::GuiError;
pub use window::{device_extensions, instance_extensions, open_renderer, Drawn, Window};
