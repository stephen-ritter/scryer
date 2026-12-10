//! A window on the renderer: a winit window shown through Vulkan, with an
//! egui interface blended over the frame.
//!
//! The window copies the renderer's finished frames; wire answers are unaffected
//! by a window being open. [`Window::destroy`] is explicit because the window
//! holds raw Vulkan handles and must go before the renderer does.

mod error;
mod exec;
mod overlay;
mod window;

pub use error::GuiError;
pub use window::{device_extensions, instance_extensions, open_renderer, Drawn, Window};
