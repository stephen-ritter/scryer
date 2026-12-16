//! One error type for a window on the renderer.

use thiserror::Error;

use renderer_vk::{shaders::ShaderError, DeviceError};

/// Why a window could not be opened, or a frame could not be shown.
#[derive(Debug, Error)]
pub enum GuiError {
    /// The Vulkan loader, an allocation, or the device itself failed.
    #[error(transparent)]
    Device(#[from] DeviceError),

    /// The interface shader failed to compile or load.
    #[error(transparent)]
    Shader(#[from] ShaderError),

    /// The renderer itself could not be opened or used.
    #[error(transparent)]
    Renderer(#[from] renderer_vk::RendererError),

    /// Vulkan cannot create a surface for this window.
    #[error("Vulkan cannot make a surface for this window: {0:?}")]
    Surface(ash::vk::Result),

    /// The windowing system gave no handle for the window or its display.
    #[error("the window system gave no window handle: {0}")]
    WindowHandle(#[from] raw_window_handle::HandleError),

    /// The surface exists but this queue cannot present to it.
    #[error("this device's queue cannot present to this window")]
    NoPresentation,

    /// The surface offers no image format.
    #[error("this window offers no Vulkan image format")]
    NoFormat,

    /// The driver refused the swapchain.
    #[error("swapchain creation failed: {0:?}")]
    Swapchain(ash::vk::Result),

    /// The driver refused to show an image.
    #[error("presenting failed: {0:?}")]
    Present(ash::vk::Result),

    /// A submission did not finish.
    #[error("the window's work did not finish within {0:?}")]
    Timeout(std::time::Duration),

    /// egui drew with a texture it never uploaded.
    #[error("the interface drew with texture {0:?}, which was never uploaded")]
    UnknownTexture(egui::TextureId),

    /// egui asked for a texture wider or taller than a Vulkan image can be.
    #[error("the interface asked for a {0}x{1} texture, larger than Vulkan allows")]
    TextureTooLarge(usize, usize),

    /// A Vulkan call reported success but returned no handle.
    #[error("Vulkan returned no {0}")]
    NoHandle(&'static str),

    /// Anything else the driver reported.
    #[error("window Vulkan call failed: {0:?}")]
    Vk(ash::vk::Result),
}

impl From<ash::vk::Result> for GuiError {
    fn from(result: ash::vk::Result) -> Self {
        Self::Vk(result)
    }
}
