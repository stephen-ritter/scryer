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

    /// This window has no Vulkan surface: the platform extension is absent, or
    /// the display is one Vulkan does not speak to.
    #[error("Vulkan cannot make a surface for this window: {0:?}")]
    Surface(ash::vk::Result),

    /// The surface exists but this queue cannot show it. Every desktop driver
    /// presents from its graphics queue; a device that cannot is a device this
    /// window will not work on, and saying so beats a black window.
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

    /// Anything else the driver reported.
    #[error("window Vulkan call failed: {0:?}")]
    Vk(ash::vk::Result),
}

impl From<ash::vk::Result> for GuiError {
    fn from(result: ash::vk::Result) -> Self {
        Self::Vk(result)
    }
}
