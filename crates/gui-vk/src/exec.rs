//! One-shot command submission.

use std::time::Duration;

use ash::vk;
use renderer_vk::{DeviceError, GpuBuffer, Handles};

use crate::error::GuiError;

/// How long a one-shot submission may take before it is reported as a timeout.
const SUBMIT_BUDGET: Duration = Duration::from_secs(30);

/// Record `work` into a fresh command buffer, submit it, and block until it finishes.
pub fn run(
    h: &Handles<'_>,
    pool: vk::CommandPool,
    work: impl FnOnce(&ash::Device, vk::CommandBuffer),
) -> Result<(), GuiError> {
    match renderer_vk::submit_once(h.gpu(), pool, SUBMIT_BUDGET, work) {
        Ok(()) => Ok(()),
        Err(DeviceError::Vk(vk::Result::TIMEOUT)) => Err(GuiError::Timeout(SUBMIT_BUDGET)),
        Err(other) => Err(other.into()),
    }
}

/// A host-visible, host-coherent buffer of `size` bytes.
pub fn host_buffer(
    h: &Handles<'_>,
    size: u64,
    usage: vk::BufferUsageFlags,
) -> Result<GpuBuffer, crate::error::GuiError> {
    Ok(h.gpu().create_buffer(
        size,
        usage,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        vk::MemoryPropertyFlags::empty(),
    )?)
}

/// One fresh primary command buffer from `pool`.
///
/// # Errors
///
/// Returns a [`GuiError`] if allocation fails.
pub fn command(h: &Handles<'_>, pool: vk::CommandPool) -> Result<vk::CommandBuffer, GuiError> {
    // SAFETY: `pool` is live and was made for this device's queue family.
    let buffers = unsafe {
        h.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo {
            command_pool: pool,
            level: vk::CommandBufferLevel::PRIMARY,
            command_buffer_count: 1,
            ..Default::default()
        })?
    };
    buffers.into_iter().next().ok_or(GuiError::NoHandle("command buffer"))
}

/// A layout change of a single-mip colour image, and the work it orders.
#[derive(Clone, Copy, Debug)]
pub struct Transition {
    src_stage: vk::PipelineStageFlags,
    dst_stage: vk::PipelineStageFlags,
    src_access: vk::AccessFlags,
    dst_access: vk::AccessFlags,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
}

impl Transition {
    /// Discard the contents and make the image a copy destination.
    pub const TO_TRANSFER_DST: Self = Self {
        src_stage: vk::PipelineStageFlags::TOP_OF_PIPE,
        dst_stage: vk::PipelineStageFlags::TRANSFER,
        src_access: vk::AccessFlags::empty(),
        dst_access: vk::AccessFlags::TRANSFER_WRITE,
        old: vk::ImageLayout::UNDEFINED,
        new: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
    };

    /// A filled texture, made readable by fragment shaders.
    pub const TRANSFER_DST_TO_SHADER_READ: Self = Self {
        src_stage: vk::PipelineStageFlags::TRANSFER,
        dst_stage: vk::PipelineStageFlags::FRAGMENT_SHADER,
        src_access: vk::AccessFlags::TRANSFER_WRITE,
        dst_access: vk::AccessFlags::SHADER_READ,
        old: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        new: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    };

    /// A blitted swapchain image, handed to the overlay pass.
    pub const TRANSFER_DST_TO_COLOR_ATTACHMENT: Self = Self {
        src_stage: vk::PipelineStageFlags::TRANSFER,
        dst_stage: vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
        src_access: vk::AccessFlags::TRANSFER_WRITE,
        dst_access: vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
        old: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        new: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
    };

    /// A filled image, made ready to be copied or blitted from.
    pub const TRANSFER_DST_TO_TRANSFER_SRC: Self = Self {
        src_stage: vk::PipelineStageFlags::TRANSFER,
        dst_stage: vk::PipelineStageFlags::TRANSFER,
        src_access: vk::AccessFlags::TRANSFER_WRITE,
        dst_access: vk::AccessFlags::TRANSFER_READ,
        old: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        new: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
    };
}

/// Record `transition` of `image`.
pub fn image_barrier(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    transition: Transition,
) {
    // SAFETY: `image` is live and in `transition.old` layout when this is recorded.
    unsafe {
        device.cmd_pipeline_barrier(
            cmd,
            transition.src_stage,
            transition.dst_stage,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[vk::ImageMemoryBarrier {
                src_access_mask: transition.src_access,
                dst_access_mask: transition.dst_access,
                old_layout: transition.old,
                new_layout: transition.new,
                image,
                subresource_range: vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    level_count: 1,
                    layer_count: 1,
                    ..Default::default()
                },
                ..Default::default()
            }],
        );
    }
}
