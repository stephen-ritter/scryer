//! One-shot command submission.

use std::time::Duration;

use ash::vk;
use renderer_vk::{GpuBuffer, Handles};

use crate::error::GuiError;

/// How long a one-shot submission may take before it is reported as a timeout.
const SUBMIT_BUDGET: Duration = Duration::from_secs(30);

/// Record `work` into a fresh command buffer, submit it, and block until it finishes.
pub fn run(
    h: &Handles<'_>,
    pool: vk::CommandPool,
    work: impl FnOnce(&ash::Device, vk::CommandBuffer),
) -> Result<(), GuiError> {
    let device = h.device;
    let cmd = command(h, pool)?;
    // SAFETY: `cmd` is fresh; everything `work` records is live for the submission.
    unsafe {
        device.begin_command_buffer(
            cmd,
            &vk::CommandBufferBeginInfo {
                flags: vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
                ..Default::default()
            },
        )?;
        work(device, cmd);
        device.end_command_buffer(cmd)?;
    }
    // SAFETY: the fence is private to this call.
    let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }?;
    let submit = vk::SubmitInfo {
        command_buffer_count: 1,
        p_command_buffers: std::ptr::from_ref(&cmd),
        ..Default::default()
    };
    // SAFETY: the command buffer is executable and the queue belongs to this device.
    unsafe { device.queue_submit(h.queue, &[submit], fence) }?;
    // SAFETY: the fence was submitted on this device and nothing else holds it.
    let done = unsafe {
        device.wait_for_fences(
            std::slice::from_ref(&fence),
            true,
            u64::try_from(SUBMIT_BUDGET.as_nanos()).unwrap_or(u64::MAX),
        )
    };
    // SAFETY: the work has finished or never started, so fence and buffer are idle.
    unsafe {
        device.destroy_fence(fence, None);
        device.free_command_buffers(pool, &[cmd]);
    }
    match done {
        Ok(()) => Ok(()),
        Err(vk::Result::TIMEOUT) => Err(GuiError::Timeout(SUBMIT_BUDGET)),
        Err(other) => Err(GuiError::Device(other.into())),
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
    buffers.into_iter().next().ok_or(GuiError::Vk(vk::Result::ERROR_INITIALIZATION_FAILED))
}

/// Transition a single-mip colour `image` from `old` to `new`, ordering `src` before `dst`.
#[allow(clippy::too_many_arguments, reason = "a barrier is eight facts by nature")]
pub fn image_barrier(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    src: vk::PipelineStageFlags,
    dst: vk::PipelineStageFlags,
    src_access: vk::AccessFlags,
    dst_access: vk::AccessFlags,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
) {
    // SAFETY: `image` is live and in `old` layout when this is recorded.
    unsafe {
        device.cmd_pipeline_barrier(
            cmd,
            src,
            dst,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[vk::ImageMemoryBarrier {
                src_access_mask: src_access,
                dst_access_mask: dst_access,
                old_layout: old,
                new_layout: new,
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
