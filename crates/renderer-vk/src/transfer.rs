//! Host-to-device transfers through a staging buffer and a fenced one-shot copy.
//!
//! Each upload waits on its own fence, so it completes before any later submit reads it.

use ash::vk;

use crate::device::{DeviceError, Gpu, GpuBuffer};

/// Longest wait for an upload fence.
const UPLOAD_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// Copy `bytes` into a new staging buffer; the caller destroys it after the transfer.
///
/// # Errors
///
/// [`DeviceError::Vk`] on allocation or mapping failure.
pub fn fill_staging(gpu: &Gpu, bytes: &[u8]) -> Result<GpuBuffer, DeviceError> {
    let device = gpu.device();
    let byte_len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    let staging = gpu.create_buffer(
        byte_len,
        vk::BufferUsageFlags::TRANSFER_SRC,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        vk::MemoryPropertyFlags::HOST_CACHED,
    )?;
    // SAFETY: host-visible coherent memory; the mapped range is exactly `byte_len` bytes.
    unsafe {
        let mapped = device.map_memory(staging.memory, 0, byte_len, vk::MemoryMapFlags::empty())?;
        std::ptr::copy_nonoverlapping(bytes.as_ptr().cast(), mapped, bytes.len());
        device.unmap_memory(staging.memory);
    }
    Ok(staging)
}

/// Create a device-local buffer with `usage` holding a copy of `bytes`.
///
/// # Errors
///
/// [`DeviceError::Vk`] on allocation, recording, or submission failure.
pub fn upload_buffer(
    gpu: &Gpu,
    command_pool: vk::CommandPool,
    bytes: &[u8],
    usage: vk::BufferUsageFlags,
) -> Result<GpuBuffer, DeviceError> {
    let device = gpu.device();
    let byte_len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    let staging = fill_staging(gpu, bytes)?;
    let buffer = gpu.create_buffer(
        byte_len,
        usage | vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
        vk::MemoryPropertyFlags::empty(),
    )?;
    let region = vk::BufferCopy { src_offset: 0, dst_offset: 0, size: byte_len };
    // SAFETY: the command pool belongs to this device and is live.
    let cb = unsafe {
        device.allocate_command_buffers(&vk::CommandBufferAllocateInfo {
            command_pool,
            level: vk::CommandBufferLevel::PRIMARY,
            command_buffer_count: 1,
            ..Default::default()
        })
    }?[0];
    // SAFETY: both buffers are live and the copy lies within both allocations.
    unsafe {
        device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())?;
        device.cmd_copy_buffer(cb, staging.buffer, buffer.buffer, &[region]);
        device.end_command_buffer(cb)?;
    }
    let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }?;
    let submit = vk::SubmitInfo {
        command_buffer_count: 1,
        p_command_buffers: std::ptr::from_ref(&cb),
        ..Default::default()
    };
    // SAFETY: cb recorded, fence live, queue owned by this device.
    unsafe { device.queue_submit(gpu.queue(), &[submit], fence) }?;
    // SAFETY: fence submitted above and used by nobody else.
    let waited = unsafe {
        device.wait_for_fences(
            &[fence],
            true,
            u64::try_from(UPLOAD_TIMEOUT.as_nanos()).unwrap_or(u64::MAX),
        )
    };
    // SAFETY: the fence and command buffer are unused after the wait.
    unsafe {
        device.destroy_fence(fence, None);
        device.free_command_buffers(command_pool, &[cb]);
    }
    waited?;
    gpu.destroy_buffer(staging);
    Ok(buffer)
}
