//! Host-to-device transfers through a staging buffer, and fenced one-shot submissions.
//!
//! Each submission waits on its own fence, so it completes before any later submit reads it.

use std::time::Duration;

use ash::vk;

use crate::device::{DeviceError, Gpu, GpuBuffer};

/// Longest wait for an upload fence.
pub const UPLOAD_TIMEOUT: Duration = Duration::from_secs(30);

/// Copy `bytes` to the start of host-visible, host-coherent `buffer`.
///
/// # Errors
///
/// [`DeviceError::Vk`] if the memory cannot be mapped.
pub fn write_mapped(gpu: &Gpu, buffer: &GpuBuffer, bytes: &[u8]) -> Result<(), DeviceError> {
    let device = gpu.device();
    let byte_len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    // SAFETY: the caller's buffer is host-visible, coherent and at least `byte_len` long.
    unsafe {
        let mapped = device.map_memory(buffer.memory, 0, byte_len, vk::MemoryMapFlags::empty())?;
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), mapped.cast::<u8>(), bytes.len());
        device.unmap_memory(buffer.memory);
    }
    Ok(())
}

/// A new host-visible buffer of `size` bytes with `usage`, holding `bytes` at its start.
///
/// # Errors
///
/// [`DeviceError::Vk`] on allocation or mapping failure.
pub fn host_buffer_with(
    gpu: &Gpu,
    size: u64,
    usage: vk::BufferUsageFlags,
    bytes: &[u8],
) -> Result<GpuBuffer, DeviceError> {
    let buffer = gpu.create_buffer(
        size,
        usage,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        vk::MemoryPropertyFlags::HOST_CACHED,
    )?;
    match write_mapped(gpu, &buffer, bytes) {
        Ok(()) => Ok(buffer),
        Err(err) => {
            gpu.destroy_buffer(buffer);
            Err(err)
        }
    }
}

/// Copy `bytes` into a new staging buffer; the caller destroys it after the transfer.
///
/// # Errors
///
/// [`DeviceError::Vk`] on allocation or mapping failure.
pub fn fill_staging(gpu: &Gpu, bytes: &[u8]) -> Result<GpuBuffer, DeviceError> {
    let byte_len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    host_buffer_with(gpu, byte_len, vk::BufferUsageFlags::TRANSFER_SRC, bytes)
}

/// Record `record` into a fresh command buffer, submit it, and wait up to `timeout`.
///
/// The command buffer and fence are freed on every path.
///
/// # Errors
///
/// [`DeviceError::Vk`] on allocation, recording or submission failure, with
/// `vk::Result::TIMEOUT` if the fence did not signal in time.
pub fn submit_once(
    gpu: &Gpu,
    command_pool: vk::CommandPool,
    timeout: Duration,
    record: impl FnOnce(&ash::Device, vk::CommandBuffer),
) -> Result<(), DeviceError> {
    let device = gpu.device();
    // SAFETY: the command pool belongs to this device and is live; ash returns one buffer.
    let cb = unsafe {
        device.allocate_command_buffers(&vk::CommandBufferAllocateInfo {
            command_pool,
            level: vk::CommandBufferLevel::PRIMARY,
            command_buffer_count: 1,
            ..Default::default()
        })
    }?[0];
    let result = record_and_wait(device, gpu.queue(), cb, timeout, record);
    // SAFETY: the work has finished, failed, or never started, so the buffer is idle.
    unsafe { device.free_command_buffers(command_pool, &[cb]) };
    result
}

fn record_and_wait(
    device: &ash::Device,
    queue: vk::Queue,
    cb: vk::CommandBuffer,
    timeout: Duration,
    record: impl FnOnce(&ash::Device, vk::CommandBuffer),
) -> Result<(), DeviceError> {
    // SAFETY: `cb` is fresh; everything `record` references is live for the submission.
    unsafe {
        device.begin_command_buffer(
            cb,
            &vk::CommandBufferBeginInfo {
                flags: vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
                ..Default::default()
            },
        )?;
        record(device, cb);
        device.end_command_buffer(cb)?;
    }
    // SAFETY: the device is live.
    let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }?;
    let submit = vk::SubmitInfo {
        command_buffer_count: 1,
        p_command_buffers: std::ptr::from_ref(&cb),
        ..Default::default()
    };
    // SAFETY: cb is recorded, the fence is unsignalled, and the queue is this device's.
    let waited = unsafe { device.queue_submit(queue, &[submit], fence) }.and_then(|()| {
        // SAFETY: the fence was submitted above and nothing else uses it.
        unsafe {
            device.wait_for_fences(
                &[fence],
                true,
                u64::try_from(timeout.as_nanos()).unwrap_or(u64::MAX),
            )
        }
    });
    // SAFETY: the fence has signalled or was never submitted.
    unsafe { device.destroy_fence(fence, None) };
    Ok(waited?)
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
    let byte_len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    let staging = fill_staging(gpu, bytes)?;
    let buffer = match gpu.create_buffer(
        byte_len,
        usage | vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
        vk::MemoryPropertyFlags::empty(),
    ) {
        Ok(buffer) => buffer,
        Err(err) => {
            gpu.destroy_buffer(staging);
            return Err(err);
        }
    };
    let region = vk::BufferCopy { src_offset: 0, dst_offset: 0, size: byte_len };
    let copied = submit_once(gpu, command_pool, UPLOAD_TIMEOUT, |device, cb| {
        // SAFETY: both buffers are live and the copy lies within both allocations.
        unsafe { device.cmd_copy_buffer(cb, staging.buffer, buffer.buffer, &[region]) };
    });
    gpu.destroy_buffer(staging);
    match copied {
        Ok(()) => Ok(buffer),
        Err(err) => {
            gpu.destroy_buffer(buffer);
            Err(err)
        }
    }
}
