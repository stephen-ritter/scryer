//! # renderer-vk
//!
//! The Vulkan renderer: headless device ownership, texture and buffer
//! management, the pipeline set (skybox, lit celestial bodies, lit models,
//! atmosphere, depth), offscreen render targets, and synchronous readback.
//!
//! This crate is where the workspace's `unsafe` lives, confined to `ash`
//! device discipline: every raw handle is owned, created and destroyed in
//! documented order, and the public surface is safe.

mod device;
mod target;

use std::time::Duration;

use ash::vk;
use thiserror::Error;

pub use device::{DeviceError, Gpu};
pub use target::{Pass, Target};

/// One rendered image, RGBA8, row-major from the top-left.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    /// Image width [px].
    pub width: u32,
    /// Image height [px].
    pub height: u32,
    /// `width * height * 4` bytes: `(R, G, B, A)` per pixel, top row first.
    pub pixels: Vec<u8>,
}

/// Errors from rendering.
#[derive(Debug, Error)]
pub enum RendererError {
    /// Device bring-up or allocation failed.
    #[error(transparent)]
    Device(#[from] DeviceError),

    /// The GPU did not finish a frame within the budget.
    #[error("GPU did not complete the frame within {0:?}")]
    Timeout(Duration),
}

impl From<vk::Result> for RendererError {
    fn from(value: vk::Result) -> Self {
        Self::Device(value.into())
    }
}

/// Per-device renderer state: the GPU, the shared render pass, a command
/// pool, and the reusable render target.
pub struct Renderer {
    gpu: Gpu,
    pass: Pass,
    command_pool: vk::CommandPool,
    target: Option<Target>,
}

/// How long to wait on a single frame before declaring the GPU wedged.
const FRAME_TIMEOUT: Duration = Duration::from_secs(30);

impl Renderer {
    /// Open the headless device. `NoDevice`/`Load` errors are the caller's
    /// cue to fall back or fail loudly; scryer has no software path.
    ///
    /// # Errors
    ///
    /// [`RendererError::Device`] for any loader, device, or Vulkan create
    /// failure.
    pub fn new() -> Result<Self, RendererError> {
        let gpu = Gpu::new(c"scryer")?;
        let pass = Pass::new(&gpu)?;
        let command_pool = unsafe {
            gpu.device().create_command_pool(
                &vk::CommandPoolCreateInfo {
                    queue_family_index: gpu.queue_family(),
                    flags: vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
                    ..Default::default()
                },
                None,
            )
        }?;
        Ok(Self { gpu, pass, command_pool, target: None })
    }

    /// True when a Vulkan device and instance came up; cheap smoke probe.
    pub fn available() -> bool {
        Gpu::new(c"scryer-probe").is_ok()
    }

    /// Render a solid-color frame at `(width, height)`.
    ///
    /// This exercises the full offscreen path the real pipelines use:
    /// target allocation or reuse, a render pass with clear loads, an
    /// image-to-buffer copy, a fenced submit, and mapped readback.
    ///
    /// # Errors
    ///
    /// [`RendererError::Device`] on allocation or submission failure,
    /// [`RendererError::Timeout`] if the GPU does not finish in time.
    ///
    /// # Panics
    ///
    /// If `width` or `height` is zero.
    pub fn clear_frame(
        &mut self,
        color: [f32; 4],
        width: u32,
        height: u32,
    ) -> Result<Frame, RendererError> {
        assert!(width > 0 && height > 0, "frame must have positive size");
        self.ensure_target(width, height)?;
        // unwrap: ensure_target guarantees a target of this exact size.
        let target = self.target.as_ref().expect("target prepared above");

        let device = self.gpu.device();
        let byte_len = u64::from(width) * u64::from(height) * 4;
        let readback = self.gpu.create_buffer(
            byte_len,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::HOST_CACHED,
        )?;

        let command_buffer = {
            let infos = unsafe {
                device.allocate_command_buffers(&vk::CommandBufferAllocateInfo {
                    command_pool: self.command_pool,
                    level: vk::CommandBufferLevel::PRIMARY,
                    command_buffer_count: 1,
                    ..Default::default()
                })
            }?;
            // unwrap: count == 1 requested.
            infos[0]
        };

        let clear_values = [
            vk::ClearValue { color: vk::ClearColorValue { float32: color } },
            vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } },
        ];
        let copy_region = vk::BufferImageCopy {
            buffer_offset: 0,
            // bufferRowLength/bufferImageHeight are in TEXELS; 0/extent
            // means tightly packed. (Bytes here would overrun the buffer
            // by the block size and take the device down with it.)
            buffer_row_length: 0,
            buffer_image_height: 0,
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
            image_extent: vk::Extent3D { width, height, depth: 1 },
        };

        // SAFETY: command_buffer is live from the pool; framebuffer,
        // render pass, images, and buffer are all live for the recorded
        // commands; the render pass's final layout matches the layout the
        // copy reads from.
        unsafe {
            device.begin_command_buffer(command_buffer, &vk::CommandBufferBeginInfo::default())?;
            device.cmd_begin_render_pass(
                command_buffer,
                &vk::RenderPassBeginInfo {
                    render_pass: self.pass.render_pass,
                    framebuffer: target.framebuffer,
                    render_area: vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width, height },
                    },
                    clear_value_count: clear_values.len() as u32,
                    p_clear_values: clear_values.as_ptr(),
                    ..Default::default()
                },
                vk::SubpassContents::INLINE,
            );
            // No draw calls: a clear-only pass, which still proves the
            // attachment plumbing.
            device.cmd_end_render_pass(command_buffer);
            device.cmd_copy_image_to_buffer(
                command_buffer,
                target.color.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                readback.buffer,
                &[copy_region],
            );
            device.end_command_buffer(command_buffer)?;
        }

        let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }?;
        let submit = vk::SubmitInfo {
            command_buffer_count: 1,
            p_command_buffers: std::ptr::from_ref(&command_buffer),
            ..Default::default()
        };
        // SAFETY: the command buffer is recorded and executable; the fence
        // is live; the queue belongs to this device.
        unsafe { device.queue_submit(self.gpu.queue(), &[submit], fence) }?;
        // SAFETY: fence was submitted on this device and nothing else uses
        // it.
        let done = unsafe {
            device.wait_for_fences(
                &[fence],
                true,
                u64::try_from(FRAME_TIMEOUT.as_nanos()).unwrap_or(u64::MAX),
            )
        };
        let result = match done {
            Ok(()) => {
                // SAFETY: memory is HOST_VISIBLE|HOST_COHERENT, the fence
                // has signalled so the copy has landed, and the mapped
                // range matches the allocation.
                let mapped = unsafe {
                    device.map_memory(readback.memory, 0, byte_len, vk::MemoryMapFlags::empty())
                }?;
                // SAFETY: mapped points at byte_len readable bytes.
                let pixels =
                    unsafe { std::slice::from_raw_parts(mapped.cast::<u8>(), byte_len as usize) }
                        .to_vec();
                // SAFETY: paired with the map_memory above; unmap takes no
                // size in Vulkan 1.0.
                unsafe { device.unmap_memory(readback.memory) };
                Ok(Frame { width, height, pixels })
            }
            Err(vk::Result::TIMEOUT) => Err(RendererError::Timeout(FRAME_TIMEOUT)),
            Err(other) => Err(RendererError::Device(other.into())),
        };

        // SAFETY: the fence is idle (signalled or never submitted), and all
        // resources below outlived their last use.
        unsafe {
            device.destroy_fence(fence, None);
            device.free_command_buffers(self.command_pool, &[command_buffer]);
        }
        self.gpu.destroy_buffer(readback);
        result
    }

    /// Grow or replace the cached render target to exactly this size.
    fn ensure_target(&mut self, width: u32, height: u32) -> Result<(), RendererError> {
        if self.target.as_ref().is_some_and(|t| t.width == width && t.height == height) {
            return Ok(());
        }
        if let Some(target) = self.target.take() {
            target::destroy_target(&self.gpu, target);
        }
        self.target = Some(Target::new(&self.gpu, &self.pass.render_pass, width, height)?);
        Ok(())
    }
}

impl Drop for Renderer {
    fn drop(&mut self) {
        let device = self.gpu.device();
        // Wait so no work touches handles about to die.
        let _ = self.gpu.wait_idle();
        if let Some(target) = self.target.take() {
            target::destroy_target(&self.gpu, target);
        }
        // SAFETY: teardown order command pool and render pass before the
        // device; Gpu's own Drop then kills device and instance.
        unsafe {
            device.destroy_command_pool(self.command_pool, None);
            device.destroy_render_pass(self.pass.render_pass, None);
        }
    }
}

impl std::fmt::Debug for Renderer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Renderer").field("target", &self.target).finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bring up a renderer, or skip (pass) on machines without Vulkan.
    fn renderer_or_skip() -> Option<Renderer> {
        match Renderer::new() {
            Ok(renderer) => Some(renderer),
            Err(err) => {
                eprintln!("skipping GPU test: {err}");
                None
            }
        }
    }

    #[test]
    fn clear_roundtrips_through_the_whole_path() {
        let Some(mut renderer) = renderer_or_skip() else {
            return;
        };
        let color = [0.25_f32, 0.5, 0.75, 1.0];
        let frame = renderer.clear_frame(color, 64, 32).expect("clear");
        assert_eq!(frame.width, 64);
        assert_eq!(frame.height, 32);
        assert_eq!(frame.pixels.len(), 64 * 32 * 4);
        // RGBA8 unorm of the clear color, within one quantum of rounding.
        let want = [64_u8, 128, 191, 255];
        for (index, &byte) in frame.pixels.iter().enumerate() {
            let target = want[index % 4];
            assert!(byte.abs_diff(target) <= 1, "pixel byte {index}: got {byte}, want {target}±1");
        }
    }

    #[test]
    fn target_is_reused_and_replaced_by_size() {
        let Some(mut renderer) = renderer_or_skip() else {
            return;
        };
        renderer.clear_frame([1.0, 0.0, 0.0, 1.0], 16, 16).expect("first frame");
        let reused = renderer.target.as_ref().map(|t| (t.width, t.height)).expect("target present");
        renderer.clear_frame([0.0, 0.0, 0.0, 1.0], 16, 16).expect("second frame same size");
        let still = renderer.target.as_ref().map(|t| (t.width, t.height)).expect("target present");
        assert_eq!(reused, still);
        let big = renderer.clear_frame([0.0, 0.0, 0.0, 1.0], 64, 64).expect("third frame bigger");
        assert_eq!((big.width, big.height), (64, 64));
    }
}
