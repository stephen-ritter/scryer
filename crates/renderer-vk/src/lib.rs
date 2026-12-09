//! # renderer-vk
//!
//! The Vulkan renderer: headless device ownership, texture and buffer
//! management, the pipeline set (skybox, lit celestial bodies, lit models,
//! atmosphere, depth), offscreen render targets, and synchronous readback.
//!
//! This crate is where the workspace's `unsafe` lives, confined to `ash`
//! device discipline: every raw handle is owned, created and destroyed in
//! documented order, and the public surface is safe.
//!
//! Shaders are WGSL sources under `shaders/`, embedded with
//! `include_str!` and compiled to SPIR-V at renderer startup by naga —
//! no build step, no committed binaries, no drift.

pub mod camera;
mod device;
mod pipeline;
mod shaders;
mod target;
mod texture;
mod uniforms;

use std::time::Duration;

use ash::vk;
use thiserror::Error;

use device::GpuBuffer;
pub use device::{DeviceError, Gpu};
pub use pipeline::PipelineError;
use pipeline::Triangle;
pub use target::{Pass, Target};
pub use texture::Texture;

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

    /// Pipeline construction failed.
    #[error(transparent)]
    Pipeline(#[from] PipelineError),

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
/// pool, the reusable render target, the texture environment, and lazily
/// built pipelines.
pub struct Renderer {
    gpu: Gpu,
    pass: Pass,
    command_pool: vk::CommandPool,
    target: Option<Target>,
    triangle: Option<Triangle>,
    quad: Option<pipeline::TexturedQuad>,
    textures: texture::Env,
    uniforms: uniforms::Env,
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
        let textures = texture::Env::new(&gpu)?;
        let uniforms = uniforms::Env::new(&gpu)?;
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
        Ok(Self {
            gpu,
            pass,
            command_pool,
            target: None,
            triangle: None,
            quad: None,
            textures,
            uniforms,
        })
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
        self.execute(color, width, height, |_, _, _| ())
    }

    /// Render the plumbing triangle over a black clear, in `color`.
    ///
    /// A diagnostic: it proves shaders, fixed-function state, and draw
    /// submission end to end, the same path the scene pipelines use.
    ///
    /// # Errors
    ///
    /// [`RendererError::Pipeline`] if the triangle pipeline fails to
    /// compile, [`RendererError::Device`] on submission failure,
    /// [`RendererError::Timeout`] if the GPU wedges.
    ///
    /// # Panics
    ///
    /// If `width` or `height` is zero.
    pub fn triangle_frame(
        &mut self,
        color: [f32; 4],
        width: u32,
        height: u32,
    ) -> Result<Frame, RendererError> {
        if self.triangle.is_none() {
            self.triangle =
                Some(Triangle::new(&self.gpu, self.pass.render_pass, self.uniforms.layout())?);
        }
        // WGSL has no push constants: the color is a uniform buffer, so
        // this frame owns one set for its duration, released once the
        // fence has passed.
        let mut bytes = [0u8; 16];
        for (chunk, value) in bytes.chunks_exact_mut(4).zip(color) {
            chunk.copy_from_slice(&value.to_le_bytes());
        }
        let buffer = uniforms::buffer_from_bytes(&self.gpu, &bytes)?;
        let set = self.uniforms.bind(&self.gpu, &buffer)?;
        // Move the pipeline out so `execute`'s &mut borrow of self does not
        // collide with the closure's borrow of the pipeline.
        // unwrap: the arm above guarantees Some.
        let triangle = self.triangle.take().expect("triangle ensured above");
        let result = self.execute([0.0, 0.0, 0.0, 1.0], width, height, |device, cb, target| {
            triangle.record(device, cb, set, target.width, target.height);
        });
        self.triangle = Some(triangle);
        self.uniforms.release(&self.gpu, set);
        self.gpu.destroy_buffer(buffer);
        result
    }

    /// Upload an RGBA8 image (`width * height * 4` bytes, top row first)
    /// as a sampled texture, ready to bind into scene draws.
    ///
    /// # Errors
    ///
    /// [`RendererError::Device`] on allocation or upload failure.
    ///
    /// # Panics
    ///
    /// If `rgba.len() != width * height * 4`.
    pub fn upload_texture(
        &mut self,
        rgba: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Texture, RendererError> {
        Ok(texture::upload(&self.gpu, &self.textures, self.command_pool, rgba, width, height)?)
    }

    /// Free a texture uploaded from this renderer.
    pub fn destroy_texture(&mut self, texture: Texture) {
        self::texture::destroy(&self.gpu, &self.textures, texture);
    }

    /// Fill the frame with `texture` (diagnostic: proves sampled draws).
    ///
    /// # Errors
    ///
    /// [`RendererError::Pipeline`] if the quad pipeline fails to compile,
    /// [`RendererError::Device`] on submission failure,
    /// [`RendererError::Timeout`] if the GPU wedges.
    ///
    /// # Panics
    ///
    /// If `width` or `height` is zero.
    pub fn texture_frame(
        &mut self,
        texture: &Texture,
        width: u32,
        height: u32,
    ) -> Result<Frame, RendererError> {
        if self.quad.is_none() {
            self.quad = Some(pipeline::TexturedQuad::new(
                &self.gpu,
                self.pass.render_pass,
                self.textures.layout,
            )?);
        }
        // Move out so execute()'s &mut borrow does not collide with the
        // closure's borrow of the pipeline.
        // unwrap: the arm above guarantees Some.
        let quad = self.quad.take().expect("quad ensured above");
        let result = self.execute([0.0, 0.0, 0.0, 1.0], width, height, |device, cb, target| {
            quad.record(device, cb, texture.set, target.width, target.height);
        });
        self.quad = Some(quad);
        result
    }

    /// The shared single-frame path: target by size, clear pass, an
    /// optional `record` step between pass begin and end, copy to a mapped
    /// buffer, fenced submit, readback.
    fn execute(
        &mut self,
        clear_color: [f32; 4],
        width: u32,
        height: u32,
        record: impl FnOnce(&ash::Device, vk::CommandBuffer, &Target),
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
            vk::ClearValue { color: vk::ClearColorValue { float32: clear_color } },
            vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } },
        ];
        let copy_region = vk::BufferImageCopy {
            buffer_offset: 0,
            // bufferRowLength/bufferImageHeight are in TEXELS; 0/extent
            // means tightly packed. (Bytes here would overrun the buffer
            // by the block size and take the device down as
            // ERROR_DEVICE_LOST.)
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
        // copy reads from; `record` binds only state created against this
        // render pass.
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
            record(device, command_buffer, target);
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

        let result = self.submit_and_readback(command_buffer, &readback, byte_len, width, height);
        self.gpu.destroy_buffer(readback);
        result
    }

    /// Submit one command buffer, wait on a private fence, then copy the
    /// rendered pixels out of `readback`. Cleans up the fence and command
    /// buffer before returning.
    fn submit_and_readback(
        &self,
        command_buffer: vk::CommandBuffer,
        readback: &GpuBuffer,
        byte_len: u64,
        width: u32,
        height: u32,
    ) -> Result<Frame, RendererError> {
        let device = self.gpu.device();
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

        // SAFETY: the fence is idle (signalled or never submitted), and the
        // command buffer's work has completed or never started.
        unsafe {
            device.destroy_fence(fence, None);
            device.free_command_buffers(self.command_pool, &[command_buffer]);
        }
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
        if let Some(triangle) = &self.triangle {
            triangle.destroy(&self.gpu);
        }
        if let Some(quad) = &self.quad {
            quad.destroy(&self.gpu);
        }
        // SAFETY: teardown order pipelines, command pool, render pass, and
        // the descriptor environments before the device; Gpu's own Drop
        // then kills device and instance. Any cached target's views outlive
        // the sampler they reference until destroy_target above.
        self.uniforms.destroy(&self.gpu);
        self.textures.destroy(&self.gpu);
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

    /// Pixel (x, y) top-left origin as an RGBA reference.
    fn pixel(frame: &Frame, x: u32, y: u32) -> [u8; 4] {
        let i = ((usize::try_from(y).unwrap() * usize::try_from(frame.width).unwrap())
            + usize::try_from(x).unwrap())
            * 4;
        frame.pixels[i..i + 4].try_into().expect("pixel slice")
    }

    fn close(a: [u8; 4], want: [u8; 4]) -> bool {
        a.iter().zip(want).all(|(got, w)| got.abs_diff(w) <= 1)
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
    fn triangle_lands_on_the_clear() {
        let Some(mut renderer) = renderer_or_skip() else {
            return;
        };
        let frame = renderer.triangle_frame([1.0, 0.0, 0.0, 1.0], 64, 64).expect("triangle");
        // The triangle covers the framebuffer center; the top-left corner
        // stays the black clear.
        assert!(
            close(pixel(&frame, 32, 34), [255, 0, 0, 255]),
            "center should be the triangle's red, got {:?}",
            pixel(&frame, 32, 34)
        );
        assert!(
            close(pixel(&frame, 1, 1), [0, 0, 0, 255]),
            "corner should stay cleared, got {:?}",
            pixel(&frame, 1, 1)
        );
    }

    #[test]
    fn solid_texture_maps_exactly() {
        let Some(mut renderer) = renderer_or_skip() else {
            return;
        };
        let red = [200_u8, 40, 60, 255];
        let texture = renderer.upload_texture(&red, 1, 1).expect("upload 1x1");
        let frame = renderer.texture_frame(&texture, 32, 24).expect("textured frame");
        for (index, &byte) in frame.pixels.iter().enumerate() {
            assert!(
                byte.abs_diff(red[index % 4]) <= 1,
                "byte {index}: got {byte}, want {:?}",
                red[index % 4]
            );
        }
        renderer.destroy_texture(texture);
    }

    #[test]
    fn quadrant_texture_lands_in_the_right_corners() {
        let Some(mut renderer) = renderer_or_skip() else {
            return;
        };
        // Row-major 2x2: top row red | green, bottom row blue | white.
        let tex = [
            255, 0, 0, 255, 0, 255, 0, 255, // row 0 (top)
            0, 0, 255, 255, 255, 255, 255, 255, // row 1 (bottom)
        ];
        let texture = renderer.upload_texture(&tex, 2, 2).expect("upload 2x2");
        let frame = renderer.texture_frame(&texture, 64, 64).expect("textured frame");
        // Pixel centers inside each quadrant, away from the blend band on
        // the texture's mid lines; bilinear keeps them within ~3 %.
        let samples = [
            ((16_u32, 16_u32), [255_u8, 0, 0, 255]),
            ((48, 16), [0, 255, 0, 255]),
            ((16, 48), [0, 0, 255, 255]),
            ((48, 48), [255, 255, 255, 255]),
        ];
        for ((x, y), want) in samples {
            let got = pixel(&frame, x, y);
            for (byte, w) in got.iter().zip(want) {
                assert!(byte.abs_diff(w) <= 12, "({x},{y}): got {got:?}, want {want:?}");
            }
        }
        renderer.destroy_texture(texture);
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
