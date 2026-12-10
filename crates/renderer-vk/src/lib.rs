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
mod material;
mod mesh;
mod pipeline;
mod planet;
pub mod shaders;
mod sky;
mod target;
mod texture;
mod transfer;
mod uniforms;

use std::time::Duration;

use ash::vk;
use thiserror::Error;

use camera::Mat4;
pub use device::{DeviceError, Gpu, GpuBuffer, GpuImage, Handles};
pub use material::Material;
pub use mesh::{sphere_dp_du, sphere_dp_dv, uv_sphere, Mesh, MeshData};
pub use pipeline::PipelineError;
use pipeline::Triangle;
use planet::Planet;
pub use planet::{haze_cpu, model_matrix, model_matrix_axes, model_matrix_rebased, shade_cpu};
use scene_core::camera::WorldPose;
use scene_core::math::{mat_transpose, Vec3};
use sky::Sky;
pub use sky::{equirect_uv, sample_cpu};
pub use target::{Pass, Target};
pub use texture::{Texture, WrapU};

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
    sky: Option<Sky>,
    planet: Option<Planet>,
    textures: texture::Env,
    uniforms: uniforms::Env,
}

/// How long to wait on a single frame before declaring the GPU wedged.
const FRAME_TIMEOUT: Duration = Duration::from_secs(30);

/// The camera for one scene draw.
#[derive(Clone, Copy, Debug)]
pub struct SceneView<'a> {
    /// Camera placed in the inertial frame.
    pub pose: &'a WorldPose,
    /// Vertical field of view, edge-to-edge [rad].
    pub fov_y_rad: f64,
    /// `(near, far)` depth planes [m].
    pub depth_planes: (f64, f64),
}

/// One mesh instance in a scene frame: a planet, or a spacecraft whose
/// mesh is authored in true meters (scale baked into `model`).
#[derive(Debug)]
pub struct PlanetInstance<'a> {
    /// The body mesh to draw.
    pub mesh: &'a Mesh,
    /// Equirectangular albedo (a 1x1 texture for a flat material).
    pub albedo: &'a Texture,
    /// Optional tangent-space normal map (uploaded `WrapU::Repeat`).
    pub normal: Option<&'a Texture>,
    /// How the surface turns light into a pixel: [`Material::PLANET`] for
    /// a body, [`Material::CRAFT`] for a spacecraft model.
    pub material: Material,
    /// Local-to-camera transform, built with
    /// [`model_matrix_rebased`](model_matrix_rebased): its translation
    /// is the body's position measured from the scene camera, not from
    /// the inertial origin. The renderer draws rebased at the camera
    /// because `f32` coordinates cannot carry both.
    pub model: Mat4,
}

/// Everything one scene frame draws: camera, sun, background sky, and
/// the planet list (drawn in order, depth-resolved).
#[derive(Debug)]
pub struct Scene<'a> {
    /// The observing camera.
    pub view: SceneView<'a>,
    /// Unit inertial direction from the scene toward the sun.
    pub sun_dir: Vec3,
    /// Equirectangular sky panorama, or none for a black background.
    pub sky: Option<&'a Texture>,
    /// Planets to draw after the sky.
    pub planets: Vec<PlanetInstance<'a>>,
}

impl Renderer {
    /// Open the headless device. `NoDevice`/`Load` errors are the caller's
    /// cue to fall back or fail loudly; scryer has no software path.
    ///
    /// # Errors
    ///
    /// [`RendererError::Device`] for any loader, device, or Vulkan create
    /// failure.
    pub fn new() -> Result<Self, RendererError> {
        Self::with_gpu(Gpu::new(c"scryer")?)
    }

    /// The device a window presents through.
    ///
    /// A window needs two things the headless device does not ask for: the
    /// platform's window-surface extension on the *instance*, without which no
    /// surface can exist, and `VK_KHR_swapchain` on the *device*, without which
    /// no image can be shown. Both names come from the windowing layer: this
    /// crate stays out of X11 and Wayland.
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new), plus [`DeviceError::ExtensionMissing`] if the
    /// loader or the chosen device lacks one of the requested names.
    pub fn windowed(
        instance_extensions: &[&std::ffi::CStr],
        device_extensions: &[&std::ffi::CStr],
    ) -> Result<Self, RendererError> {
        Self::with_gpu(Gpu::open(c"scryer", instance_extensions, device_extensions)?)
    }

    /// Everything a device bring-up has to do once the [`Gpu`] itself exists.
    fn with_gpu(gpu: Gpu) -> Result<Self, RendererError> {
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
            sky: None,
            planet: None,
            textures,
            uniforms,
        })
    }

    /// The device handles a window layer presents through. See
    /// [`Handles`]: a window shares this device rather than opening a second one.
    #[must_use]
    pub fn handles(&self) -> Handles<'_> {
        self.gpu.handles()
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
    /// as a sampled texture, ready to bind into scene draws. `wrap`
    /// selects the horizontal addressing: [`WrapU::Repeat`] for
    /// equirectangular content, [`WrapU::Clamp`] for flat images.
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
        wrap: WrapU,
    ) -> Result<Texture, RendererError> {
        Ok(texture::upload(
            &self.gpu,
            &self.textures,
            self.command_pool,
            rgba,
            width,
            height,
            wrap,
        )?)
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

    /// Render the equirectangular `panorama` seen from `pose`, matching
    /// a `fov_y_rad`-vertical camera onto the `width`-by-`height` image.
    ///
    /// Every pixel's inertial ray is reconstructed in the shader from
    /// the camera attitude and the tangent-plane angles; the CPU twins
    /// of that math ([`equirect_uv`] / [`sample_cpu`]) predict any
    /// pixel exactly (within filter rounding).
    ///
    /// # Errors
    ///
    /// [`RendererError::Pipeline`] if the sky pipeline fails to compile,
    /// [`RendererError::Device`] on submission failure,
    /// [`RendererError::Timeout`] if the GPU wedges.
    ///
    /// # Panics
    ///
    /// If `width` or `height` is zero.
    pub fn sky_frame(
        &mut self,
        pose: &WorldPose,
        fov_y_rad: f64,
        panorama: &Texture,
        width: u32,
        height: u32,
    ) -> Result<Frame, RendererError> {
        if self.sky.is_none() {
            self.sky = Some(Sky::new(
                &self.gpu,
                self.pass.render_pass,
                self.uniforms.layout(),
                self.textures.layout,
            )?);
        }
        let bytes = Self::sky_param_bytes(pose, fov_y_rad, width, height);
        let buffer = uniforms::buffer_from_bytes(&self.gpu, &bytes)?;
        let set = self.uniforms.bind(&self.gpu, &buffer)?;
        // Move out so execute()'s &mut borrow does not collide with the
        // closure's borrow of the pipeline.
        // unwrap: the arm above guarantees Some.
        let sky = self.sky.take().expect("sky ensured above");
        let result = self.execute([0.0, 0.0, 0.0, 1.0], width, height, |device, cb, target| {
            sky.record(device, cb, &[set, panorama.set], target.width, target.height);
        });
        self.sky = Some(sky);
        self.uniforms.release(&self.gpu, set);
        self.gpu.destroy_buffer(buffer);
        result
    }

    /// Sky uniform payload for `pose` viewing with `fov_y_rad` onto a
    /// `width`-by-`height` image.
    fn sky_param_bytes(pose: &WorldPose, fov_y_rad: f64, width: u32, height: u32) -> Vec<u8> {
        let tan_y = (fov_y_rad / 2.0).tan();
        let tan_x = tan_y * f64::from(width) / f64::from(height);
        sky::param_bytes(&mat_transpose(&pose.c_cn), [tan_x as f32, tan_y as f32])
    }

    /// Upload mesh data to device-local vertex and index buffers.
    ///
    /// # Errors
    ///
    /// [`RendererError::Device`] on allocation or transfer failure.
    ///
    /// # Panics
    ///
    /// If the vertex list is not a multiple of 12 floats.
    pub fn upload_mesh(&mut self, data: &MeshData) -> Result<Mesh, RendererError> {
        Ok(Mesh::upload(&self.gpu, self.command_pool, data)?)
    }

    /// Free a mesh uploaded from this renderer.
    pub fn destroy_mesh(&mut self, mesh: Mesh) {
        mesh.destroy(&self.gpu);
    }

    /// Render one scene frame: optional equirectangular `sky` first
    /// (background, no depth), then each planet in list order with
    /// depth test and write, Lambert-lit by `sun_dir`.
    ///
    /// Per-object uniform buffers and their descriptor sets live for
    /// exactly this call. The CPU twins of the lighting math
    /// ([`shade_cpu`], [`equirect_uv`] / [`sample_cpu`]) predict pixels
    /// for tests and the parity harness.
    ///
    /// # Errors
    ///
    /// [`RendererError::Pipeline`] if a needed pipeline fails to
    /// compile, [`RendererError::Device`] on submission failure,
    /// [`RendererError::Timeout`] if the GPU wedges.
    ///
    /// # Panics
    ///
    /// If `width` or `height` is zero.
    pub fn render_scene(
        &mut self,
        scene: &Scene<'_>,
        width: u32,
        height: u32,
    ) -> Result<Frame, RendererError> {
        if scene.sky.is_some() && self.sky.is_none() {
            self.sky = Some(Sky::new(
                &self.gpu,
                self.pass.render_pass,
                self.uniforms.layout(),
                self.textures.layout,
            )?);
        }
        if !scene.planets.is_empty() && self.planet.is_none() {
            self.planet = Some(Planet::new(
                &self.gpu,
                self.pass.render_pass,
                self.uniforms.layout(),
                self.textures.layout,
            )?);
        }
        let aspect = f64::from(width) / f64::from(height);
        let view = camera::view_rebased(&scene.view.pose.c_cn);
        let proj = camera::perspective(
            scene.view.fov_y_rad,
            aspect,
            scene.view.depth_planes.0,
            scene.view.depth_planes.1,
        );

        // Uniform buffers + sets, alive for the frame, released after
        // the fence below.
        let mut guards: Vec<(GpuBuffer, vk::DescriptorSet)> = Vec::new();
        let sky_set = if let Some(panorama) = scene.sky {
            let bytes = Self::sky_param_bytes(scene.view.pose, scene.view.fov_y_rad, width, height);
            let buffer = uniforms::buffer_from_bytes(&self.gpu, &bytes)?;
            let set = self.uniforms.bind(&self.gpu, &buffer)?;
            guards.push((buffer, set));
            Some(panorama.set)
        } else {
            None
        };
        let mut planet_sets = Vec::with_capacity(scene.planets.len());
        for body in &scene.planets {
            let bytes = planet::param_bytes(
                &body.model,
                &view,
                &proj,
                scene.sun_dir,
                body.normal.is_some(),
                &body.material,
            );
            let buffer = uniforms::buffer_from_bytes(&self.gpu, &bytes)?;
            let set = self.uniforms.bind(&self.gpu, &buffer)?;
            guards.push((buffer, set));
            planet_sets.push(set);
        }

        // Move pipelines out so execute()'s &mut self borrow does not
        // collide with the closure's borrows.
        let sky_pipe = self.sky.take();
        let planet_pipe = self.planet.take();
        let result = self.execute([0.0, 0.0, 0.0, 1.0], width, height, |device, cb, target| {
            if let (Some(sky), Some((_, sky_uniform)), Some(panorama_set)) =
                (sky_pipe.as_ref(), guards.first(), sky_set)
            {
                sky.record(device, cb, &[*sky_uniform, panorama_set], target.width, target.height);
            }
            if let Some(pipe) = planet_pipe.as_ref() {
                for (body, uniform_set) in scene.planets.iter().zip(&planet_sets) {
                    let normal_set = body.normal.map_or(body.albedo.set, |t| t.set);
                    pipe.record(
                        device,
                        cb,
                        &[*uniform_set, body.albedo.set, normal_set],
                        body.mesh,
                        target.width,
                        target.height,
                    );
                }
            }
        });
        self.sky = sky_pipe;
        self.planet = planet_pipe;
        for (buffer, set) in guards {
            self.uniforms.release(&self.gpu, set);
            self.gpu.destroy_buffer(buffer);
        }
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
        if let Some(sky) = &self.sky {
            sky.destroy(&self.gpu);
        }
        if let Some(planet) = &self.planet {
            planet.destroy(&self.gpu);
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
    use scene_core::math::{mrp_to_dcm, Vec3};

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
        let texture = renderer.upload_texture(&red, 1, 1, WrapU::Clamp).expect("upload 1x1");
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
        let texture = renderer.upload_texture(&tex, 2, 2, WrapU::Clamp).expect("upload 2x2");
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

    /// A gradient panorama: color encodes uv, so any sampled pixel says
    /// which direction it came from.
    fn gradient_panorama(tw: u32, th: u32) -> Vec<u8> {
        let mut tex = vec![0u8; usize::try_from(tw * th * 4).unwrap()];
        for y in 0..th {
            for x in 0..tw {
                let u = (f64::from(x) + 0.5) / f64::from(tw);
                let v = (f64::from(y) + 0.5) / f64::from(th);
                let i = ((usize::try_from(y).unwrap() * usize::try_from(tw).unwrap())
                    + usize::try_from(x).unwrap())
                    * 4;
                tex[i] = (u * 255.0).round() as u8;
                tex[i + 1] = (v * 255.0).round() as u8;
                tex[i + 2] = 64;
                tex[i + 3] = 255;
            }
        }
        tex
    }

    /// The whole sky scenario in one bag: panorama, image size, camera.
    struct SkyRef<'a> {
        tex: &'a [u8],
        tw: u32,
        th: u32,
        width: u32,
        height: u32,
        fov_y_rad: f64,
        c_nc: scene_core::math::Mat3,
    }

    /// CPU reference for the pixel at `(px, py)`: reconstruct the
    /// inertial ray from the camera's tangent-plane angles, rotate into
    /// the inertial frame, and sample the panorama.
    fn cpu_sky_pixel(scene: &SkyRef<'_>, px: u32, py: u32) -> [u8; 4] {
        let (w, h) = (f64::from(scene.width), f64::from(scene.height));
        let x_n = (2.0 * (f64::from(px) + 0.5) / w) - 1.0;
        let y_n = (2.0 * (f64::from(py) + 0.5) / h) - 1.0;
        let tan_y = (scene.fov_y_rad / 2.0).tan();
        let tan_x = tan_y * w / h;
        let d_cam = scene_core::math::Vec3::new(x_n * tan_x, y_n * tan_y, 1.0);
        let (u, v) = equirect_uv(&scene.c_nc.mul_vec(&d_cam));
        sample_cpu(scene.tex, scene.tw, scene.th, u, v)
    }

    #[test]
    fn sky_pixels_match_the_cpu_reference() {
        let Some(mut renderer) = renderer_or_skip() else {
            return;
        };
        let (tw, th) = (32u32, 16u32);
        let tex = gradient_panorama(tw, th);
        let panorama = renderer.upload_texture(&tex, tw, th, WrapU::Repeat).expect("panorama");
        let fov_y = 60f64.to_radians();
        let (w, h) = (48u32, 24u32);

        for sigma in [scene_core::math::Vec3::ZERO, {
            // 90 deg yaw about +y: sigma = e * tan(theta / 4).
            let t = (std::f64::consts::FRAC_PI_2 / 2.0).tan();
            scene_core::math::Vec3::new(0.0, t, 0.0)
        }] {
            let pose = WorldPose { c_cn: mrp_to_dcm(&sigma), r_cn: scene_core::math::Vec3::ZERO };
            let c_nc = mat_transpose(&pose.c_cn);
            let frame = renderer.sky_frame(&pose, fov_y, &panorama, w, h).expect("sky frame");
            let scene = SkyRef { tex: &tex, tw, th, width: w, height: h, fov_y_rad: fov_y, c_nc };
            for (px, py) in [(0u32, 0u32), (23, 11), (47, 23), (10, 3), (37, 20), (24, 12), (5, 22)]
            {
                let want = cpu_sky_pixel(&scene, px, py);
                let got = pixel(&frame, px, py);
                for (byte, wv) in got.iter().zip(want) {
                    assert!(
                        byte.abs_diff(wv) <= 4,
                        "sigma {sigma:?} pixel ({px},{py}): got {got:?}, want {want:?}"
                    );
                }
            }
        }
        renderer.destroy_texture(panorama);
    }

    #[test]
    fn boresight_of_rest_camera_samples_its_forward_uv() {
        let Some(mut renderer) = renderer_or_skip() else {
            return;
        };
        let (tw, th) = (32u32, 16u32);
        let tex = gradient_panorama(tw, th);
        let panorama = renderer.upload_texture(&tex, tw, th, WrapU::Repeat).expect("panorama");
        let pose = WorldPose { c_cn: mrp_to_dcm(&Vec3::ZERO), r_cn: Vec3::ZERO };
        let frame =
            renderer.sky_frame(&pose, 60f64.to_radians(), &panorama, 32, 32).expect("sky frame");
        // Rest camera looks along inertial +z: uv (0.75, 0.5).
        let want = sample_cpu(&tex, tw, th, 0.75, 0.5);
        let got = pixel(&frame, 16, 16);
        for (byte, wv) in got.iter().zip(want) {
            assert!(byte.abs_diff(wv) <= 4, "center: got {got:?}, want {want:?}");
        }
        renderer.destroy_texture(panorama);
    }

    /// A solid-color equirect texture for planet tests.
    fn solid_panorama(width: u32, height: u32, rgba: [u8; 4]) -> Vec<u8> {
        let mut tex = Vec::new();
        for _ in 0..width * height {
            tex.extend_from_slice(&rgba);
        }
        tex
    }

    /// A meters-authored box mesh: six outward-wound faces, the shape a
    /// spacecraft obj loader would hand over.
    fn box_mesh(half: [f32; 3]) -> MeshData {
        let scaled = |c: [f32; 3]| [c[0] * half[0], c[1] * half[1], c[2] * half[2]];
        let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
            (
                [0.0, 0.0, -1.0],
                [[-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [-1.0, 1.0, -1.0]],
            ),
            (
                [0.0, 0.0, 1.0],
                [[1.0, -1.0, 1.0], [-1.0, -1.0, 1.0], [-1.0, 1.0, 1.0], [1.0, 1.0, 1.0]],
            ),
            (
                [-1.0, 0.0, 0.0],
                [[-1.0, -1.0, 1.0], [-1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, 1.0, 1.0]],
            ),
            (
                [1.0, 0.0, 0.0],
                [[1.0, -1.0, -1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, -1.0]],
            ),
            (
                [0.0, -1.0, 0.0],
                [[-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, -1.0, -1.0]],
            ),
            (
                [0.0, 1.0, 0.0],
                [[-1.0, 1.0, -1.0], [1.0, 1.0, -1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0]],
            ),
        ];
        let mut mesh = MeshData { vertices: Vec::new(), indices: Vec::new() };
        for (normal, corners) in faces {
            let base = u32::try_from(mesh.vertices.len() / 12).unwrap();
            for corner in corners {
                mesh.vertices.extend_from_slice(&scaled(corner));
                mesh.vertices.push(1.0);
                mesh.vertices.extend_from_slice(&normal);
                mesh.vertices.push(0.0);
                mesh.vertices.extend_from_slice(&[0.0, 0.0, 0.0, 0.0]);
            }
            mesh.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        mesh
    }

    /// A camera at the origin looking along +z, 60 deg vertical fov.
    fn rest_view(pose: &WorldPose) -> SceneView<'_> {
        SceneView { pose, fov_y_rad: 60f64.to_radians(), depth_planes: (1.0, 100_000.0) }
    }

    #[test]
    fn planet_facing_the_sun_reads_albedo_times_ambient_plus_one() {
        let Some(mut renderer) = renderer_or_skip() else {
            return;
        };
        let albedo_tex = solid_panorama(8, 4, [100, 80, 60, 255]);
        let albedo = renderer.upload_texture(&albedo_tex, 8, 4, WrapU::Repeat).expect("albedo");
        let sphere = renderer.upload_mesh(&uv_sphere(48, 24)).expect("mesh");
        let body = PlanetInstance {
            mesh: &sphere,
            albedo: &albedo,
            normal: None,
            material: Material::PLANET,
            model: model_matrix(&mrp_to_dcm(&Vec3::ZERO), Vec3::new(0.0, 0.0, 1000.0), 100.0),
        };
        // The sun sits behind the camera (toward-sun = view direction),
        // so the visible center is fully lit: albedo * (0.05 + 1).
        let pose = WorldPose { c_cn: mrp_to_dcm(&Vec3::ZERO), r_cn: Vec3::ZERO };
        let scene = Scene {
            view: rest_view(&pose),
            sun_dir: Vec3::new(0.0, 0.0, -1.0),
            sky: None,
            planets: vec![body],
        };
        let frame = renderer.render_scene(&scene, 48, 64).expect("scene frame");

        let shade = Material::PLANET.shade(1.0);
        let want = [
            (100.0 * shade).round() as u8,
            (80.0 * shade).round() as u8,
            (60.0 * shade).round() as u8,
            255,
        ];
        let got = pixel(&frame, 24, 32);
        for (byte, wv) in got.iter().zip(want) {
            assert!(byte.abs_diff(wv) <= 4, "planet center: got {got:?}, want {want:?}");
        }
        // Silhouette radius is about 5.6 px (asin(0.1) over tan 30):
        // 0.7 radii in is still planet, 1.4 radii out is bare clear.
        let inside = pixel(&frame, 28, 32);
        assert!(inside[0] > 50, "inside the limb should be lit: {inside:?}");
        assert_eq!(pixel(&frame, 32, 32), [0, 0, 0, 255], "beyond the limb");
        renderer.destroy_mesh(sphere);
        renderer.destroy_texture(albedo);
    }

    #[test]
    fn a_body_with_air_glows_at_its_limb_and_nowhere_beyond_it() {
        let Some(mut renderer) = renderer_or_skip() else {
            return;
        };
        let albedo_tex = solid_panorama(8, 4, [100, 80, 60, 255]);
        let albedo = renderer.upload_texture(&albedo_tex, 8, 4, WrapU::Repeat).expect("albedo");
        let sphere = renderer.upload_mesh(&uv_sphere(48, 24)).expect("mesh");
        let pose = WorldPose { c_cn: mrp_to_dcm(&Vec3::ZERO), r_cn: Vec3::ZERO };
        let sun = Vec3::new(0.0, 0.0, -1.0);
        let model = model_matrix(&mrp_to_dcm(&Vec3::ZERO), Vec3::new(0.0, 0.0, 1000.0), 100.0);
        let mut draw = |material: Material| {
            let body =
                PlanetInstance { mesh: &sphere, albedo: &albedo, normal: None, material, model };
            let scene =
                Scene { view: rest_view(&pose), sun_dir: sun, sky: None, planets: vec![body] };
            renderer.render_scene(&scene, 48, 64)
        };
        let bare = draw(Material::PLANET).expect("bare scene frame");
        let air = draw(Material::PLANET.with_haze(Some(15.0))).expect("scene frame with air");

        // Under the boresight the surface faces the camera, so the path
        // through the air is the shortest there is: a couple of levels, inside
        // the tolerance the other planet tests already use.
        let centre_bare = pixel(&bare, 24, 32);
        let centre_air = pixel(&air, 24, 32);
        for (bare_byte, air_byte) in centre_bare.iter().zip(centre_air) {
            assert!(
                i16::from(air_byte) - i16::from(*bare_byte) <= 4,
                "face-on Earth should barely change: {centre_bare:?} -> {centre_air:?}"
            );
        }
        // Four pixels out, where the disk is grazed, the same surface has to
        // gain a visible band — Vizard's Earth holds 8-35 levels there.
        let limb_bare = pixel(&bare, 28, 32);
        let limb_air = pixel(&air, 28, 32);
        let gain = f64::from(limb_air[1]) - f64::from(limb_bare[1]);
        assert!(
            limb_bare[1] > 40 && gain > 4.0 && gain < 24.0,
            "grazing Earth: {limb_bare:?} -> {limb_air:?}, gained {gain}"
        );
        // And past the silhouette nothing at all, in either frame: Vizard
        // draws 0.00 luma in a shell around its planets, so a glow that
        // spills into space is wrong however bright it makes the limb.
        for x in 32..48 {
            assert_eq!(pixel(&air, x, 32), pixel(&bare, x, 32), "space at x {x} changed");
            assert_eq!(
                pixel(&air, 47 - x, 32),
                pixel(&bare, 47 - x, 32),
                "space at x {} changed",
                47 - x
            );
        }
        renderer.destroy_mesh(sphere);
        renderer.destroy_texture(albedo);
    }

    #[test]
    fn a_meters_box_draws_its_color_and_occludes_the_planet_behind_it() {
        let Some(mut renderer) = renderer_or_skip() else {
            return;
        };
        // Flat gray material: a 1x1 albedo is a legitimate spacecraft paint.
        let albedo =
            renderer.upload_texture(&[140, 140, 140, 255], 1, 1, WrapU::Repeat).expect("material");
        let craft = renderer.upload_mesh(&box_mesh([2.0, 1.0, 3.0])).expect("box");
        let pose = WorldPose { c_cn: mrp_to_dcm(&Vec3::ZERO), r_cn: Vec3::ZERO };
        let box_at_10 = PlanetInstance {
            mesh: &craft,
            albedo: &albedo,
            normal: None,
            material: Material::CRAFT,
            model: model_matrix(&mrp_to_dcm(&Vec3::ZERO), Vec3::new(0.0, 0.0, 10.0), 1.0),
        };
        // A planet 2 m further out, larger than the box's silhouette, so
        // any pixel that is box gray rather than planet blue proves the
        // depth write and the flat material in one shot.
        let albedo_tex = solid_panorama(4, 2, [40, 80, 200, 255]);
        let planet_albedo =
            renderer.upload_texture(&albedo_tex, 4, 2, WrapU::Repeat).expect("planet albedo");
        let sphere = renderer.upload_mesh(&uv_sphere(48, 24)).expect("mesh");
        let planet = PlanetInstance {
            mesh: &sphere,
            albedo: &planet_albedo,
            normal: None,
            material: Material::PLANET,
            model: model_matrix(&mrp_to_dcm(&Vec3::ZERO), Vec3::new(0.0, 0.0, 12.0), 4.0),
        };
        let scene = Scene {
            view: rest_view(&pose),
            sun_dir: Vec3::new(0.0, 0.0, -1.0),
            sky: None,
            planets: vec![planet, box_at_10],
        };
        let frame = renderer.render_scene(&scene, 48, 64).expect("scene frame");
        // Camera-facing box face: normal toward the sun. A craft surface is
        // lit in linear light and re-encoded, so 140 gray reads well above
        // the 147 a raw multiply would give it.
        let shade = Material::CRAFT.shade(1.0);
        let want = (255.0 * Material::CRAFT.pixel([140.0 / 255.0; 3], shade, 0.0)[0]).round() as u8;
        let got = pixel(&frame, 24, 32);
        for (byte, wv) in got.iter().zip([want, want, want, 255]) {
            assert!(byte.abs_diff(wv) <= 4, "box center: got {got:?}, want {want}");
        }
        // Box half-width 2 m at 10 m: 0.2 rad; tan 30 * 32 px = frame
        // half-width, so x=24 (center) is box, x=40 looks past it and
        // finds the planet's blue (lit, shade 1.05 -> 210 in blue).
        let beyond = pixel(&frame, 40, 32);
        assert!(beyond[2] > 150 && beyond[0] < 90, "planet beside box: {beyond:?}");
        renderer.destroy_mesh(craft);
        renderer.destroy_mesh(sphere);
        renderer.destroy_texture(albedo);
        renderer.destroy_texture(planet_albedo);
    }

    #[test]
    fn a_far_scene_draws_its_craft_after_rebasing() {
        // The regression: a deputy 200 m from a camera that is itself
        // 25,000 km from the inertial origin. Absolute f32 positions
        // quantize to 2 m there, which erases a mesh this size; the
        // scene draws rebased at the camera, so it survives.
        let Some(mut renderer) = renderer_or_skip() else {
            return;
        };
        let material =
            renderer.upload_texture(&[200, 60, 60, 255], 1, 1, WrapU::Repeat).expect("material");
        let craft = renderer.upload_mesh(&box_mesh([15.0, 15.0, 15.0])).expect("box");
        // Identity attitude looks along +z; the deputy sits 200 m ahead.
        let r_cn = Vec3::new(0.0, 0.0, 2.5e7 - 200.0);
        let pose = WorldPose { c_cn: mrp_to_dcm(&Vec3::ZERO), r_cn };
        let deputy = PlanetInstance {
            mesh: &craft,
            albedo: &material,
            normal: None,
            material: Material::CRAFT,
            model: model_matrix_rebased(
                &mrp_to_dcm(&Vec3::ZERO),
                Vec3::new(0.0, 0.0, 2.5e7),
                r_cn,
                Vec3::new(1.0, 1.0, 1.0),
            ),
        };
        let scene = Scene {
            view: SceneView {
                pose: &pose,
                fov_y_rad: 60f64.to_radians(),
                depth_planes: (174.0, 3.6e7),
            },
            sun_dir: Vec3::new(0.0, 0.0, -1.0),
            sky: None,
            planets: vec![deputy],
        };
        let frame = renderer.render_scene(&scene, 64, 64).expect("scene frame");
        let shade = Material::CRAFT.shade(1.0);
        let want = (255.0 * Material::CRAFT.pixel([200.0 / 255.0; 3], shade, 0.0)[0]).round() as u8;
        let center = pixel(&frame, 32, 32);
        assert!(center[0] > want / 2 && center[1] < 90, "deputy center: {center:?}");
        // 15 m at 200 m is 0.075 rad: ~4 px of silhouette, gone by 12 px.
        let past = pixel(&frame, 44, 32);
        assert_eq!(past, [0, 0, 0, 255], "beside the deputy");
        renderer.destroy_mesh(craft);
        renderer.destroy_texture(material);
    }

    #[test]
    fn planet_occludes_the_sky_behind_it() {
        let Some(mut renderer) = renderer_or_skip() else {
            return;
        };
        let (tw, th) = (32u32, 16u32);
        let sky_tex = gradient_panorama(tw, th);
        let sky = renderer.upload_texture(&sky_tex, tw, th, WrapU::Repeat).expect("sky");
        let albedo_tex = solid_panorama(8, 4, [100, 80, 60, 255]);
        let albedo = renderer.upload_texture(&albedo_tex, 8, 4, WrapU::Repeat).expect("albedo");
        let sphere = renderer.upload_mesh(&uv_sphere(48, 24)).expect("mesh");
        let body = PlanetInstance {
            mesh: &sphere,
            albedo: &albedo,
            normal: None,
            material: Material::PLANET,
            model: model_matrix(&mrp_to_dcm(&Vec3::ZERO), Vec3::new(0.0, 0.0, 1000.0), 100.0),
        };
        let pose = WorldPose { c_cn: mrp_to_dcm(&Vec3::ZERO), r_cn: Vec3::ZERO };
        let scene = Scene {
            view: rest_view(&pose),
            sun_dir: Vec3::new(0.0, 0.0, -1.0),
            sky: Some(&sky),
            planets: vec![body],
        };
        let frame = renderer.render_scene(&scene, 48, 64).expect("scene frame");

        // The disk is the lit planet, not the sky behind it.
        let center = pixel(&frame, 24, 32);
        assert!(center[0] > 90 && center[2] < 80, "planet should cover the sky: {center:?}");
        // A far corner is untouched sky, exactly as the CPU reference.
        let ref_scene = SkyRef {
            tex: &sky_tex,
            tw,
            th,
            width: 48,
            height: 64,
            fov_y_rad: 60f64.to_radians(),
            c_nc: mat_transpose(&pose.c_cn),
        };
        let want = cpu_sky_pixel(&ref_scene, 4, 4);
        let got = pixel(&frame, 4, 4);
        for (byte, wv) in got.iter().zip(want) {
            assert!(byte.abs_diff(wv) <= 4, "sky corner: got {got:?}, want {want:?}");
        }
        renderer.destroy_mesh(sphere);
        renderer.destroy_texture(albedo);
        renderer.destroy_texture(sky);
    }

    #[test]
    fn a_sidelit_sphere_darkens_the_far_limb_to_ambient() {
        let Some(mut renderer) = renderer_or_skip() else {
            return;
        };
        let albedo_tex = solid_panorama(8, 4, [100, 80, 60, 255]);
        let albedo = renderer.upload_texture(&albedo_tex, 8, 4, WrapU::Repeat).expect("albedo");
        let sphere = renderer.upload_mesh(&uv_sphere(48, 24)).expect("mesh");
        // R/D = 0.4 at z = 500: silhouette about 24 px in a 64 px frame.
        let body = PlanetInstance {
            mesh: &sphere,
            albedo: &albedo,
            normal: None,
            material: Material::PLANET,
            model: model_matrix(&mrp_to_dcm(&Vec3::ZERO), Vec3::new(0.0, 0.0, 500.0), 200.0),
        };
        let pose = WorldPose { c_cn: mrp_to_dcm(&Vec3::ZERO), r_cn: Vec3::ZERO };
        let scene = Scene {
            view: rest_view(&pose),
            sun_dir: Vec3::new(1.0, 0.0, 0.0),
            sky: None,
            planets: vec![body],
        };
        let frame = renderer.render_scene(&scene, 48, 64).expect("scene frame");

        // Center: normal perpendicular to the sun, pure ambient.
        let center = pixel(&frame, 24, 32);
        assert!((i32::from(center[0]) - 5).abs() <= 3, "center should be ambient: {center:?}");
        // 12 px toward the sun: the ray hits where the sphere's normal
        // carries x = 0.346 (solve ray-sphere, not the frame angle!),
        // so shade = 0.05 + 0.346 -> red about 40. The anti-sun side
        // keeps its normal away from the sun and stays at ambient.
        let lit = pixel(&frame, 36, 32)[0];
        assert!((i32::from(lit) - 40).abs() <= 5, "sunward limb: got {lit}");
        let dark = pixel(&frame, 12, 32)[0];
        assert!((i32::from(dark) - 5).abs() <= 4, "far limb: got {dark}");
        renderer.destroy_mesh(sphere);
        renderer.destroy_texture(albedo);
    }

    #[test]
    fn a_constant_normal_map_bends_light_exactly_as_the_cpu_tbn() {
        let Some(mut renderer) = renderer_or_skip() else {
            return;
        };
        let albedo_tex = solid_panorama(8, 4, [100, 80, 60, 255]);
        let albedo = renderer.upload_texture(&albedo_tex, 8, 4, WrapU::Repeat).expect("albedo");
        // Every texel says "tilt toward +u in tangent space".
        let normal_tex = solid_panorama(4, 2, [192, 128, 255, 255]);
        let normal = renderer.upload_texture(&normal_tex, 4, 2, WrapU::Repeat).expect("normals");
        let sphere = renderer.upload_mesh(&uv_sphere(48, 24)).expect("mesh");
        let body = PlanetInstance {
            mesh: &sphere,
            albedo: &albedo,
            normal: Some(&normal),
            material: Material::PLANET,
            model: model_matrix(&mrp_to_dcm(&Vec3::ZERO), Vec3::new(0.0, 0.0, 1000.0), 100.0),
        };
        // Sun behind the camera; the disk center sits at uv (0.25, 0.5)
        // where the analytic frame is N = (0,0,-1), dp/du = +x,
        // dp/dv = -y.
        let pose = WorldPose { c_cn: mrp_to_dcm(&Vec3::ZERO), r_cn: Vec3::ZERO };
        let scene = Scene {
            view: rest_view(&pose),
            sun_dir: Vec3::new(0.0, 0.0, -1.0),
            sky: None,
            planets: vec![body],
        };
        let frame = renderer.render_scene(&scene, 48, 64).expect("scene frame");

        let ts = [
            2.0 * f64::from(192) / 255.0 - 1.0,
            2.0 * f64::from(128) / 255.0 - 1.0,
            2.0 * f64::from(255) / 255.0 - 1.0,
        ];
        let shade = shade_cpu(
            &Material::PLANET,
            [0.0, 0.0, -1.0],
            sphere_dp_du(0.25, 0.5),
            sphere_dp_dv(0.25, 0.5),
            Some(ts),
            Vec3::new(0.0, 0.0, -1.0),
        );
        let want = [
            (100.0 * shade).round() as u8,
            (80.0 * shade).round() as u8,
            (60.0 * shade).round() as u8,
            255,
        ];
        let got = pixel(&frame, 24, 32);
        for (byte, wv) in got.iter().zip(want) {
            assert!(
                byte.abs_diff(wv) <= 8,
                "center with normal map: got {got:?}, want {want:?} (shade {shade})"
            );
        }
        renderer.destroy_mesh(sphere);
        renderer.destroy_texture(albedo);
        renderer.destroy_texture(normal);
    }
}
