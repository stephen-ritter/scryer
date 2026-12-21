//! Headless Vulkan renderer: device, textures, meshes, pipelines, offscreen targets and readback.
//!
//! Raw `ash` handles are owned here and destroyed in a fixed order; the public API is safe.

pub mod camera;
mod craft;
mod descriptors;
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
mod unwind;

use std::time::Duration;

use ash::vk;
use thiserror::Error;

use camera::Mat4;
use craft::Craft;
pub use craft::{craft_cpu, CraftPoint, Surface};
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
pub use transfer::submit_once;
pub use unwind::Unwind;

/// One rendered image, RGBA8, row-major from the top-left.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    /// Image width \[px\].
    pub width: u32,
    /// Image height \[px\].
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

/// A Vulkan device with its render pass, cached target and lazily built pipelines.
pub struct Renderer {
    gpu: Gpu,
    frames: Frames,
    triangle: Option<Triangle>,
    quad: Option<pipeline::TexturedQuad>,
    sky: Option<Sky>,
    planet: Option<Planet>,
    craft: Option<Craft>,
    /// Whether the device binds the craft pipeline's sets; if not, crafts draw as planets.
    craft_sets: bool,
    textures: texture::Env,
    uniforms: uniforms::Env,
}

/// Longest wait for one frame's fence.
const FRAME_TIMEOUT: Duration = Duration::from_secs(30);

/// The camera for one scene draw.
#[derive(Clone, Copy, Debug)]
pub struct SceneView<'a> {
    /// Camera placed in the inertial frame.
    pub pose: &'a WorldPose,
    /// Vertical field of view, edge-to-edge \[rad\].
    pub fov_y_rad: f64,
    /// `(near, far)` depth planes \[m\].
    pub depth_planes: (f64, f64),
}

/// One mesh instance in a scene: a planet or a spacecraft model.
#[derive(Debug)]
pub struct PlanetInstance<'a> {
    /// The body mesh to draw.
    pub mesh: &'a Mesh,
    /// Equirectangular albedo (a 1x1 texture for a flat material).
    pub albedo: &'a Texture,
    /// Optional tangent-space normal map (uploaded `WrapU::Repeat`).
    pub normal: Option<&'a Texture>,
    /// [`Material::PLANET`] for a body, [`Material::CRAFT`] for a spacecraft.
    pub material: Material,
    /// Camera-relative model transform from [`model_matrix_rebased`].
    pub model: Mat4,
    /// A spacecraft material's maps and metal-roughness; `None` draws with the planet pipeline.
    pub surface: Option<Surface<'a>>,
}

/// One scene frame: camera, sun, optional sky, and the meshes to draw.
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
    /// Open a headless device.
    ///
    /// # Errors
    ///
    /// [`RendererError::Device`] for any loader, device, or Vulkan create failure.
    pub fn new() -> Result<Self, RendererError> {
        Self::with_gpu(Gpu::new(c"scryer")?)
    }

    /// Open a device with the instance and device extensions a window needs to present.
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

    /// Create the render pass, command pool and descriptor environments on `gpu`.
    fn with_gpu(gpu: Gpu) -> Result<Self, RendererError> {
        let pass = Pass::new(&gpu)?;
        let destroy_pass = |gpu: &Gpu| {
            // SAFETY: the pass was just created and nothing uses it.
            unsafe { gpu.device().destroy_render_pass(pass.render_pass, None) };
        };
        let textures = match texture::Env::new(&gpu) {
            Ok(textures) => textures,
            Err(err) => {
                destroy_pass(&gpu);
                return Err(err.into());
            }
        };
        let uniforms = match uniforms::Env::new(&gpu) {
            Ok(uniforms) => uniforms,
            Err(err) => {
                textures.destroy(&gpu);
                destroy_pass(&gpu);
                return Err(err.into());
            }
        };
        // SAFETY: the device and queue family are live.
        let command_pool = unsafe {
            gpu.device().create_command_pool(
                &vk::CommandPoolCreateInfo {
                    queue_family_index: gpu.queue_family(),
                    flags: vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
                    ..Default::default()
                },
                None,
            )
        };
        let command_pool = match command_pool {
            Ok(command_pool) => command_pool,
            Err(err) => {
                uniforms.destroy(&gpu);
                textures.destroy(&gpu);
                destroy_pass(&gpu);
                return Err(err.into());
            }
        };
        let craft_sets = gpu.max_bound_descriptor_sets() >= craft::SETS;
        if !craft_sets {
            tracing::warn!(
                limit = gpu.max_bound_descriptor_sets(),
                needed = craft::SETS,
                "device binds too few descriptor sets; spacecraft draw without their maps"
            );
        }
        Ok(Self {
            gpu,
            frames: Frames { pass, command_pool, target: None },
            triangle: None,
            quad: None,
            sky: None,
            planet: None,
            craft: None,
            craft_sets,
            textures,
            uniforms,
        })
    }

    /// Raw device handles for a window to share this device.
    #[must_use]
    pub fn handles(&self) -> Handles<'_> {
        self.gpu.handles()
    }

    /// Whether a Vulkan device is open.
    pub fn available() -> bool {
        Gpu::new(c"scryer-probe").is_ok()
    }

    /// Render a solid-color frame at `(width, height)`.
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
        self.frames.execute(&self.gpu, color, width, height, |_, _, _| ())
    }

    /// Render the test triangle in `color` over black.
    ///
    /// # Errors
    ///
    /// [`RendererError::Pipeline`] if the triangle pipeline fails to compile,
    /// [`RendererError::Device`] on submission failure,
    /// [`RendererError::Timeout`] if the GPU does not finish in time.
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
        let (gpu, render_pass) = (&self.gpu, self.frames.pass.render_pass);
        let uniform_layout = self.uniforms.layout();
        let triangle =
            built(&mut self.triangle, || Triangle::new(gpu, render_pass, uniform_layout))?;
        let mut bytes = [0u8; 16];
        for (chunk, value) in bytes.chunks_exact_mut(4).zip(color) {
            chunk.copy_from_slice(&value.to_le_bytes());
        }
        let uniform = self.uniforms.upload(gpu, &bytes)?;
        let result = self.frames.execute(gpu, BLACK, width, height, |device, cb, target| {
            triangle.record(device, cb, uniform.set(), target.width, target.height);
        });
        self.uniforms.release_uniform(gpu, uniform);
        result
    }

    /// Upload an RGBA8 image (`width * height * 4` bytes, top row first) as a texture.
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
            &mut self.textures,
            self.frames.command_pool,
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

    /// Fill the frame with `texture`.
    ///
    /// # Errors
    ///
    /// [`RendererError::Pipeline`] if the quad pipeline fails to compile,
    /// [`RendererError::Device`] on submission failure,
    /// [`RendererError::Timeout`] if the GPU does not finish in time.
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
        let (gpu, render_pass) = (&self.gpu, self.frames.pass.render_pass);
        let texture_layout = self.textures.layout;
        let quad = built(&mut self.quad, || {
            pipeline::TexturedQuad::new(gpu, render_pass, texture_layout)
        })?;
        self.frames.execute(gpu, BLACK, width, height, |device, cb, target| {
            quad.record(device, cb, texture.set(), target.width, target.height);
        })
    }

    /// Render the equirectangular `panorama` as seen from `pose` with vertical FOV `fov_y_rad`.
    ///
    /// # Errors
    ///
    /// [`RendererError::Pipeline`] if the sky pipeline fails to compile,
    /// [`RendererError::Device`] on submission failure,
    /// [`RendererError::Timeout`] if the GPU does not finish in time.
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
        let (gpu, render_pass) = (&self.gpu, self.frames.pass.render_pass);
        let layouts = (self.uniforms.layout(), self.textures.layout);
        let sky = built(&mut self.sky, || Sky::new(gpu, render_pass, layouts.0, layouts.1))?;
        let bytes = Self::sky_param_bytes(pose, fov_y_rad, width, height);
        let uniform = self.uniforms.upload(gpu, &bytes)?;
        let result = self.frames.execute(gpu, BLACK, width, height, |device, cb, target| {
            sky.record(device, cb, &[uniform.set(), panorama.set()], target.width, target.height);
        });
        self.uniforms.release_uniform(gpu, uniform);
        result
    }

    /// Sky uniform payload for `pose` and the image's field of view.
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
        Ok(Mesh::upload(&self.gpu, self.frames.command_pool, data)?)
    }

    /// Free a mesh uploaded from this renderer.
    pub fn destroy_mesh(&mut self, mesh: Mesh) {
        mesh.destroy(&self.gpu);
    }

    /// Render one scene: the sky first, then each mesh with depth test, lit by `sun_dir`.
    ///
    /// # Errors
    ///
    /// [`RendererError::Pipeline`] if a needed pipeline fails to compile,
    /// [`RendererError::Device`] on submission failure,
    /// [`RendererError::Timeout`] if the GPU does not finish in time.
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
        let (gpu, render_pass) = (&self.gpu, self.frames.pass.render_pass);
        let layouts = (self.uniforms.layout(), self.textures.layout);
        let sky = match scene.sky {
            Some(panorama) => Some((
                built(&mut self.sky, || Sky::new(gpu, render_pass, layouts.0, layouts.1))?,
                panorama,
            )),
            None => None,
        };
        let craft_sets = self.craft_sets;
        let surfaced = |body: &PlanetInstance<'_>| craft_sets && body.surface.is_some();
        let planet = if scene.planets.iter().all(surfaced) {
            None
        } else {
            Some(built(&mut self.planet, || Planet::new(gpu, render_pass, layouts.0, layouts.1))?)
        };
        let craft = if scene.planets.iter().any(surfaced) {
            Some(built(&mut self.craft, || Craft::new(gpu, render_pass, layouts.0, layouts.1))?)
        } else {
            None
        };

        // Released after the frame's fence.
        let mut uniforms = Vec::with_capacity(scene.planets.len() + 1);
        let prepared = Self::scene_uniforms(
            gpu,
            &mut self.uniforms,
            scene,
            (width, height),
            surfaced,
            &mut uniforms,
        );
        let result = prepared.and_then(|()| {
            let (sky_uniform, planet_uniforms) = match sky {
                Some(_) => (uniforms.first(), uniforms.get(1..).unwrap_or_default()),
                None => (None, uniforms.as_slice()),
            };
            self.frames.execute(gpu, BLACK, width, height, |device, cb, target| {
                if let (Some((sky, panorama)), Some(uniform)) = (sky, sky_uniform) {
                    let sets = [uniform.set(), panorama.set()];
                    sky.record(device, cb, &sets, target.width, target.height);
                }
                for (body, uniform) in scene.planets.iter().zip(planet_uniforms) {
                    // An unbound map reads the albedo; its flag in the uniforms keeps it unused.
                    let map = |texture: Option<&Texture>| {
                        texture.map_or_else(|| body.albedo.set(), Texture::set)
                    };
                    match (body.surface.filter(|_| surfaced(body)), craft, planet) {
                        (Some(surface), Some(craft), _) => craft.record(
                            device,
                            cb,
                            &[
                                uniform.set(),
                                body.albedo.set(),
                                map(surface.normal_map),
                                map(surface.roughness_map),
                                map(surface.metallic_map),
                                map(surface.emissive_map),
                            ],
                            body.mesh,
                            target.width,
                            target.height,
                        ),
                        (_, _, Some(planet)) => planet.record(
                            device,
                            cb,
                            &[uniform.set(), body.albedo.set(), map(body.normal)],
                            body.mesh,
                            target.width,
                            target.height,
                        ),
                        _ => {}
                    }
                }
            })
        });
        for uniform in uniforms {
            self.uniforms.release_uniform(gpu, uniform);
        }
        result
    }

    /// Upload the sky's uniforms (if any) then each mesh's, in draw order, into `out`.
    fn scene_uniforms(
        gpu: &Gpu,
        env: &mut uniforms::Env,
        scene: &Scene<'_>,
        (width, height): (u32, u32),
        surfaced: impl Fn(&PlanetInstance<'_>) -> bool,
        out: &mut Vec<uniforms::Uniform>,
    ) -> Result<(), RendererError> {
        if scene.sky.is_some() {
            let bytes = Self::sky_param_bytes(scene.view.pose, scene.view.fov_y_rad, width, height);
            out.push(env.upload(gpu, &bytes)?);
        }
        let aspect = f64::from(width) / f64::from(height);
        let view = camera::view_rebased(&scene.view.pose.c_cn);
        let (near, far) = scene.view.depth_planes;
        let proj = camera::perspective(scene.view.fov_y_rad, aspect, near, far);
        for body in &scene.planets {
            let bytes = body.surface.filter(|_| surfaced(body)).map_or_else(
                || {
                    planet::param_bytes(
                        &body.model,
                        &view,
                        &proj,
                        scene.sun_dir,
                        body.normal.is_some(),
                        &body.material,
                    )
                },
                |surface| {
                    craft::param_bytes(
                        &body.model,
                        &view,
                        &proj,
                        scene.sun_dir,
                        &body.material,
                        &surface,
                    )
                },
            );
            out.push(env.upload(gpu, &bytes)?);
        }
        Ok(())
    }
}

/// Clear color behind every drawn frame.
const BLACK: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

/// The pipeline in `slot`, built by `build` on first use.
fn built<P>(
    slot: &mut Option<P>,
    build: impl FnOnce() -> Result<P, PipelineError>,
) -> Result<&P, PipelineError> {
    match slot {
        Some(pipeline) => Ok(pipeline),
        None => Ok(slot.insert(build()?)),
    }
}

/// The render pass, the command pool frames record from, and the cached target.
struct Frames {
    pass: Pass,
    command_pool: vk::CommandPool,
    target: Option<Target>,
}

impl Frames {
    /// Record a cleared render pass with `record` inside it, copy the target out, and read it back.
    fn execute(
        &mut self,
        gpu: &Gpu,
        clear_color: [f32; 4],
        width: u32,
        height: u32,
        record: impl FnOnce(&ash::Device, vk::CommandBuffer, &Target),
    ) -> Result<Frame, RendererError> {
        assert!(width > 0 && height > 0, "frame must have positive size");
        let (render_pass, command_pool) = (self.pass.render_pass, self.command_pool);
        let target = self.target(gpu, width, height)?;

        let byte_len = u64::from(width) * u64::from(height) * 4;
        let readback = gpu.create_buffer(
            byte_len,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::HOST_CACHED,
        )?;

        let clear_values = [
            vk::ClearValue { color: vk::ClearColorValue { float32: clear_color } },
            vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 0.0, stencil: 0 } },
        ];
        let copy_region = vk::BufferImageCopy {
            buffer_offset: 0,
            // Row length and image height are in texels; 0 means tightly packed.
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

        let submitted = transfer::submit_once(gpu, command_pool, FRAME_TIMEOUT, |device, cb| {
            // SAFETY: all recorded handles are live, the pass's final layout is the copy's
            // source layout, and `record` binds only state built for this pass.
            unsafe {
                device.cmd_begin_render_pass(
                    cb,
                    &vk::RenderPassBeginInfo {
                        render_pass,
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
                record(device, cb, target);
                device.cmd_end_render_pass(cb);
                device.cmd_copy_image_to_buffer(
                    cb,
                    target.color.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    readback.buffer,
                    &[copy_region],
                );
            }
        });
        let result = match submitted {
            Ok(()) => read_pixels(gpu, &readback, byte_len, width, height),
            Err(DeviceError::Vk(vk::Result::TIMEOUT)) => Err(RendererError::Timeout(FRAME_TIMEOUT)),
            Err(other) => Err(other.into()),
        };
        gpu.destroy_buffer(readback);
        result
    }

    /// The cached render target, replaced first if it is not exactly this size.
    fn target(&mut self, gpu: &Gpu, width: u32, height: u32) -> Result<&Target, RendererError> {
        if self.target.as_ref().is_some_and(|t| t.width != width || t.height != height) {
            if let Some(stale) = self.target.take() {
                target::destroy_target(gpu, stale);
            }
        }
        let render_pass = self.pass.render_pass;
        match &mut self.target {
            Some(target) => Ok(target),
            slot @ None => Ok(slot.insert(Target::new(gpu, &render_pass, width, height)?)),
        }
    }
}

/// Copy a finished frame out of host-visible `readback`.
fn read_pixels(
    gpu: &Gpu,
    readback: &GpuBuffer,
    byte_len: u64,
    width: u32,
    height: u32,
) -> Result<Frame, RendererError> {
    let device = gpu.device();
    // SAFETY: host-visible coherent memory, the copy has completed, the range fits.
    let mapped =
        unsafe { device.map_memory(readback.memory, 0, byte_len, vk::MemoryMapFlags::empty()) }?;
    // SAFETY: mapped points at byte_len readable bytes.
    let pixels =
        unsafe { std::slice::from_raw_parts(mapped.cast::<u8>(), byte_len as usize) }.to_vec();
    // SAFETY: paired with the map above.
    unsafe { device.unmap_memory(readback.memory) };
    Ok(Frame { width, height, pixels })
}

impl Drop for Renderer {
    fn drop(&mut self) {
        let device = self.gpu.device();
        // Idle so no work references the target being replaced.
        let _ = self.gpu.wait_idle();
        if let Some(target) = self.frames.target.take() {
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
        if let Some(craft) = &self.craft {
            craft.destroy(&self.gpu);
        }
        // SAFETY: everything here is destroyed before `Gpu`'s own drop destroys the device.
        self.uniforms.destroy(&self.gpu);
        self.textures.destroy(&self.gpu);
        unsafe {
            device.destroy_command_pool(self.frames.command_pool, None);
            device.destroy_render_pass(self.frames.pass.render_pass, None);
        }
    }
}

impl std::fmt::Debug for Renderer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Renderer").field("target", &self.frames.target).finish_non_exhaustive()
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
    fn textures_past_one_descriptor_pool_upload_and_draw() {
        let Some(mut renderer) = renderer_or_skip() else {
            return;
        };
        let count = usize::try_from(texture::POOL_CHUNK).unwrap() * 2 + 1;
        let mut textures = Vec::with_capacity(count);
        for index in 0..count {
            let shade = u8::try_from(index % 256).unwrap();
            let texel = [shade, 255 - shade, 7, 255];
            textures.push(renderer.upload_texture(&texel, 1, 1, WrapU::Clamp).expect("upload"));
        }
        assert_eq!(renderer.textures.pools.pool_count(), 3, "pools for {count} textures");
        let last = textures.last().expect("uploaded");
        let frame = renderer.texture_frame(last, 4, 4).expect("textured frame");
        let shade = u8::try_from((count - 1) % 256).unwrap();
        assert!(
            close(pixel(&frame, 1, 1), [shade, 255 - shade, 7, 255]),
            "last texture drew {:?}",
            pixel(&frame, 1, 1)
        );
        for texture in textures {
            renderer.destroy_texture(texture);
        }
        let again = renderer.upload_texture(&[1, 2, 3, 255], 1, 1, WrapU::Clamp).expect("reuse");
        assert_eq!(renderer.textures.pools.pool_count(), 3, "freed sets were not reused");
        renderer.destroy_texture(again);
    }

    #[test]
    fn uniform_sets_past_one_descriptor_pool_bind_and_release() {
        let Some(mut renderer) = renderer_or_skip() else {
            return;
        };
        let buffer = uniforms::buffer_from_bytes(&renderer.gpu, &[0; 16]).expect("buffer");
        let count = usize::try_from(uniforms::POOL_CHUNK).unwrap() + 1;
        let sets: Vec<_> = (0..count)
            .map(|_| renderer.uniforms.bind(&renderer.gpu, &buffer).expect("bind"))
            .collect();
        assert_eq!(renderer.uniforms.pools.pool_count(), 2, "pools for {count} uniform sets");
        for set in sets {
            renderer.uniforms.release(&renderer.gpu, set);
        }
        renderer.gpu.destroy_buffer(buffer);
    }

    #[test]
    fn quadrant_texture_lands_in_the_right_corners() {
        let Some(mut renderer) = renderer_or_skip() else {
            return;
        };
        // Top row red | green, bottom row blue | white.
        let tex = [
            255, 0, 0, 255, 0, 255, 0, 255, // row 0 (top)
            0, 0, 255, 255, 255, 255, 255, 255, // row 1 (bottom)
        ];
        let texture = renderer.upload_texture(&tex, 2, 2, WrapU::Clamp).expect("upload 2x2");
        let frame = renderer.texture_frame(&texture, 64, 64).expect("textured frame");
        // Quadrant centers, away from the bilinear blend at the mid lines.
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
        let reused =
            renderer.frames.target.as_ref().map(|t| (t.width, t.height)).expect("target present");
        renderer.clear_frame([0.0, 0.0, 0.0, 1.0], 16, 16).expect("second frame same size");
        let still =
            renderer.frames.target.as_ref().map(|t| (t.width, t.height)).expect("target present");
        assert_eq!(reused, still);
        let big = renderer.clear_frame([0.0, 0.0, 0.0, 1.0], 64, 64).expect("third frame bigger");
        assert_eq!((big.width, big.height), (64, 64));
    }

    /// A panorama whose color encodes uv.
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

    /// Panorama, image size and camera for a sky test.
    struct SkyRef<'a> {
        tex: &'a [u8],
        tw: u32,
        th: u32,
        width: u32,
        height: u32,
        fov_y_rad: f64,
        c_nc: scene_core::math::Mat3,
    }

    /// CPU reference for the sky pixel at `(px, py)`.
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

    /// An outward-wound box mesh in meters, like a loaded spacecraft model.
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
            surface: None,
            material: Material::PLANET,
            model: model_matrix(&mrp_to_dcm(&Vec3::ZERO), Vec3::new(0.0, 0.0, 1000.0), 100.0),
        };
        // Sun behind the camera: the center is fully lit, albedo * (0.05 + 1).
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
        // Silhouette radius is about 5.6 px; check 0.7 and 1.4 radii out.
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
            let body = PlanetInstance {
                mesh: &sphere,
                albedo: &albedo,
                normal: None,
                material,
                model,
                surface: None,
            };
            let scene =
                Scene { view: rest_view(&pose), sun_dir: sun, sky: None, planets: vec![body] };
            renderer.render_scene(&scene, 48, 64)
        };
        let bare = draw(Material::PLANET).expect("bare scene frame");
        let air = draw(Material::PLANET.with_haze(Some(15.0))).expect("scene frame with air");

        // Face-on, the glow adds only a couple of levels.
        let centre_bare = pixel(&bare, 24, 32);
        let centre_air = pixel(&air, 24, 32);
        for (bare_byte, air_byte) in centre_bare.iter().zip(centre_air) {
            assert!(
                i16::from(air_byte) - i16::from(*bare_byte) <= 4,
                "face-on Earth should barely change: {centre_bare:?} -> {centre_air:?}"
            );
        }
        // Near the limb the glow is visible; Vizard's Earth shows 8-35 levels there.
        let limb_bare = pixel(&bare, 28, 32);
        let limb_air = pixel(&air, 28, 32);
        let gain = f64::from(limb_air[1]) - f64::from(limb_bare[1]);
        assert!(
            limb_bare[1] > 40 && gain > 4.0 && gain < 24.0,
            "grazing Earth: {limb_bare:?} -> {limb_air:?}, gained {gain}"
        );
        // Nothing is drawn past the silhouette, as in Vizard.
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
        // Flat gray 1x1 albedo.
        let albedo =
            renderer.upload_texture(&[140, 140, 140, 255], 1, 1, WrapU::Repeat).expect("material");
        let craft = renderer.upload_mesh(&box_mesh([2.0, 1.0, 3.0])).expect("box");
        let pose = WorldPose { c_cn: mrp_to_dcm(&Vec3::ZERO), r_cn: Vec3::ZERO };
        let box_at_10 = PlanetInstance {
            mesh: &craft,
            albedo: &albedo,
            normal: None,
            surface: None,
            material: Material::CRAFT,
            model: model_matrix(&mrp_to_dcm(&Vec3::ZERO), Vec3::new(0.0, 0.0, 10.0), 1.0),
        };
        // A larger planet behind the box checks depth ordering.
        let albedo_tex = solid_panorama(4, 2, [40, 80, 200, 255]);
        let planet_albedo =
            renderer.upload_texture(&albedo_tex, 4, 2, WrapU::Repeat).expect("planet albedo");
        let sphere = renderer.upload_mesh(&uv_sphere(48, 24)).expect("mesh");
        let planet = PlanetInstance {
            mesh: &sphere,
            albedo: &planet_albedo,
            normal: None,
            surface: None,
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
        // Camera-facing box face, normal toward the sun, lit in linear light.
        let shade = Material::CRAFT.shade(1.0);
        let want = (255.0 * Material::CRAFT.pixel([140.0 / 255.0; 3], shade, 0.0)[0]).round() as u8;
        let got = pixel(&frame, 24, 32);
        for (byte, wv) in got.iter().zip([want, want, want, 255]) {
            assert!(byte.abs_diff(wv) <= 4, "box center: got {got:?}, want {want}");
        }
        // x = 24 is the box center; x = 40 is past the box, on the lit blue planet.
        let beyond = pixel(&frame, 40, 32);
        assert!(beyond[2] > 150 && beyond[0] < 90, "planet beside box: {beyond:?}");
        renderer.destroy_mesh(craft);
        renderer.destroy_mesh(sphere);
        renderer.destroy_texture(albedo);
        renderer.destroy_texture(planet_albedo);
    }

    #[test]
    fn a_far_scene_draws_its_craft_after_rebasing() {
        // A deputy 200 m from a camera 25,000 km from the origin, where absolute f32
        // positions quantize to 2 m; camera-relative drawing keeps the mesh.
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
            surface: None,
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
            surface: None,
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
    fn a_millimetre_near_plane_keeps_a_far_planet_behind_a_near_one() {
        let Some(mut renderer) = renderer_or_skip() else {
            return;
        };
        let red = solid_panorama(8, 4, [200, 0, 0, 255]);
        let red = renderer.upload_texture(&red, 8, 4, WrapU::Repeat).expect("red");
        let blue = solid_panorama(8, 4, [0, 0, 200, 255]);
        let blue = renderer.upload_texture(&blue, 8, 4, WrapU::Repeat).expect("blue");
        let sphere = renderer.upload_mesh(&uv_sphere(48, 24)).expect("mesh");
        let pose = WorldPose { c_cn: mrp_to_dcm(&Vec3::ZERO), r_cn: Vec3::ZERO };
        // Earth-sized and red at 7e6 m, with a blue body behind it drawn second.
        let body = |albedo, z: f64| PlanetInstance {
            mesh: &sphere,
            albedo,
            normal: None,
            surface: None,
            material: Material::PLANET,
            model: model_matrix(&mrp_to_dcm(&Vec3::ZERO), Vec3::new(0.0, 0.0, z), 6.4e6),
        };
        let scene = Scene {
            view: SceneView {
                pose: &pose,
                fov_y_rad: 60f64.to_radians(),
                depth_planes: (1.0e-3, 4.0e7),
            },
            sun_dir: Vec3::new(0.0, 0.0, -1.0),
            sky: None,
            planets: vec![body(&red, 7.0e6), body(&blue, 3.0e7)],
        };
        let frame = renderer.render_scene(&scene, 64, 64).expect("scene frame");
        let center = pixel(&frame, 32, 32);
        assert!(
            center[0] > 100 && center[2] < 20,
            "the near planet is red at the centre; got {center:?}"
        );
        renderer.destroy_mesh(sphere);
        renderer.destroy_texture(red);
        renderer.destroy_texture(blue);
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
            surface: None,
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
        // 12 px toward the sun the ray-sphere normal has x = 0.346, so shade = 0.396;
        // the anti-sun side stays at ambient.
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
        // Every texel tilts the normal toward +u.
        let normal_tex = solid_panorama(4, 2, [192, 128, 255, 255]);
        let normal = renderer.upload_texture(&normal_tex, 4, 2, WrapU::Repeat).expect("normals");
        let sphere = renderer.upload_mesh(&uv_sphere(48, 24)).expect("mesh");
        let body = PlanetInstance {
            mesh: &sphere,
            albedo: &albedo,
            normal: Some(&normal),
            surface: None,
            material: Material::PLANET,
            model: model_matrix(&mrp_to_dcm(&Vec3::ZERO), Vec3::new(0.0, 0.0, 1000.0), 100.0),
        };
        // Sun behind the camera; the disk center is uv (0.25, 0.5), N = (0,0,-1).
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

    /// A 4 m square at z = 10 facing the camera, u along +x and v along -y.
    fn facing_square() -> MeshData {
        let corners = [
            ([-2.0, 2.0], [0.0, 0.0]),
            ([2.0, 2.0], [1.0, 0.0]),
            ([2.0, -2.0], [1.0, 1.0]),
            ([-2.0, -2.0], [0.0, 1.0]),
        ];
        let mut mesh = MeshData { vertices: Vec::new(), indices: vec![0, 2, 1, 0, 3, 2] };
        for ([x, y], [u, v]) in corners {
            mesh.vertices
                .extend_from_slice(&[x, y, 10.0, 1.0, 0.0, 0.0, -1.0, 0.0, u, v, 0.0, 0.0]);
        }
        mesh
    }

    /// The centre pixel of the square drawn with `surface` under `sun_dir`.
    fn square_centre(
        renderer: &mut Renderer,
        albedo: &Texture,
        surface: Surface<'_>,
        sun_dir: Vec3,
        material: Material,
    ) -> [u8; 4] {
        let square = renderer.upload_mesh(&facing_square()).expect("square");
        let pose = WorldPose { c_cn: mrp_to_dcm(&Vec3::ZERO), r_cn: Vec3::ZERO };
        let body = PlanetInstance {
            mesh: &square,
            albedo,
            normal: None,
            material,
            model: model_matrix(&mrp_to_dcm(&Vec3::ZERO), Vec3::ZERO, 1.0),
            surface: Some(surface),
        };
        let scene = Scene { view: rest_view(&pose), sun_dir, sky: None, planets: vec![body] };
        // An odd size puts the centre pixel on the optical axis, where the view is along -z.
        let frame = renderer.render_scene(&scene, 33, 33).expect("craft frame");
        renderer.destroy_mesh(square);
        pixel(&frame, 16, 16)
    }

    fn as_bytes(colour: [f64; 3]) -> [u8; 4] {
        let byte = |c: f64| (255.0 * c).round() as u8;
        [byte(colour[0]), byte(colour[1]), byte(colour[2]), 255]
    }

    fn within(got: [u8; 4], want: [u8; 4], slack: u8, what: &str) {
        assert!(
            got.iter().zip(want).all(|(g, w)| g.abs_diff(w) <= slack),
            "{what}: got {got:?}, want {want:?}"
        );
    }

    #[test]
    fn a_craft_surface_shades_as_the_cpu_reference_predicts() {
        let Some(mut renderer) = renderer_or_skip() else {
            return;
        };
        let albedo =
            renderer.upload_texture(&[140, 140, 140, 255], 1, 1, WrapU::Repeat).expect("albedo");
        // The sun sits behind the camera at 30 deg, so the view is near the mirror angle.
        let sun = Vec3::new(0.5, 0.0, -0.866);
        let point = CraftPoint {
            normal: [0.0, 0.0, -1.0],
            sun: [0.5, 0.0, -0.866],
            view: [0.0, 0.0, -1.0],
        };
        let point =
            CraftPoint { sun: sun.normalized().map(|s| [s.x, s.y, s.z]).expect("unit"), ..point };
        for surface in [
            Surface::default(),
            Surface { pbr: true, roughness: 1.0, ..Surface::default() },
            Surface { pbr: true, roughness: 0.4, metallic: 1.0, ..Surface::default() },
            Surface {
                pbr: true,
                roughness: 0.6,
                metallic: 0.3,
                emission: [0.2, 0.0, 0.0],
                ..Surface::default()
            },
        ] {
            let got = square_centre(&mut renderer, &albedo, surface, sun, Material::CRAFT);
            let want = as_bytes(craft_cpu(&Material::CRAFT, &surface, [140.0 / 255.0; 3], point));
            within(got, want, 3, &format!("{surface:?}"));
        }
        renderer.destroy_texture(albedo);
    }

    #[test]
    fn an_emissive_map_glows_in_eclipse() {
        let Some(mut renderer) = renderer_or_skip() else {
            return;
        };
        let albedo =
            renderer.upload_texture(&[140, 140, 140, 255], 1, 1, WrapU::Repeat).expect("albedo");
        let glow = renderer.upload_texture(&[255, 0, 0, 255], 1, 1, WrapU::Repeat).expect("glow");
        let surface =
            Surface { emission: [1.0, 1.0, 1.0], emissive_map: Some(&glow), ..Surface::default() };
        let got = square_centre(
            &mut renderer,
            &albedo,
            surface,
            Vec3::new(0.0, 0.0, 1.0),
            Material::CRAFT.eclipsed(0.0),
        );
        assert!(
            got[0] == 255 && got[1] < 40 && got[2] < 40,
            "the map's red, lit by nothing: {got:?}"
        );
        renderer.destroy_texture(glow);
        renderer.destroy_texture(albedo);
    }

    #[test]
    fn a_normal_maps_green_tilts_toward_the_top_of_its_image() {
        let Some(mut renderer) = renderer_or_skip() else {
            return;
        };
        let albedo =
            renderer.upload_texture(&[140, 140, 140, 255], 1, 1, WrapU::Repeat).expect("albedo");
        // The square's top edge (v = 0) is world +y, so a green tilt leans toward +y.
        let tilted =
            renderer.upload_texture(&[128, 192, 255, 255], 1, 1, WrapU::Repeat).expect("normals");
        let flat =
            renderer.upload_texture(&[128, 128, 255, 255], 1, 1, WrapU::Repeat).expect("normals");
        let from_top = Vec3::new(0.0, 0.6, -0.8);
        let from_bottom = Vec3::new(0.0, -0.6, -0.8);
        let shade = |renderer: &mut Renderer, map: &Texture, sun: Vec3| {
            let surface = Surface { normal_map: Some(map), ..Surface::default() };
            square_centre(renderer, &albedo, surface, sun, Material::CRAFT)[0]
        };
        let level = shade(&mut renderer, &flat, from_top);
        let toward = shade(&mut renderer, &tilted, from_top);
        let away = shade(&mut renderer, &tilted, from_bottom);
        assert!(
            toward > level + 5 && away + 5 < level,
            "toward {toward}, flat {level}, away {away}"
        );
        // ts = (0, 0.506, 1) normalized: the normal leans toward +y by 26.8 deg.
        let ts: [f64; 3] = [0.0, 64.0 / 127.5, 1.0];
        let len = ts[1].mul_add(ts[1], 1.0f64).sqrt();
        let normal = [0.0, ts[1] / len, -1.0 / len];
        let point = CraftPoint { normal, sun: [0.0, 0.6, -0.8], view: [0.0, 0.0, -1.0] };
        let want =
            as_bytes(craft_cpu(&Material::CRAFT, &Surface::default(), [140.0 / 255.0; 3], point));
        within([toward, 0, 0, 0], [want[0], 0, 0, 0], 3, "tilted toward the sun");
        for texture in [tilted, flat, albedo] {
            renderer.destroy_texture(texture);
        }
    }
}
