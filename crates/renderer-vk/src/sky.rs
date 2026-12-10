//! The equirectangular sky: a fullscreen triangle whose fragments
//! reconstruct their inertial view ray from the camera attitude and the
//! tangent-plane angles, then sample a 2:1 panorama.
//!
//! The uv convention is pinned here and mirrored in `shaders/sky.wgsl`
//! (and matches Unity's equirect decode, which Vizard's skyboxes are
//! authored for): `u = 0.5 + atan2(d.z, d.x) / 2pi`, `v = acos(d.y) / pi`
//! for the unit inertial ray `d`. [`equirect_uv`] and [`sample_cpu`] are
//! the CPU reference the GPU tests measure against.

use ash::vk;

use crate::device::Gpu;
use crate::pipeline::{self, PipelineError};
use crate::shaders;
use scene_core::math::{Mat3, Vec3};

/// Equirectangular uv of the unit inertial direction `d` (normalization
/// is applied defensively; zero-length input returns the seam center).
#[must_use]
pub fn equirect_uv(d: &Vec3) -> (f64, f64) {
    use std::f64::consts::PI;
    let unit = d.normalized().unwrap_or(Vec3::new(0.0, 0.0, 1.0));
    let u = 0.5 + unit.z.atan2(unit.x) / (2.0 * PI);
    let v = unit.y.clamp(-1.0, 1.0).acos() / PI;
    (u, v)
}

/// Bilinear reference sample of an RGBA8 panorama at `(u, v)`:
/// `width * height * 4` bytes, top row first; `u` wraps, `v` clamps.
///
/// Mirrors the hardware filtering of the REPEAT/CLAMP sampler so tests
/// can predict exact pixels.
#[must_use]
#[expect(
    clippy::many_single_char_names,
    reason = "u, v, w, h are the uv and size vocabulary of texture sampling"
)]
pub fn sample_cpu(tex: &[u8], width: u32, height: u32, u: f64, v: f64) -> [u8; 4] {
    let (w, h) = (f64::from(width), f64::from(height));
    let (fx, fy) = (u.mul_add(w, -0.5), v.mul_add(h, -0.5));
    let xf = fx.floor();
    let yf = fy.floor();
    let stride = width as usize;
    let tap = |x: f64, y: f64| {
        let px = x.rem_euclid(w) as usize;
        let py = y.clamp(0.0, h - 1.0) as usize;
        let i = (py * stride + px) * 4;
        [tex[i], tex[i + 1], tex[i + 2], tex[i + 3]]
    };
    let tx = fx - xf;
    let ty = fy - yf;
    let (a, b) = (tap(xf, yf), tap(xf + 1.0, yf));
    let (c, d) = (tap(xf, yf + 1.0), tap(xf + 1.0, yf + 1.0));
    core::array::from_fn(|k| {
        let top = (f64::from(b[k]) - f64::from(a[k])).mul_add(tx, f64::from(a[k]));
        let bottom = (f64::from(d[k]) - f64::from(c[k])).mul_add(tx, f64::from(c[k]));
        (bottom - top).mul_add(ty, top).round().clamp(0.0, 255.0) as u8
    })
}

/// The shader's uniform payload: `view_to_world` (camera frame ->
/// inertial, opnav axes) as a column-major mat4 of `c_nc`, then
/// `tan_half_fov` (x, y) and 8 bytes of padding. 80 bytes total.
#[must_use]
pub fn param_bytes(c_nc: &Mat3, tan_half_fov: [f32; 2]) -> Vec<u8> {
    let mut out = Vec::with_capacity(80);
    for col in 0..4u8 {
        for row in 0..4u8 {
            let value = match (col, row) {
                (3, 3) => 1.0,
                (3, _) | (_, 3) => 0.0,
                (c, r) => c_nc.0[usize::from(r)][usize::from(c)] as f32,
            };
            out.extend_from_slice(&value.to_le_bytes());
        }
    }
    for value in tan_half_fov {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out.extend_from_slice(&[0u8; 8]);
    out
}

/// The sky pipeline: two descriptor sets (uniforms at set 0, the
/// panorama sampled image + sampler at set 1), no depth interaction —
/// it is the background everything else draws over.
pub struct Sky {
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl Sky {
    /// Compile against `render_pass` with the given set layouts.
    ///
    /// # Errors
    ///
    /// [`PipelineError::Shader`] if the WGSL fails,
    /// [`PipelineError::Device`] or [`PipelineError::Create`] if the
    /// driver rejects the pipeline.
    pub fn new(
        gpu: &Gpu,
        render_pass: vk::RenderPass,
        uniform_layout: vk::DescriptorSetLayout,
        texture_layout: vk::DescriptorSetLayout,
    ) -> Result<Self, PipelineError> {
        let device = gpu.device();
        let spv = shaders::compile("sky", shaders::SKY)?;
        let module = shaders::create_module(gpu.device(), &spv)?;
        let stages = [
            pipeline::stage(vk::ShaderStageFlags::VERTEX, module, c"vs_main"),
            pipeline::stage(vk::ShaderStageFlags::FRAGMENT, module, c"fs_main"),
        ];
        let layout = pipeline::create_layout(device, &[uniform_layout, texture_layout])?;
        let pipeline = pipeline::build_pipeline(device, &stages, layout, render_pass, false, None);
        // SAFETY: pipeline creation (success or failure) consumed the
        // module reference.
        unsafe { device.destroy_shader_module(module, None) };
        Ok(Self { layout, pipeline: pipeline? })
    }

    /// Bind `[uniform set, panorama set]` and draw.
    pub(crate) fn record(
        &self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        sets: &[vk::DescriptorSet],
        width: u32,
        height: u32,
    ) {
        pipeline::record_tri(
            device,
            command_buffer,
            self.pipeline,
            self.layout,
            sets,
            width,
            height,
        );
    }

    /// Destroy the pipeline and its layout while the device lives.
    pub(crate) fn destroy(&self, gpu: &Gpu) {
        // SAFETY: live handles, called once from Renderer::drop.
        unsafe {
            gpu.device().destroy_pipeline(self.pipeline, None);
            gpu.device().destroy_pipeline_layout(self.layout, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn uv_of_axis_directions() {
        let (u, v) = equirect_uv(&Vec3::new(0.0, 0.0, 1.0));
        assert!(close(u, 0.75) && close(v, 0.5), "+z: {u} {v}");
        let (u, v) = equirect_uv(&Vec3::new(1.0, 0.0, 0.0));
        assert!(close(u, 0.5) && close(v, 0.5), "+x: {u} {v}");
        let (u, v) = equirect_uv(&Vec3::new(0.0, 0.0, -1.0));
        assert!(close(u, 0.25) && close(v, 0.5), "-z: {u} {v}");
        // Zenith and nadir pin v; u at atan2(0, 0) is 0 -> 0.5.
        let (u, v) = equirect_uv(&Vec3::new(0.0, 1.0, 0.0));
        assert!(close(u, 0.5) && close(v, 0.0), "+y: {u} {v}");
        let (_, v) = equirect_uv(&Vec3::new(0.0, -1.0, 0.0));
        assert!(close(v, 1.0), "-y: {v}");
        // A non-axis direction has unit length; uv must not care.
        let (u, _) = equirect_uv(&Vec3::new(0.0, 0.0, 3.5));
        assert!(close(u, 0.75), "scaled +z: {u}");
    }

    #[test]
    fn cpu_sample_reproduces_texel_centers_and_blends() {
        // Two pixels wide, one tall: red | green.
        let tex = [255, 0, 0, 255, 0, 255, 0, 255];
        assert_eq!(sample_cpu(&tex, 2, 1, 0.25, 0.5), [255, 0, 0, 255]);
        assert_eq!(sample_cpu(&tex, 2, 1, 0.75, 0.5), [0, 255, 0, 255]);
        // On the seam between them: the u wrap mixes red and green.
        assert_eq!(sample_cpu(&tex, 2, 1, 0.0, 0.5), [128, 128, 0, 255]);
        // Above the top row clamps to the top texels.
        assert_eq!(sample_cpu(&tex, 2, 1, 0.25, 0.0), [255, 0, 0, 255]);
    }

    #[test]
    #[expect(
        clippy::float_cmp,
        reason = "exact round-trip of IEEE-representable constants through fixed bytes"
    )]
    fn param_bytes_layout_is_stable() {
        let id = Mat3([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        let bytes = param_bytes(&id, [0.5, 0.25]);
        assert_eq!(bytes.len(), 80);
        let word =
            |i: usize| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().expect("four bytes"));
        // Identity rotation: columns 0..2 carry the basis, column 3 is
        // (0,0,0,1), then the tan halves, then padding.
        assert_eq!(word(0), 1.0);
        assert_eq!(word(5), 1.0);
        assert_eq!(word(10), 1.0);
        assert_eq!(word(15), 1.0);
        assert_eq!(word(11), 0.0);
        assert_eq!(word(16), 0.5);
        assert_eq!(word(17), 0.25);
        assert_eq!(&bytes[72..], &[0u8; 8]);
    }
}
