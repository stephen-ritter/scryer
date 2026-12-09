//! The lit planet: an indexed mesh pipeline drawing equirectangular
//! albedo (plus optional tangent-space normals) under one sun
//! direction, Lambert, with depth.
//!
//! The uniform payload is [`param_bytes`]: model (unit sphere to
//! inertial, radius-scaled), view, projection, and the sun vector with
//! a normal-map enable in `w`. The shade model —
//! `albedo * (AMBIENT + max(dot(n, sun), 0))`, `AMBIENT = 0.05` — is
//! mirrored by [`shade_cpu`] so GPU tests can predict pixels exactly.

use ash::vk;

use crate::camera::Mat4;
use crate::device::Gpu;
use crate::mesh::Mesh;
use crate::pipeline::{self, PipelineError};
use crate::shaders;
use scene_core::math::{mat_transpose, Mat3, Vec3};

/// Ambient floor of the shade model, matching `planet.wgsl`.
pub const AMBIENT: f64 = 0.05;

/// Build the model matrix: unit-sphere local coordinates to inertial,
/// `c_bn` is the body attitude (`v_B = C_BN v_N`), `r_bn` its origin,
/// `radius` scales the unit mesh.
#[must_use]
pub fn model_matrix(c_bn: &Mat3, r_bn: Vec3, radius: f64) -> Mat4 {
    model_matrix_axes(c_bn, r_bn, Vec3::new(radius, radius, radius))
}

/// [`model_matrix`] with independent body-frame axis scales (the wire's
/// per-axis spacecraft `scale`).
///
/// Non-uniform scales skew normals — the shader transforms normals by
/// the model matrix itself — so keep the three factors close together.
#[must_use]
pub fn model_matrix_axes(c_bn: &Mat3, r_bn: Vec3, scale: Vec3) -> Mat4 {
    let c_nb = mat_transpose(c_bn);
    let column = |k: usize| {
        let factor = [scale.x, scale.y, scale.z][k];
        [
            (factor * c_nb.0[0][k]) as f32,
            (factor * c_nb.0[1][k]) as f32,
            (factor * c_nb.0[2][k]) as f32,
            0.0,
        ]
    };
    [column(0), column(1), column(2), [r_bn.x as f32, r_bn.y as f32, r_bn.z as f32, 1.0]]
}

/// Local-to-camera transform for a scene drawn rebased at the camera:
/// [`model_matrix_axes`] at `r_bn - r_cn`, with both inertial positions
/// and the difference taken in `f64`.
///
/// The subtraction cannot wait for the shader: at planetary distances
/// an `f32` position carries metres of error, and a body placed 200 m
/// from a camera 25,000 km from the origin would arrive displaced (or,
/// for a mesh a few metres across, not arrive at all). Pair with
/// [`crate::camera::view_rebased`], which is what a scene draw uses.
#[must_use]
#[expect(
    clippy::similar_names,
    reason = "r_bn / r_cn are the Basilisk convention names for body and camera origins"
)]
pub fn model_matrix_rebased(c_bn: &Mat3, r_bn: Vec3, r_cn: Vec3, scale: Vec3) -> Mat4 {
    model_matrix_axes(c_bn, r_bn - r_cn, scale)
}

/// The shader's uniform payload: model, view, projection (all
/// column-major `mat4`), then the sun vector with `.w` as the
/// normal-map flag. 208 bytes.
#[must_use]
pub fn param_bytes(
    model: &Mat4,
    view: &Mat4,
    proj: &Mat4,
    sun_dir: Vec3,
    normal_map_on: bool,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(208);
    for matrix in [model, view, proj] {
        for column in matrix {
            for word in column {
                out.extend_from_slice(&word.to_le_bytes());
            }
        }
    }
    let sun = sun_dir.normalized().unwrap_or(Vec3::new(0.0, 0.0, 1.0));
    for value in [sun.x as f32, sun.y as f32, sun.z as f32] {
        out.extend_from_slice(&value.to_le_bytes());
    }
    let flag = f32::from(normal_map_on);
    out.extend_from_slice(&flag.to_le_bytes());
    out
}

/// Lambert shade at a surface whose world normal is `normal`, facing
/// the unit sun direction (`ts_normal` applies a tangent-space normal
/// map in the frame `(tangent_u, tangent_v, normal)` first).
#[must_use]
pub fn shade_cpu(
    normal: [f64; 3],
    tangent_u: [f64; 3],
    tangent_v: [f64; 3],
    ts_normal: Option<[f64; 3]>,
    sun_dir: Vec3,
) -> f64 {
    let n = ts_normal.map_or_else(
        || normalize3(normal),
        |ts| {
            let ts = normalize3(ts);
            let tu = normalize3(tangent_u);
            let tv = normalize3(tangent_v);
            normalize3(core::array::from_fn(|k| {
                ts[2].mul_add(normal[k], ts[0].mul_add(tu[k], ts[1] * tv[k]))
            }))
        },
    );
    let s = sun_dir.normalized().unwrap_or(Vec3::new(0.0, 0.0, 1.0));
    let lambert = n[2].mul_add(s.z, n[0].mul_add(s.x, n[1] * s.y)).max(0.0);
    AMBIENT + lambert
}

fn normalize3(v: [f64; 3]) -> [f64; 3] {
    let len = v[2].mul_add(v[2], v[0].mul_add(v[0], v[1] * v[1])).sqrt().max(1e-30);
    [v[0] / len, v[1] / len, v[2] / len]
}

/// The planet pipeline: three descriptor sets (object uniforms at 0,
/// albedo at 1, tangent-space normal map at 2), depth-tested and
/// depth-writing — bodies occlude each other and the sky behind them.
pub struct Planet {
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl Planet {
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
        let spv = shaders::compile("planet", shaders::PLANET)?;
        let module = shaders::create_module(gpu, &spv)?;
        let stages = [
            pipeline::stage(vk::ShaderStageFlags::VERTEX, module, c"vs_main"),
            pipeline::stage(vk::ShaderStageFlags::FRAGMENT, module, c"fs_main"),
        ];
        // Same layout object reused for sets 1 and 2: one binding slot
        // for the sampled image and its sampler, twice.
        let layout =
            pipeline::create_layout(device, &[uniform_layout, texture_layout, texture_layout])?;
        let vertex = pipeline::VertexLayout::interleaved_pos_normal_uv();
        let pipeline =
            pipeline::build_pipeline(device, &stages, layout, render_pass, true, Some(&vertex));
        // SAFETY: pipeline creation (success or failure) consumed the
        // module reference.
        unsafe { device.destroy_shader_module(module, None) };
        Ok(Self { layout, pipeline: pipeline? })
    }

    /// Bind `[uniforms, albedo, normal]`, the mesh's buffers, and draw.
    pub(crate) fn record(
        &self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        sets: &[vk::DescriptorSet],
        mesh: &Mesh,
        width: u32,
        height: u32,
    ) {
        let (viewport, scissor) = pipeline::view_scissor(width, height);
        // SAFETY: pipeline, layout, sets, and both buffers are live and
        // match the render pass this command buffer is inside of; the
        // index buffer holds at least index_count u32 values.
        unsafe {
            device.cmd_bind_pipeline(
                command_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline,
            );
            device.cmd_bind_vertex_buffers(command_buffer, 0, &[mesh.vertex.buffer], &[0]);
            device.cmd_bind_index_buffer(
                command_buffer,
                mesh.index.buffer,
                0,
                vk::IndexType::UINT32,
            );
            device.cmd_bind_descriptor_sets(
                command_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                self.layout,
                0,
                sets,
                &[],
            );
            device.cmd_set_viewport_with_count(command_buffer, &[viewport]);
            device.cmd_set_scissor_with_count(command_buffer, &[scissor]);
            device.cmd_draw_indexed(command_buffer, mesh.index_count, 1, 0, 0, 0);
        }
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

    #[test]
    #[expect(
        clippy::float_cmp,
        reason = "exact byte-for-byte checks of values this test placed there"
    )]
    fn model_matrix_scales_rotates_and_translates() {
        use scene_core::math::mrp_to_dcm;
        // 90 deg about +z, radius 2, origin (1,2,3): local +x lands at
        // world +y*2 + origin.
        let sigma = Vec3::new(0.0, 0.0, (std::f64::consts::FRAC_PI_2 / 4.0).tan());
        let model = model_matrix(&mrp_to_dcm(&sigma), Vec3::new(1.0, 2.0, 3.0), 2.0);
        // Column-major: column 0 is the image of local +x.
        let (x0, x1, x2, _) = (model[0][0], model[0][1], model[0][2], model[0][3]);
        assert!(x0.abs() < 1e-6 && (x1 - 2.0).abs() < 1e-5 && x2.abs() < 1e-6, "{x0} {x1} {x2}");
        assert_eq!(model[3], [1.0, 2.0, 3.0, 1.0]);
    }

    #[test]
    fn rebasing_puts_a_far_body_where_a_near_one_would_be() {
        let camera = Vec3::new(0.0, 2.5e7, 0.0);
        let deputy = Vec3::new(0.0, 2.5e7 + 200.0, 0.0);
        let model = model_matrix_rebased(&Mat3::IDENTITY, deputy, camera, Vec3::new(1.0, 1.0, 1.0));
        assert!((f64::from(model[3][1]) - 200.0).abs() < 1e-3, "{:?}", model[3]);
        // At 2.5e7 the f32 quantum is about 1.5 m: one spacecraft
        // across, and the shader adds every mesh coordinate to the
        // translation at that magnitude.
        let absolute = camera.y as f32;
        assert!(absolute * f32::EPSILON > 1.4, "grid at the inertial origin: {absolute}");
        // Rebased at the camera the same arithmetic resolves a
        // fraction of a micrometre, so a 3 m mesh keeps its shape.
        let rebased = f64::from(model[3][1]);
        assert!(rebased * f64::from(f32::EPSILON) < 2.4e-5, "rebased grid: {rebased}");
    }

    #[test]
    fn axis_scales_stretch_local_axes_before_rotation() {
        use scene_core::math::mrp_to_dcm;
        // 90 deg about +z, scales (2,1,3): local +x lands on world +y
        // stretched by the x factor, local +z stays on world +z by 3.
        let sigma = Vec3::new(0.0, 0.0, (std::f64::consts::FRAC_PI_2 / 4.0).tan());
        let model = model_matrix_axes(&mrp_to_dcm(&sigma), Vec3::ZERO, Vec3::new(2.0, 1.0, 3.0));
        assert!((model[0][1] - 2.0).abs() < 1e-5, "{}", model[0][1]);
        assert!((model[1][0] + 1.0).abs() < 1e-5, "{}", model[1][0]);
        assert!((model[2][2] - 3.0).abs() < 1e-5, "{}", model[2][2]);
    }

    #[test]
    fn param_bytes_is_208_bytes_of_known_words() {
        let m = [[1.0; 4]; 4];
        let bytes = param_bytes(&m, &m, &m, Vec3::new(0.0, 0.0, 3.0), true);
        assert_eq!(bytes.len(), 208);
        // Three 64-byte matrices, then the normalized sun (0,0,1) in
        // words 48..51 with the normal-map flag in w.
        assert_eq!(&bytes[0..4], &1.0f32.to_le_bytes());
        assert_eq!(&bytes[192..196], &0.0f32.to_le_bytes());
        assert_eq!(&bytes[200..204], &1.0f32.to_le_bytes());
        assert_eq!(&bytes[204..208], &1.0f32.to_le_bytes());
    }

    #[test]
    fn shade_cpu_matches_the_shader_model() {
        let sun = Vec3::new(0.0, 0.0, 1.0);
        // Facing the sun: ambient + 1.
        let lit = shade_cpu([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], None, sun);
        assert!((lit - (AMBIENT + 1.0)).abs() < 1e-12, "{lit}");
        // Perpendicular: ambient only; away: still ambient (clamped).
        let edge = shade_cpu([1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], None, sun);
        assert!((edge - AMBIENT).abs() < 1e-12, "{edge}");
        let back = shade_cpu([0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], None, sun);
        assert!((back - AMBIENT).abs() < 1e-12, "{back}");
        // A +x-tilted tangent normal (ts = (0.6,0,0.8)) with sun +x:
        // world n = 0.6*T + 0.8*N, lambert = dot with (1,0,0) = 0.6.
        let tilted = shade_cpu(
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            Some([0.6, 0.0, 0.8]),
            Vec3::new(1.0, 0.0, 0.0),
        );
        assert!((tilted - (AMBIENT + 0.6)).abs() < 1e-9, "{tilted}");
    }
}
