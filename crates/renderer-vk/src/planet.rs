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
    let c_nb = mat_transpose(c_bn);
    [
        [
            (radius * c_nb.0[0][0]) as f32,
            (radius * c_nb.0[1][0]) as f32,
            (radius * c_nb.0[2][0]) as f32,
            0.0,
        ],
        [
            (radius * c_nb.0[0][1]) as f32,
            (radius * c_nb.0[1][1]) as f32,
            (radius * c_nb.0[2][1]) as f32,
            0.0,
        ],
        [
            (radius * c_nb.0[0][2]) as f32,
            (radius * c_nb.0[1][2]) as f32,
            (radius * c_nb.0[2][2]) as f32,
            0.0,
        ],
        [r_bn.x as f32, r_bn.y as f32, r_bn.z as f32, 1.0],
    ]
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
