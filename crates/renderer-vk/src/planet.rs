//! The lit mesh pipeline: albedo with an optional normal map, one sun, depth-tested.
//!
//! [`shade_cpu`] and [`haze_cpu`] mirror the shader so GPU tests can predict pixels.

use ash::vk;

use crate::camera::Mat4;
use crate::device::Gpu;
use crate::material::Material;
use crate::mesh::Mesh;
use crate::pipeline::{self, PipelineError};
use crate::shaders;
use scene_core::math::{mat_transpose, Mat3, Vec3};

/// Model matrix from body attitude `c_bn`, origin `r_bn` and uniform scale `radius`.
#[must_use]
pub fn model_matrix(c_bn: &Mat3, r_bn: Vec3, radius: f64) -> Mat4 {
    model_matrix_axes(c_bn, r_bn, Vec3::new(radius, radius, radius))
}

/// [`model_matrix`] with a per-axis body-frame scale.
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

/// [`model_matrix_axes`] at `r_bn - r_cn`, subtracted in `f64` for camera-relative drawing.
#[must_use]
#[expect(
    clippy::similar_names,
    reason = "r_bn / r_cn are the Basilisk convention names for body and camera origins"
)]
pub fn model_matrix_rebased(c_bn: &Mat3, r_bn: Vec3, r_cn: Vec3, scale: Vec3) -> Mat4 {
    model_matrix_axes(c_bn, r_bn - r_cn, scale)
}

/// Uniform payload: model, view, projection, sun (`.w` = normal-map flag), material, glow.
#[must_use]
pub fn param_bytes(
    model: &Mat4,
    view: &Mat4,
    proj: &Mat4,
    sun_dir: Vec3,
    normal_map_on: bool,
    material: &Material,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(256);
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
    for word in material.param_words() {
        out.extend_from_slice(&word.to_le_bytes());
    }
    for word in Material::haze_words().iter().chain(Material::haze_tint_words().iter()) {
        out.extend_from_slice(&word.to_le_bytes());
    }
    out
}

/// Shading normal: the mesh normal, perturbed by an optional tangent-space normal map.
fn surface_normal(
    normal: [f64; 3],
    tangent_u: [f64; 3],
    tangent_v: [f64; 3],
    ts_normal: Option<[f64; 3]>,
) -> [f64; 3] {
    ts_normal.map_or_else(
        || normalize3(normal),
        |ts| {
            let ts = normalize3(ts);
            let tu = normalize3(tangent_u);
            let tv = normalize3(tangent_v);
            normalize3(core::array::from_fn(|k| {
                ts[2].mul_add(normal[k], ts[0].mul_add(tu[k], ts[1] * tv[k]))
            }))
        },
    )
}

/// CPU reference of the shader's shade factor.
#[must_use]
pub fn shade_cpu(
    material: &Material,
    normal: [f64; 3],
    tangent_u: [f64; 3],
    tangent_v: [f64; 3],
    ts_normal: Option<[f64; 3]>,
    sun_dir: Vec3,
) -> f64 {
    let n = surface_normal(normal, tangent_u, tangent_v, ts_normal);
    let s = sun_dir.normalized().unwrap_or(Vec3::new(0.0, 0.0, 1.0));
    material.shade(n[2].mul_add(s.z, n[0].mul_add(s.x, n[1] * s.y)))
}

/// CPU reference of the shader's grazing glow.
#[must_use]
pub fn haze_cpu(
    material: &Material,
    normal: [f64; 3],
    tangent_u: [f64; 3],
    tangent_v: [f64; 3],
    ts_normal: Option<[f64; 3]>,
    sun_dir: Vec3,
    view_dir: [f64; 3],
) -> f64 {
    let n = surface_normal(normal, tangent_u, tangent_v, ts_normal);
    let s = sun_dir.normalized().unwrap_or(Vec3::new(0.0, 0.0, 1.0));
    let v = Vec3::new(view_dir[0], view_dir[1], view_dir[2])
        .normalized()
        .unwrap_or(Vec3::new(0.0, 0.0, 1.0));
    let cos_sun = n[2].mul_add(s.z, n[0].mul_add(s.x, n[1] * s.y));
    let cos_view = n[2].mul_add(v.z, n[0].mul_add(v.x, n[1] * v.y));
    material.haze(cos_view, cos_sun)
}

fn normalize3(v: [f64; 3]) -> [f64; 3] {
    let len = v[2].mul_add(v[2], v[0].mul_add(v[0], v[1] * v[1])).sqrt().max(1e-30);
    [v[0] / len, v[1] / len, v[2] / len]
}

/// Lit mesh pipeline: uniforms at set 0, albedo at 1, normal map at 2; depth-tested.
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
        let module = shaders::create_module(gpu.device(), &spv)?;
        let stages = [
            pipeline::stage(vk::ShaderStageFlags::VERTEX, module, c"vs_main"),
            pipeline::stage(vk::ShaderStageFlags::FRAGMENT, module, c"fs_main"),
        ];
        // Sets 1 and 2 share the texture layout.
        let layout =
            pipeline::create_layout(device, &[uniform_layout, texture_layout, texture_layout])?;
        let vertex = pipeline::VertexLayout::interleaved_pos_normal_uv();
        let pipeline =
            pipeline::build_pipeline(device, &stages, layout, render_pass, true, Some(&vertex));
        // SAFETY: a created pipeline does not reference its shader module.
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
        // SAFETY: all handles are live and the index buffer holds `index_count` indices.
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
        // 90 deg about +z, radius 2, origin (1,2,3): local +x maps to 2*y + origin.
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
        // At 2.5e7 m the f32 quantum is about 1.5 m.
        let absolute = camera.y as f32;
        assert!(absolute * f32::EPSILON > 1.4, "grid at the inertial origin: {absolute}");
        // Camera-relative, the same arithmetic resolves under a micrometre.
        let rebased = f64::from(model[3][1]);
        assert!(rebased * f64::from(f32::EPSILON) < 2.4e-5, "rebased grid: {rebased}");
    }

    #[test]
    fn axis_scales_stretch_local_axes_before_rotation() {
        use scene_core::math::mrp_to_dcm;
        // 90 deg about +z, scales (2,1,3): local +x maps to 2*y, local +z to 3*z.
        let sigma = Vec3::new(0.0, 0.0, (std::f64::consts::FRAC_PI_2 / 4.0).tan());
        let model = model_matrix_axes(&mrp_to_dcm(&sigma), Vec3::ZERO, Vec3::new(2.0, 1.0, 3.0));
        assert!((model[0][1] - 2.0).abs() < 1e-5, "{}", model[0][1]);
        assert!((model[1][0] + 1.0).abs() < 1e-5, "{}", model[1][0]);
        assert!((model[2][2] - 3.0).abs() < 1e-5, "{}", model[2][2]);
    }

    #[test]
    fn param_bytes_is_256_bytes_of_known_words() {
        let m = [[1.0; 4]; 4];
        let bytes = param_bytes(&m, &m, &m, Vec3::new(0.0, 0.0, 3.0), true, &Material::CRAFT);
        assert_eq!(bytes.len(), 256);
        // Three matrices, then the sun in words 48..51 with the normal-map flag in w.
        assert_eq!(&bytes[0..4], &1.0f32.to_le_bytes());
        assert_eq!(&bytes[192..196], &0.0f32.to_le_bytes());
        assert_eq!(&bytes[200..204], &1.0f32.to_le_bytes());
        assert_eq!(&bytes[204..208], &1.0f32.to_le_bytes());
        // Then the material, in `planet.wgsl` order.
        let word = |index: usize| {
            f32::from_le_bytes(
                bytes[index * 4..index * 4 + 4].try_into().expect("a four-byte word"),
            )
        };
        #[expect(
            clippy::float_cmp,
            reason = "these words were written by the same f32 cast that reads them back"
        )]
        {
            assert_eq!(word(52), Material::CRAFT.ambient as f32);
            assert_eq!(word(53), Material::CRAFT.intensity as f32);
            assert_eq!(word(54), 1.0, "the craft material is the linear one");
            assert_eq!(word(55), 0.0, "a craft carries no air");
            // Then glow width, daylight window and tint.
            for (offset, want) in Material::haze_words().iter().enumerate() {
                assert_eq!(word(56 + offset), *want, "haze word {offset}");
            }
            for (offset, want) in Material::haze_tint_words().iter().enumerate() {
                assert_eq!(word(60 + offset), *want, "tint word {offset}");
            }
        }
    }

    #[test]
    fn shade_cpu_matches_the_shader_model() {
        let sun = Vec3::new(0.0, 0.0, 1.0);
        let plane = |n: [f64; 3]| {
            shade_cpu(&Material::PLANET, n, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], None, sun)
        };
        // Facing the sun: ambient + 1; perpendicular or away: ambient only.
        assert!((plane([0.0, 0.0, 1.0]) - 1.05).abs() < 1e-12, "lit face");
        assert!((plane([1.0, 0.0, 0.0]) - Material::PLANET.ambient).abs() < 1e-12);
        assert!((plane([0.0, 0.0, -1.0]) - Material::PLANET.ambient).abs() < 1e-12);
        // Tangent normal (0.6, 0, 0.8) with sun +x gives lambert 0.6.
        let tilted = shade_cpu(
            &Material::PLANET,
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            Some([0.6, 0.0, 0.8]),
            Vec3::new(1.0, 0.0, 0.0),
        );
        assert!((tilted - (Material::PLANET.ambient + 0.6)).abs() < 1e-9, "{tilted}");
    }

    #[test]
    fn a_planet_multiplies_its_map_and_a_craft_does_not() {
        // A white surface perpendicular to the sun gets only the ambient term.
        let white = [1.0, 1.0, 1.0];
        let planet = Material::PLANET.pixel(white, Material::PLANET.shade(0.0), 0.0);
        let craft = Material::CRAFT.pixel(white, Material::CRAFT.shade(0.0), 0.0);
        assert!(planet[0] < 0.06, "planet unlit: {planet:?}");
        // Vizard renders an unlit white model at 88/255.
        assert!(
            craft[0].mul_add(255.0, -88.0).abs() < 4.0,
            "craft unlit should land on Vizard's 88: {:?}",
            craft[0] * 255.0
        );
        // Facing the sun both saturate; the model material by cos 0.6, as in Vizard.
        assert!(Material::PLANET.pixel(white, Material::PLANET.shade(1.0), 0.0)[0] >= 1.0);
        assert!(Material::CRAFT.pixel(white, Material::CRAFT.shade(0.6), 0.0)[0] > 0.9);
        // Shade 1.0 returns the map value unchanged.
        let mid = [0.5, 0.5, 0.5];
        let lit = Material::CRAFT.pixel(mid, 1.0, 0.0);
        assert!((lit[0] - 0.5).abs() < 1e-9, "shade 1.0 must be neutral: {lit:?}");
    }

    #[test]
    fn the_cpu_glow_matches_the_material_from_centre_to_limb() {
        // Unit sphere 10 units down +z, sun behind the camera; `a` runs from
        // the sub-camera point (0) to the limb (90 deg).
        let sun = Vec3::new(0.0, 0.0, -1.0);
        let earth = Material::PLANET.with_haze(Some(15.0));
        for degrees in [0.0f64, 30.0, 60.0, 80.0, 88.0] {
            let a = degrees.to_radians();
            let n = [a.sin(), 0.0, -a.cos()];
            let position = [n[0], 0.0, 10.0 + n[2]];
            let length = position[0].hypot(position[2]);
            let view = [-position[0] / length, 0.0, -position[2] / length];
            let cos_view = n[2].mul_add(view[2], n[0] * view[0]);
            let got = haze_cpu(&earth, n, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], None, sun, view);
            assert!(
                (got - earth.haze(cos_view, -n[2])).abs() < 1e-12,
                "CPU glow disagrees with the material at {degrees} deg: {got}"
            );
        }
        // A few levels face-on, 31-36 levels at mu 0.11, as in Vizard's Earth limb.
        let on_axis = haze_cpu(
            &earth,
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            None,
            sun,
            [0.0, 0.0, -1.0],
        );
        assert!(on_axis * 255.0 < 3.0, "face-on Earth should barely glow: {on_axis}");
        let limb = earth.haze(0.1, 1.0) * 255.0;
        assert!(limb > 28.0 && limb < 38.0, "grazing Earth: {limb} levels");
        assert!(limb > 10.0 * on_axis * 255.0, "the band has to be a band");
    }
}
