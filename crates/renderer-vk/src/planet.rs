//! The lit mesh: an indexed mesh pipeline drawing albedo (plus optional
//! tangent-space normals) under one sun direction, Lambert, with depth.
//!
//! The uniform payload is [`param_bytes`]: model (unit sphere to
//! inertial, radius-scaled), view, projection, the sun vector with a
//! normal-map enable in `w`, the surface's [`Material`], and the shape of
//! its grazing glow. The shade model — lambert at the normal, then
//! [`Material::shade`], plus [`Material::haze`] where the view grazes — is
//! mirrored by [`shade_cpu`] and [`haze_cpu`] so GPU tests can predict
//! pixels exactly.

use ash::vk;

use crate::camera::Mat4;
use crate::device::Gpu;
use crate::material::Material;
use crate::mesh::Mesh;
use crate::pipeline::{self, PipelineError};
use crate::shaders;
use scene_core::math::{mat_transpose, Mat3, Vec3};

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
/// column-major `mat4`), the sun vector with `.w` as the normal-map
/// flag, then the surface material and the shape of its grazing glow.
/// 256 bytes.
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

/// The unit normal a fragment shades with: the mesh normal, or that normal
/// steered by a tangent-space normal map in the frame
/// `(tangent_u, tangent_v, normal)`.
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

/// Shade factor at a surface whose world normal is `normal`, facing the unit
/// sun direction, as that surface's `material` turns light into a pixel.
///
/// `ts_normal` applies a tangent-space normal map in the frame
/// `(tangent_u, tangent_v, normal)` first.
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

/// Grazing glow at the surface [`shade_cpu`] shades — the CPU twin of the
/// shader's `glow`, and the only part of the shade model that needs to know
/// where the camera is.
///
/// `view_dir` points from that surface point toward the camera. In a scene
/// drawn rebased at the camera that is `-normalize(world_pos)`; pass the
/// geometric pair and the twin holds for any frame.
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
        let module = shaders::create_module(gpu.device(), &spv)?;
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
    fn param_bytes_is_256_bytes_of_known_words() {
        let m = [[1.0; 4]; 4];
        let bytes = param_bytes(&m, &m, &m, Vec3::new(0.0, 0.0, 3.0), true, &Material::CRAFT);
        assert_eq!(bytes.len(), 256);
        // Three 64-byte matrices, then the normalized sun (0,0,1) in
        // words 48..51 with the normal-map flag in w.
        assert_eq!(&bytes[0..4], &1.0f32.to_le_bytes());
        assert_eq!(&bytes[192..196], &0.0f32.to_le_bytes());
        assert_eq!(&bytes[200..204], &1.0f32.to_le_bytes());
        assert_eq!(&bytes[204..208], &1.0f32.to_le_bytes());
        // Then the surface: ambient, intensity, the linear-lighting flag and
        // the glow, in the order `planet.wgsl` reads them.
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
            // And the shape of the glow the shader will apply: width first,
            // then the daylight window, then the tint it mixes with.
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
        // Facing the sun: ambient plus one full lambert. Perpendicular and
        // away: the floor only, the negative half clamped.
        assert!((plane([0.0, 0.0, 1.0]) - 1.05).abs() < 1e-12, "lit face");
        assert!((plane([1.0, 0.0, 0.0]) - Material::PLANET.ambient).abs() < 1e-12);
        assert!((plane([0.0, 0.0, -1.0]) - Material::PLANET.ambient).abs() < 1e-12);
        // A +x-tilted tangent normal (ts = (0.6,0,0.8)) with sun +x:
        // world n = 0.6*T + 0.8*N, lambert = dot with (1,0,0) = 0.6.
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
        // The difference this module exists for: a white surface broadside
        // to the sun, where lambert is 0 and only the floor is left.
        let white = [1.0, 1.0, 1.0];
        let planet = Material::PLANET.pixel(white, Material::PLANET.shade(0.0), 0.0);
        let craft = Material::CRAFT.pixel(white, Material::CRAFT.shade(0.0), 0.0);
        assert!(planet[0] < 0.06, "planet unlit: {planet:?}");
        // Measured on the probe sphere: Vizard's unlit white model reads
        // 88/255, where a raw multiply read 13.
        assert!(
            craft[0].mul_add(255.0, -88.0).abs() < 4.0,
            "craft unlit should land on Vizard's 88: {:?}",
            craft[0] * 255.0
        );
        // Facing the sun both saturate; the craft law gets there by cos 0.6,
        // which is where Vizard's probe sphere was already white.
        assert!(Material::PLANET.pixel(white, Material::PLANET.shade(1.0), 0.0)[0] >= 1.0);
        assert!(Material::CRAFT.pixel(white, Material::CRAFT.shade(0.6), 0.0)[0] > 0.9);
        // And the encoding is the round trip a Unity material makes: at
        // shade 1.0 a surface reads exactly its own map value.
        let mid = [0.5, 0.5, 0.5];
        let lit = Material::CRAFT.pixel(mid, 1.0, 0.0);
        assert!((lit[0] - 0.5).abs() < 1e-9, "shade 1.0 must be neutral: {lit:?}");
    }

    #[test]
    fn the_glow_twins_agree_from_centre_to_limb() {
        // A unit sphere centred 10 units down the boresight (+z) of a camera
        // at the origin, sun behind that camera: `a` is the angle of a surface
        // point from the sub-camera point, so `a` 0 faces the camera and `a`
        // near 90 deg is the limb.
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
                "twin disagrees with the material at {degrees} deg: {got}"
            );
        }
        // The shape of it, in levels: small face-on, and the measured 31-36
        // by the time the view grazes at mu 0.11. The face-on value is not
        // zero — an exponential keeps a couple of levels at the sub-camera
        // point, which is what the fitted band says Earth reads there.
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
