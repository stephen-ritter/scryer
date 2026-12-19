//! The spacecraft surface pipeline: normal, metal-roughness and emissive maps under one sun.
//!
//! [`craft_cpu`] mirrors `craft.wgsl` so GPU tests can predict pixels.

use ash::vk;

use crate::camera::Mat4;
use crate::device::Gpu;
use crate::material::{linear_to_srgb, srgb_to_linear, Material};
use crate::mesh::Mesh;
use crate::pipeline::{self, PipelineError};
use crate::shaders;
use crate::texture::Texture;
use scene_core::math::Vec3;

/// Descriptor sets the pipeline binds: uniforms, then five maps.
pub const SETS: u32 = 6;

/// Normal-incidence reflectance of a dielectric, matching `craft.wgsl`.
const DIELECTRIC_F0: f64 = 0.04;

/// Roughness floor, matching `craft.wgsl`.
const MIN_ROUGHNESS: f64 = 0.05;

/// What a spacecraft material adds to its base colour.
#[derive(Clone, Copy, Debug, Default)]
pub struct Surface<'a> {
    /// Shade with metal and roughness; `false` keeps [`Material::CRAFT`] lighting.
    pub pbr: bool,
    /// Roughness `0..=1`, multiplied by the roughness map's green channel.
    pub roughness: f32,
    /// Metalness `0..=1`, multiplied by the metalness map's blue channel.
    pub metallic: f32,
    /// Emitted colour, sRGB-encoded `0..=1`; added after lighting, unaffected by eclipse.
    pub emission: [f32; 3],
    /// Tangent-space normal map, green toward the top of the image.
    pub normal_map: Option<&'a Texture>,
    /// Roughness in the green channel.
    pub roughness_map: Option<&'a Texture>,
    /// Metalness in the blue channel.
    pub metallic_map: Option<&'a Texture>,
    /// Multiplies `emission`.
    pub emissive_map: Option<&'a Texture>,
}

/// Uniform payload: model, view, projection, sun, light, surface and emission words.
#[must_use]
pub fn param_bytes(
    model: &Mat4,
    view: &Mat4,
    proj: &Mat4,
    sun_dir: Vec3,
    material: &Material,
    surface: &Surface<'_>,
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
    let flag = |on: bool| f32::from(u8::from(on));
    let words = [
        [sun.x as f32, sun.y as f32, sun.z as f32, 0.0],
        [
            material.ambient as f32,
            material.intensity as f32,
            flag(surface.pbr),
            flag(surface.normal_map.is_some()),
        ],
        [
            surface.roughness,
            surface.metallic,
            flag(surface.roughness_map.is_some()),
            flag(surface.metallic_map.is_some()),
        ],
        [
            surface.emission[0],
            surface.emission[1],
            surface.emission[2],
            flag(surface.emissive_map.is_some()),
        ],
    ];
    for word in words.iter().flatten() {
        out.extend_from_slice(&word.to_le_bytes());
    }
    out
}

/// One surface point for [`craft_cpu`], every vector unit length and in one frame.
#[derive(Clone, Copy, Debug)]
pub struct CraftPoint {
    /// Shading normal.
    pub normal: [f64; 3],
    /// Toward the sun.
    pub sun: [f64; 3],
    /// Toward the camera.
    pub view: [f64; 3],
}

/// CPU reference of `craft.wgsl`'s colour for sRGB `albedo` with no maps bound.
#[must_use]
pub fn craft_cpu(
    material: &Material,
    surface: &Surface<'_>,
    albedo: [f64; 3],
    point: CraftPoint,
) -> [f64; 3] {
    let CraftPoint { normal: n, sun: l, view: v } = point;
    let n_dot_l = dot(n, l).max(0.0);
    let base = albedo.map(|c| srgb_to_linear(c.clamp(0.0, 1.0)));
    let brdf = surface.pbr.then(|| {
        let roughness = f64::from(surface.roughness).clamp(MIN_ROUGHNESS, 1.0);
        metal_roughness(base, roughness, f64::from(surface.metallic).clamp(0.0, 1.0), n, l, v)
    });
    core::array::from_fn(|k| {
        let lit = brdf.map_or_else(
            || base[k] * material.intensity.mul_add(n_dot_l, material.ambient),
            |brdf| {
                let sun = std::f64::consts::PI * material.intensity * n_dot_l;
                base[k].mul_add(material.ambient, brdf[k] * sun)
            },
        );
        linear_to_srgb(lit + srgb_to_linear(f64::from(surface.emission[k])))
    })
}

/// glTF's metal-roughness BRDF, as `craft.wgsl` evaluates it.
fn metal_roughness(
    base: [f64; 3],
    roughness: f64,
    metal: f64,
    n: [f64; 3],
    l: [f64; 3],
    v: [f64; 3],
) -> [f64; 3] {
    let n_dot_l = dot(n, l).max(0.0);
    let n_dot_v = dot(n, v).max(1e-4);
    let h = normalize3(core::array::from_fn(|k| l[k] + v[k]));
    let n_dot_h = dot(n, h).max(0.0);
    let v_dot_h = dot(v, h).max(0.0);
    let a2 = roughness.powi(4);
    let d_denominator = (n_dot_h * n_dot_h).mul_add(a2 - 1.0, 1.0);
    let distribution = a2 / (std::f64::consts::PI * d_denominator * d_denominator);
    let visibility = 0.5
        / n_dot_l.mul_add(
            (n_dot_v * n_dot_v).mul_add(1.0 - a2, a2).sqrt(),
            n_dot_v * (n_dot_l * n_dot_l).mul_add(1.0 - a2, a2).sqrt(),
        );
    let specular = distribution * visibility;
    let schlick = (1.0 - v_dot_h).powi(5);
    let f_dielectric = (1.0 - DIELECTRIC_F0).mul_add(schlick, DIELECTRIC_F0);
    core::array::from_fn(|k| {
        let dielectric =
            (base[k] / std::f64::consts::PI).mul_add(1.0 - f_dielectric, specular * f_dielectric);
        let conductor = specular * (1.0 - base[k]).mul_add(schlick, base[k]);
        (conductor - dielectric).mul_add(metal, dielectric)
    })
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[2].mul_add(b[2], a[0].mul_add(b[0], a[1] * b[1]))
}

fn normalize3(v: [f64; 3]) -> [f64; 3] {
    let len = dot(v, v).sqrt().max(1e-30);
    v.map(|c| c / len)
}

/// Spacecraft surface pipeline: uniforms at set 0, then albedo, normal, roughness,
/// metalness and emissive maps at sets 1 to 5; depth-tested.
pub struct Craft {
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl Craft {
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
        let (layout, pipeline) = pipeline::compile_pipeline(
            gpu,
            "craft",
            shaders::CRAFT,
            &[
                uniform_layout,
                texture_layout,
                texture_layout,
                texture_layout,
                texture_layout,
                texture_layout,
            ],
            render_pass,
            true,
            Some(&pipeline::VertexLayout::interleaved_pos_normal_uv()),
        )?;
        Ok(Self { layout, pipeline })
    }

    /// Bind the uniform set and the five map sets, the mesh's buffers, and draw.
    pub(crate) fn record(
        &self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        sets: &[vk::DescriptorSet],
        mesh: &Mesh,
        width: u32,
        height: u32,
    ) {
        pipeline::record_mesh(
            device,
            command_buffer,
            (self.pipeline, self.layout),
            sets,
            mesh,
            (width, height),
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

    const GRAY: [f64; 3] = [140.0 / 255.0; 3];
    const FACING: CraftPoint =
        CraftPoint { normal: [0.0, 0.0, 1.0], sun: [0.0, 0.0, 1.0], view: [0.0, 0.0, 1.0] };

    #[test]
    fn without_pbr_a_craft_lights_as_the_planet_pipeline_lights_it() {
        let material = Material::CRAFT;
        let tilted = CraftPoint { sun: normalize3([0.6, 0.0, 0.8]), ..FACING };
        for point in [FACING, tilted] {
            let got = craft_cpu(&material, &Surface::default(), GRAY, point);
            let want = material.pixel(GRAY, material.shade(dot(point.normal, point.sun)), 0.0);
            for (g, w) in got.iter().zip(want) {
                assert!((g - w).abs() < 1e-12, "got {got:?}, want {want:?}");
            }
        }
    }

    #[test]
    fn a_rough_dielectric_reads_close_to_the_plain_craft_lighting() {
        let rough = Surface { pbr: true, roughness: 1.0, ..Surface::default() };
        let tilted = CraftPoint { sun: normalize3([0.6, 0.0, 0.8]), ..FACING };
        for point in [FACING, tilted] {
            let plain = craft_cpu(&Material::CRAFT, &Surface::default(), GRAY, point)[0];
            let pbr = craft_cpu(&Material::CRAFT, &rough, GRAY, point)[0];
            assert!((pbr - plain).abs() < 0.04, "pbr {pbr:.3} against plain {plain:.3}");
        }
    }

    #[test]
    fn a_polished_metal_is_bright_toward_the_mirror_angle_and_dark_away_from_it() {
        let polished = Surface { pbr: true, roughness: 0.2, metallic: 1.0, ..Surface::default() };
        let sun = normalize3([0.5, 0.0, 0.866]);
        let mirror =
            CraftPoint { normal: [0.0, 0.0, 1.0], sun, view: normalize3([-0.5, 0.0, 0.866]) };
        let away = CraftPoint { view: normalize3([0.0, 0.6, 0.8]), ..mirror };
        let lit = craft_cpu(&Material::CRAFT, &polished, GRAY, mirror)[0];
        let dark = craft_cpu(&Material::CRAFT, &polished, GRAY, away)[0];
        assert!(lit > 0.95, "the mirror angle shows the sun: {lit:.3}");
        assert!(dark < 0.2, "a metal has no diffuse colour off the mirror angle: {dark:.3}");
    }

    #[test]
    fn emission_shows_in_shadow_and_eclipse() {
        let glowing = Surface { emission: [1.0, 0.0, 0.0], ..Surface::default() };
        let dark = Material::CRAFT.eclipsed(0.0);
        let behind = CraftPoint { sun: [0.0, 0.0, -1.0], ..FACING };
        let got = craft_cpu(&dark, &glowing, GRAY, behind);
        assert!(got[0] > 0.999 && got[1] < 0.2, "the red glow stands alone: {got:?}");
    }

    #[test]
    // The words compare exactly with the values this test placed there.
    #[allow(clippy::float_cmp)]
    fn param_bytes_is_256_bytes_with_the_surface_last() {
        let identity = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let surface = Surface {
            pbr: true,
            roughness: 0.25,
            metallic: 0.5,
            emission: [0.1, 0.2, 0.3],
            ..Surface::default()
        };
        let bytes = param_bytes(
            &identity,
            &identity,
            &identity,
            Vec3::new(0.0, 0.0, 2.0),
            &Material::CRAFT,
            &surface,
        );
        assert_eq!(bytes.len(), 256);
        let word =
            |i: usize| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().expect("4 bytes"));
        assert_eq!([word(48), word(49), word(50)], [0.0, 0.0, 1.0], "the sun, normalized");
        assert_eq!([word(52), word(53), word(54), word(55)], [0.097, 1.35, 1.0, 0.0]);
        assert_eq!([word(56), word(57), word(58), word(59)], [0.25, 0.5, 0.0, 0.0]);
        assert_eq!([word(60), word(61), word(62), word(63)], [0.1, 0.2, 0.3, 0.0]);
    }
}
