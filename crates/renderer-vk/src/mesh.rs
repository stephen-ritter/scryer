//! Mesh data and the GPU-side mesh: the vertex/index buffers a
//! [`Renderer`](crate::Renderer) draws from.
//!
//! Vertices are twelve f32: position (xyz, w unused), normal (xyz),
//! uv (xy) — matching the `vec4` attribute triple of the WGSL mesh
//! pipelines (stride 48, offsets 0/16/32).
//!
//! The UV sphere is parameterized so a panorama textured onto it agrees
//! with [`equirect_uv`](crate::equirect_uv): a vertex at uv `(u, v)`
//! sits at the inertial direction that samples to exactly `(u, v)`. The
//! u seam is duplicated (vertices exist at both u = 0 and u = 1) so no
//! triangle straddles the wrap and screen-space derivatives stay sane.

use ash::vk;

use crate::device::{DeviceError, Gpu, GpuBuffer};
use crate::transfer;

/// Floats per vertex: pos(4) + normal(4) + uv(4).
pub const FLOATS_PER_VERTEX: usize = 12;

/// A CPU-side mesh: interleaved vertices ([`FLOATS_PER_VERTEX`] f32
/// each) and u32 indices.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshData {
    /// Interleaved vertex floats, 12 per vertex.
    pub vertices: Vec<f32>,
    /// Triangle-list indices into the vertex list.
    pub indices: Vec<u32>,
}

impl MeshData {
    /// Push one interleaved vertex (pos xyz, normal xyz, uv xy).
    fn push_vertex(&mut self, p: [f64; 3], n: [f64; 3], uv: [f64; 2]) {
        let mut words = [0.0f32; FLOATS_PER_VERTEX];
        for (i, value) in p.into_iter().enumerate() {
            words[i] = value as f32;
        }
        // The position's w marks this as a point: with w = 0 the model
        // matrix would drop the body's translation and every planet
        // would become a shell around the world origin.
        words[3] = 1.0;
        for (i, value) in n.into_iter().enumerate() {
            words[4 + i] = value as f32;
        }
        for (i, value) in uv.into_iter().enumerate() {
            words[8 + i] = value as f32;
        }
        self.vertices.extend_from_slice(&words);
    }
}

/// Unit-sphere position for equirect uv: `a = (u - 0.5) * 2pi` around
/// `+Y`, `phi = v * pi` down from the zenith.
#[must_use]
pub fn sphere_point(u: f64, v: f64) -> [f64; 3] {
    let (a, phi) = uv_angles(u, v);
    [phi.sin() * a.cos(), phi.cos(), phi.sin() * a.sin()]
}

/// d(point)/d(u), unnormalized (increases along longitude).
#[must_use]
pub fn sphere_dp_du(u: f64, v: f64) -> [f64; 3] {
    let (a, phi) = uv_angles(u, v);
    let two_pi = std::f64::consts::TAU;
    [two_pi * phi.sin() * -a.sin(), 0.0, two_pi * phi.sin() * a.cos()]
}

/// d(point)/d(v), unnormalized (increases southward).
#[must_use]
pub fn sphere_dp_dv(u: f64, v: f64) -> [f64; 3] {
    let (a, phi) = uv_angles(u, v);
    let pi = std::f64::consts::PI;
    [pi * phi.cos() * a.cos(), -pi * phi.sin(), pi * phi.cos() * a.sin()]
}

fn uv_angles(u: f64, v: f64) -> (f64, f64) {
    ((u - 0.5) * std::f64::consts::TAU, v * std::f64::consts::PI)
}

/// A UV sphere: `segments` longitudes by `rings` latitudes, textured
/// for the equirect convention above.
///
/// Vertex count is `(rings + 1) * (segments + 1)` (poles are full
/// rings; the u seam is duplicated), so keep both counts modest —
/// 48 x 24 is a round planet.
///
/// # Panics
///
/// If `segments < 3` or `rings < 2`.
#[must_use]
pub fn uv_sphere(segments: u32, rings: u32) -> MeshData {
    assert!(segments >= 3 && rings >= 2, "a sphere needs real dimensions");
    let stride = segments + 1;
    let mut mesh = MeshData {
        vertices: Vec::with_capacity(
            usize::try_from((rings + 1) * stride).unwrap() * FLOATS_PER_VERTEX,
        ),
        indices: Vec::with_capacity(usize::try_from(rings * segments * 6).unwrap()),
    };
    for row in 0..=rings {
        let v = f64::from(row) / f64::from(rings);
        for col in 0..=segments {
            let u = f64::from(col) / f64::from(segments);
            let p = sphere_point(u, v);
            mesh.push_vertex(p, p, [u, v]);
        }
    }
    for row in 0..rings {
        for col in 0..segments {
            let a = row * stride + col;
            let b = a + 1;
            let c = a + stride;
            let d = c + 1;
            mesh.indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    mesh
}

/// A mesh uploaded to device-local vertex and index buffers. Tied to
/// the [`Renderer`](crate::Renderer) that uploaded it.
pub struct Mesh {
    pub(crate) vertex: GpuBuffer,
    pub(crate) index: GpuBuffer,
    /// Number of indices to draw.
    pub(crate) index_count: u32,
}

impl std::fmt::Debug for Mesh {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Mesh").field("index_count", &self.index_count).finish_non_exhaustive()
    }
}

impl Mesh {
    /// Upload `data` (staging -> device-local, fenced).
    ///
    /// # Errors
    ///
    /// [`DeviceError::Vk`] on allocation or transfer failure.
    ///
    /// # Panics
    ///
    /// If the vertex list is not a multiple of [`FLOATS_PER_VERTEX`].
    pub fn upload(
        gpu: &Gpu,
        command_pool: vk::CommandPool,
        data: &MeshData,
    ) -> Result<Self, DeviceError> {
        assert!(
            data.vertices.len().is_multiple_of(FLOATS_PER_VERTEX),
            "vertex floats must come in full vertices"
        );
        // SAFETY: casting a Vec<f32> slice to its byte image; f32 has no
        // padding and every bit pattern is valid.
        let vertex_bytes = unsafe {
            std::slice::from_raw_parts(
                data.vertices.as_ptr().cast::<u8>(),
                std::mem::size_of_val(data.vertices.as_slice()),
            )
        };
        let vertex = transfer::upload_buffer(
            gpu,
            command_pool,
            vertex_bytes,
            vk::BufferUsageFlags::VERTEX_BUFFER,
        )?;
        // SAFETY: as above for u32 indices.
        let index_bytes = unsafe {
            std::slice::from_raw_parts(
                data.indices.as_ptr().cast::<u8>(),
                std::mem::size_of_val(data.indices.as_slice()),
            )
        };
        let index = transfer::upload_buffer(
            gpu,
            command_pool,
            index_bytes,
            vk::BufferUsageFlags::INDEX_BUFFER,
        )?;
        Ok(Self { vertex, index, index_count: data.indices.len() as u32 })
    }

    /// Release both buffers. Call while the device lives.
    pub(crate) fn destroy(self, gpu: &Gpu) {
        gpu.destroy_buffer(self.vertex);
        gpu.destroy_buffer(self.index);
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
    fn uv_sphere_is_a_unit_sphere_where_it_should_be() {
        let mesh = uv_sphere(48, 24);
        assert_eq!(mesh.vertices.len() % FLOATS_PER_VERTEX, 0);
        assert_eq!(mesh.indices.len(), 48 * 24 * 6);
        for vertex in mesh.vertices.chunks(FLOATS_PER_VERTEX) {
            let p = [vertex[0], vertex[1], vertex[2]];
            let norm = p[2].mul_add(p[2], p[0].mul_add(p[0], p[1] * p[1])).sqrt();
            assert!((norm - 1.0).abs() < 1e-6, "off-sphere vertex {p:?}");
            // Normal equals position on the unit sphere.
            assert_eq!(&[vertex[4], vertex[5], vertex[6]], &[p[0], p[1], p[2]]);
            assert!((0.0..=1.0).contains(&vertex[8]) && (0.0..=1.0).contains(&vertex[9]));
            // Position carries w = 1: a point, not a direction.
            assert_eq!(vertex[3], 1.0);
        }
        // Poles: first ring at +Y (zenith, v = 0), last at -Y.
        assert!((mesh.vertices[1] - 1.0).abs() < 1e-6);
        let last_row = mesh.vertices.len() - 4 * FLOATS_PER_VERTEX;
        assert!((mesh.vertices[last_row + 1] + 1.0).abs() < 1e-6);
    }

    #[test]
    fn sphere_parameterization_agrees_with_its_derivatives() {
        // At (u, v) = (0.25, 0.5): the equator point at atan2(z, x) =
        // -pi/2, i.e. -z; longitude increases toward +x, latitude
        // (v) toward -y (south).
        let p = sphere_point(0.25, 0.5);
        assert!(p[0].abs() < 1e-9 && p[1].abs() < 1e-9 && (p[2] + 1.0).abs() < 1e-9, "{p:?}");
        let dpu = sphere_dp_du(0.25, 0.5);
        assert!(dpu[0] > 0.0 && dpu[1].abs() < 1e-9 && dpu[2].abs() < 1e-9, "{dpu:?}");
        let dpv = sphere_dp_dv(0.25, 0.5);
        assert!(dpv[0].abs() < 1e-9 && dpv[1] < 0.0 && dpv[2].abs() < 1e-9, "{dpv:?}");
        // A small step along +u moves the point the derivative promises.
        let stepped = sphere_point(0.2501, 0.5);
        let delta = [stepped[0] - p[0], stepped[1] - p[1], stepped[2] - p[2]];
        let d_len = dpu[0].hypot(dpu[2]);
        let parallel =
            delta[2].mul_add(dpu[2], delta[0] * dpu[0]) / (delta[0].hypot(delta[2]) * d_len);
        assert!((parallel - 1.0).abs() < 1e-3, "dp/du not tangent to +u: {parallel}");
    }
}
