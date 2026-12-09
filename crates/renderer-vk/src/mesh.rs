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

/// Unit-sphere position for a geographic equirectangular map: longitude
/// `(u - 0.5) * 2pi` east of `+X`, latitude `(0.5 - v) * pi` north of the
/// `X-Y` plane, so the pole the texture puts at `v = 0` lands on `+Z`.
///
/// That is the planet-fixed frame Basilisk and SPICE use, where a body's
/// rotation axis is `+Z` and its prime meridian faces `+X`. Note this is
/// *not* the sky panorama's convention, whose pole is `+Y`: the panorama is
/// sampled by direction in its own fragment shader, so the two do not meet,
/// and the mesh follows the planets. Getting this wrong tips every map a
/// quarter turn and mirrors it - which is precisely what an unrotated
/// `+Y`-pole sphere did here until the parity images said so.
#[must_use]
pub fn sphere_point(u: f64, v: f64) -> [f64; 3] {
    let (lon, lat) = uv_angles(u, v);
    [lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()]
}

/// d(point)/d(u), unnormalized: eastward along the parallel.
#[must_use]
pub fn sphere_dp_du(u: f64, v: f64) -> [f64; 3] {
    let (lon, lat) = uv_angles(u, v);
    let two_pi = std::f64::consts::TAU;
    [two_pi * lat.cos() * -lon.sin(), two_pi * lat.cos() * lon.cos(), 0.0]
}

/// d(point)/d(v), unnormalized: southward, since `v` runs north to south.
#[must_use]
pub fn sphere_dp_dv(u: f64, v: f64) -> [f64; 3] {
    let (lon, lat) = uv_angles(u, v);
    let pi = std::f64::consts::PI;
    [pi * lat.sin() * lon.cos(), pi * lat.sin() * lon.sin(), -pi * lat.cos()]
}

fn uv_angles(u: f64, v: f64) -> (f64, f64) {
    ((u - 0.5) * std::f64::consts::TAU, (0.5 - v) * std::f64::consts::PI)
}

/// A UV sphere: `segments` longitudes by `rings` latitudes, wound outward,
/// textured for the geographic equirect convention above.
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

    fn close(point: [f64; 3], want: [f64; 3]) -> bool {
        point.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-9)
    }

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
        // Poles: the v = 0 row is the texture's north, which has to be the
        // body-frame +Z a planet actually spins about; v = 1 is -Z.
        assert!((mesh.vertices[2] - 1.0).abs() < 1e-6, "north pole off +Z");
        let last_row = mesh.vertices.len() - 4 * FLOATS_PER_VERTEX;
        assert!((mesh.vertices[last_row + 2] + 1.0).abs() < 1e-6, "south pole off -Z");
    }

    #[test]
    fn uv_anchors_land_where_the_geography_says() {
        // The anchors a geographic map is defined by, and the ones that
        // would catch a quarter-turn: lon 0 is +X, lon 90 E is +Y, the
        // north pole is +Z, and the meridian runs east from there.
        let at = |u, v| sphere_point(u, v);
        assert!(close(at(0.5, 0.5), [1.0, 0.0, 0.0]), "lon 0, lat 0");
        assert!(close(at(0.75, 0.5), [0.0, 1.0, 0.0]), "90 E is +Y");
        assert!(close(at(0.25, 0.5), [0.0, -1.0, 0.0]), "90 W is -Y");
        assert!(close(at(0.5, 0.0), [0.0, 0.0, 1.0]), "north pole is +Z");
        assert!(close(at(0.5, 1.0), [0.0, 0.0, -1.0]), "south pole is -Z");
        // 45 N, 45 E: the Caspian side of the map.
        assert!(close(at(0.625, 0.25), [0.5, 0.5, std::f64::consts::FRAC_1_SQRT_2]), "45N 45E");
    }

    #[test]
    fn the_sphere_winds_outward() {
        // Culling is off today, so this is invisible until a mirror or a
        // culling pass makes it fatal: sum the tetrahedra the triangles
        // form with the origin, and a closed outward mesh encloses positive
        // volume, close to the 4/3 pi a unit sphere should.
        let mesh = uv_sphere(48, 24);
        let point = |index: usize| {
            [
                f64::from(mesh.vertices[index * FLOATS_PER_VERTEX]),
                f64::from(mesh.vertices[index * FLOATS_PER_VERTEX + 1]),
                f64::from(mesh.vertices[index * FLOATS_PER_VERTEX + 2]),
            ]
        };
        let volume: f64 = mesh
            .indices
            .chunks_exact(3)
            .map(|t| {
                let (a, b, c) = (
                    point(usize::try_from(t[0]).unwrap()),
                    point(usize::try_from(t[1]).unwrap()),
                    point(usize::try_from(t[2]).unwrap()),
                );
                let cross = [
                    b[1].mul_add(c[2], -b[2] * c[1]),
                    b[2].mul_add(c[0], -b[0] * c[2]),
                    b[0].mul_add(c[1], -b[1] * c[0]),
                ];
                a[0].mul_add(cross[0], a[1].mul_add(cross[1], a[2] * cross[2])) / 6.0
            })
            .sum();
        let want = 4.0 / 3.0 * std::f64::consts::PI;
        assert!((volume - want).abs() / want < 0.02, "wound inward, or worse: {volume}");
    }

    #[test]
    fn sphere_parameterization_agrees_with_its_derivatives() {
        // At (u, v) = (0.25, 0.5): 90 degrees west on the equator, i.e. -Y.
        // Longitude runs east (toward +X here), and v runs south (into the
        // sphere at this point, so -Z).
        let p = sphere_point(0.25, 0.5);
        assert!(close(p, [0.0, -1.0, 0.0]), "{p:?}");
        let dpu = sphere_dp_du(0.25, 0.5);
        assert!(dpu[0] > 0.0 && dpu[1].abs() < 1e-9 && dpu[2].abs() < 1e-9, "{dpu:?}");
        let dpv = sphere_dp_dv(0.25, 0.5);
        assert!(dpv[0].abs() < 1e-9 && dpv[1].abs() < 1e-9 && dpv[2] < 0.0, "{dpv:?}");
        // A small step along +u moves the point the derivative promises.
        let stepped = sphere_point(0.2501, 0.5);
        let delta = [stepped[0] - p[0], stepped[1] - p[1], stepped[2] - p[2]];
        let d_len = dpu[0].mul_add(dpu[0], dpu[1].mul_add(dpu[1], dpu[2] * dpu[2])).sqrt();
        let parallel = delta[0].mul_add(dpu[0], delta[1].mul_add(dpu[1], delta[2] * dpu[2]))
            / (delta[0].hypot(delta[1]).hypot(delta[2]) * d_len);
        assert!((parallel - 1.0).abs() < 1e-3, "dp/du not tangent to +u: {parallel}");
    }
}
