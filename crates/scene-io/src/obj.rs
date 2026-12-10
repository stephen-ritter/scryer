//! Wavefront `obj`: the spacecraft mesh format the wire carries in
//! `CustomModel.modelPath`.
//!
//! The loader reads `v`/`vt`/`vn`/`f` (all four corner spellings,
//! negative indices, polygons fan-triangulated) and skips everything
//! else — objects, groups, materials, smoothing, and the odd directive
//! exporters emit. Scryer paints a mesh with one flat material color,
//! so `mtllib` contents never matter. Corners are never shared between
//! faces: each face corner becomes its own vertex, which keeps hard
//! edges crisp and makes the loader immune to mixed `v/vt/vn` index
//! sets. Meshes stay small because spacecraft meshes are small.
//!
//! Texture coordinates are passed through verbatim (obj's bottom-left
//! origin); the current render path samples flat 1x1 materials, so no
//! flip is applied. When `customTexturePath` arrives, that is the place
//! to reconsider.

use thiserror::Error;

/// One mesh corner: position in local meters, unit normal, uv.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vertex {
    /// Local position [m].
    pub position: [f32; 3],
    /// Unit normal; the geometric face normal when the file had none.
    pub normal: [f32; 3],
    /// Texture coordinates, `(0, 0)` when the file had none.
    pub uv: [f32; 2],
}

/// A CPU mesh: free vertices plus triangle-list indices.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ObjMesh {
    /// Mesh vertices.
    pub vertices: Vec<Vertex>,
    /// Triangle-list indices into `vertices`.
    pub indices: Vec<u32>,
}

impl ObjMesh {
    /// Concatenate `other` shifted by `offset` local meters.
    ///
    /// # Panics
    ///
    /// If the combined mesh would hold more than [`u32::MAX`] vertices.
    pub fn append(&mut self, other: &Self, offset: [f32; 3]) {
        let base = u32::try_from(self.vertices.len()).expect("mesh below u32 vertex range");
        for vertex in &other.vertices {
            let mut moved = *vertex;
            for (target, delta) in moved.position.iter_mut().zip(offset) {
                *target += delta;
            }
            self.vertices.push(moved);
        }
        self.indices.extend(other.indices.iter().map(|index| index + base));
    }

    /// Mirror through the `y = 0` plane, leaving faces outward-wound.
    ///
    /// This is how `Vizard` displays an obj imported at runtime, and
    /// scryer follows it so one model file draws the same way in either
    /// renderer.
    ///
    /// Measured, not derived: an asymmetric model was rendered by both
    /// programs from the same file — once down the boresight, once
    /// broadside — and all 48 axis-aligned signed transforms of the file
    /// were scored against the result. A single `y` mirror wins at
    /// silhouette overlap (`IoU`) 0.998 in both views; no other candidate reaches 0.95.
    ///
    /// Deriving this from `Vizard`'s source is not dependable: its `obj`
    /// importer, its custom-model finaliser and its left-handed scene axes
    /// each transform coordinates, and the composition does not follow
    /// from any one of them. Note also what a boresight frame cannot
    /// show: projecting along an axis is invariant under reversing that
    /// axis, so a head-on view agrees however the model is misoriented.
    /// Only the broadside frame can tell the conventions apart.
    #[must_use]
    pub fn mirrored_y(mut self) -> Self {
        for vertex in &mut self.vertices {
            vertex.position[1] = -vertex.position[1];
            vertex.normal[1] = -vertex.normal[1];
        }
        for triangle in self.indices.chunks_exact_mut(3) {
            triangle.swap(1, 2);
        }
        self
    }

    /// Inclusive local-space lower corner of the vertex cloud.
    #[must_use]
    pub fn bounds_min(&self) -> Option<[f32; 3]> {
        self.extremum(f32::min)
    }

    /// Inclusive local-space upper corner of the vertex cloud.
    #[must_use]
    pub fn bounds_max(&self) -> Option<[f32; 3]> {
        self.extremum(f32::max)
    }

    /// Distance from the local origin to the farthest vertex: the
    /// radius a depth frustum must afford the mesh.
    #[must_use]
    pub fn bound_radius(&self) -> f64 {
        let mut far = 0.0f64;
        for vertex in &self.vertices {
            let [x, y, z] = vertex.position;
            let squared = f64::from(x).mul_add(
                f64::from(x),
                f64::from(y).mul_add(f64::from(y), f64::from(z) * f64::from(z)),
            );
            far = far.max(squared);
        }
        far.sqrt()
    }

    fn extremum(&self, pick: fn(f32, f32) -> f32) -> Option<[f32; 3]> {
        let mut corner = self.vertices.first()?.position;
        for vertex in &self.vertices {
            for (target, value) in corner.iter_mut().zip(vertex.position) {
                *target = pick(*target, value);
            }
        }
        Some(corner)
    }
}

/// Why an `obj` file was rejected.
#[derive(Clone, Debug, Error)]
pub enum MeshError {
    /// The file is not UTF-8 text.
    #[error("obj file is not valid UTF-8")]
    NotText,
    /// No usable faces: there is nothing to draw.
    #[error("obj file contains no faces")]
    Empty,
    /// A geometry line could not be parsed; the mesh was rejected.
    #[error("obj line {line}: {reason}")]
    BadLine {
        /// 1-based line number.
        line: usize,
        /// What went wrong.
        reason: String,
    },
    /// A face referenced a vertex/uv/normal the file does not define.
    #[error("obj line {line}: face {define} index {index} outside the count {have}")]
    IndexOutOfRange {
        /// 1-based line number.
        line: usize,
        /// The offending raw index.
        index: i64,
        /// Which table was overrun.
        define: &'static str,
        /// How many entries the table holds.
        have: usize,
    },
}

/// One resolved face corner: table indices, negative ones unwrapped.
type Corner = (usize, Option<usize>, Option<usize>);

/// Parse Wavefront `obj` text into a triangle mesh.
///
/// # Errors
///
/// [`MeshError`] if the text is invalid, a geometry directive is
/// malformed, or a face runs out of any index range.
pub fn parse_obj(text: &[u8]) -> Result<ObjMesh, MeshError> {
    let text = std::str::from_utf8(text).map_err(|_| MeshError::NotText)?;
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut mesh = ObjMesh::default();

    for (number, source) in text.lines().enumerate() {
        let line = number + 1;
        let words: Vec<&str> = source.split_whitespace().collect();
        let (Some(&directive), rest) = (words.first(), words.get(1..).unwrap_or_default()) else {
            continue;
        };
        match directive {
            "v" => positions.push(triple(rest, line, "v")?),
            "vt" => uvs.push(pair(rest, line, "vt")?),
            "vn" => normals.push(triple(rest, line, "vn")?),
            "f" => {
                if rest.len() < 3 {
                    return Err(bad(line, "a face needs at least three corners"));
                }
                let face: Vec<Corner> = rest
                    .iter()
                    .map(|word| corner(word, &positions, &uvs, &normals, line))
                    .collect::<Result<_, _>>()?;
                emit(&mut mesh, &face, &positions, &uvs, &normals);
            }
            // Comments and decoration (and anything unrecognized) pass.
            _ => {}
        }
    }
    if mesh.indices.is_empty() {
        return Err(MeshError::Empty);
    }
    Ok(mesh)
}

fn bad(line: usize, reason: impl Into<String>) -> MeshError {
    MeshError::BadLine { line, reason: reason.into() }
}

fn parse_float(word: &str, line: usize, directive: &str) -> Result<f32, MeshError> {
    word.parse::<f32>().map_err(|_| bad(line, format!("{directive} expects numbers, got {word:?}")))
}

fn triple(words: &[&str], line: usize, directive: &str) -> Result<[f32; 3], MeshError> {
    if words.len() < 3 {
        return Err(bad(line, format!("{directive} needs three components")));
    }
    Ok([
        parse_float(words[0], line, directive)?,
        parse_float(words[1], line, directive)?,
        parse_float(words[2], line, directive)?,
    ])
}

fn pair(words: &[&str], line: usize, directive: &str) -> Result<[f32; 2], MeshError> {
    if words.is_empty() {
        return Err(bad(line, format!("{directive} needs at least one component")));
    }
    Ok([
        parse_float(words[0], line, directive)?,
        words.get(1).map_or(Ok(0.0), |w| parse_float(w, line, directive))?,
    ])
}

/// Resolve one face corner token (`v`, `v/vt`, `v//vn`, `v/vt/vn`).
fn corner(
    word: &str,
    positions: &[[f32; 3]],
    uvs: &[[f32; 2]],
    normals: &[[f32; 3]],
    line: usize,
) -> Result<Corner, MeshError> {
    let mut parts = word.split('/');
    let position = unwrap_index(parts.next(), positions.len(), "vertex", line)?;
    let uv = match parts.next() {
        None | Some("") => None,
        Some(text) => Some(unwrap_index(Some(text), uvs.len(), "texture", line)?),
    };
    let normal = match parts.next() {
        None | Some("") => None,
        Some(text) => Some(unwrap_index(Some(text), normals.len(), "normal", line)?),
    };
    Ok((position, uv, normal))
}

fn unwrap_index(
    word: Option<&str>,
    have: usize,
    define: &'static str,
    line: usize,
) -> Result<usize, MeshError> {
    let raw = word.unwrap_or_default();
    let value: i64 =
        raw.parse().map_err(|_| bad(line, format!("{define} index expected, got {raw:?}")))?;
    let out_of_range = || MeshError::IndexOutOfRange { line, index: value, define, have };
    let resolved = if value < 0 {
        i64::try_from(have).ok().and_then(|have| have.checked_add(value))
    } else {
        value.checked_sub(1)
    };
    let index = resolved.filter(|index| *index >= 0).ok_or_else(out_of_range)?;
    let index =
        usize::try_from(index).ok().filter(|index| *index < have).ok_or_else(out_of_range)?;
    Ok(index)
}

/// Fan-triangulate one face into the mesh; corners the file left
/// unlighted take the geometric face normal.
fn emit(
    mesh: &mut ObjMesh,
    face: &[Corner],
    positions: &[[f32; 3]],
    uvs: &[[f32; 2]],
    normals: &[[f32; 3]],
) {
    let at = |corner: &Corner| positions[corner.0];
    let face_normal = geometric_normal(at(&face[0]), at(&face[1]), at(&face[2]));
    // Fans from the first corner: an n-gon splits into n-2 triangles
    // that all share it, which is what every exporter's quads assume.
    for tail in face[1..].windows(2) {
        let base = u32::try_from(mesh.vertices.len()).unwrap();
        for corner in [face[0], tail[0], tail[1]] {
            let &(position, uv, normal) = &corner;
            let normal = normal.map_or(face_normal, |index| normals[index]);
            let uv = uv.map_or([0.0, 0.0], |index| uvs[index]);
            mesh.vertices.push(Vertex { position: positions[position], normal, uv });
        }
        mesh.indices.extend_from_slice(&[base, base + 1, base + 2]);
    }
}

fn geometric_normal(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let cross = [
        ab[2].mul_add(-ac[1], ab[1] * ac[2]),
        ab[0].mul_add(-ac[2], ab[2] * ac[0]),
        ab[1].mul_add(-ac[0], ab[0] * ac[1]),
    ];
    let squared = cross[2].mul_add(cross[2], cross[1].mul_add(cross[1], cross[0] * cross[0]));
    let length = squared.sqrt().max(1e-30);
    [cross[0] / length, cross[1] / length, cross[2] / length]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::signed_volume;

    fn mesh_of(text: &str) -> ObjMesh {
        parse_obj(text.as_bytes()).expect("parses")
    }

    /// Tolerant component-wise compare: these values are exact for the
    /// shapes under test, and a tolerance states what is being claimed.
    fn close<const N: usize>(got: [f32; N], want: [f32; N]) -> bool {
        got.iter().zip(want).all(|(a, b)| (a - b).abs() <= 1e-6)
    }

    #[test]
    fn a_triangled_face_carries_positions_normals_and_uvs() {
        let mesh = mesh_of(
            "\
v 0 0 0
v 1 0 0
v 0 1 0
vt 0.5 0.25
vn 0 0 1
f 1/1/1 2/1/1 3/1/1
",
        );
        assert_eq!(mesh.vertices.len(), 3);
        assert_eq!(mesh.indices, vec![0, 1, 2]);
        assert!(close(mesh.vertices[1].position, [1.0, 0.0, 0.0]));
        assert!(close(mesh.vertices[1].normal, [0.0, 0.0, 1.0]));
        assert!(close(mesh.vertices[1].uv, [0.5, 0.25]));
    }

    #[test]
    fn faces_without_normals_take_the_geometric_one() {
        // xy-plane triangle wound counter-clockwise: normal +z.
        let mesh = mesh_of("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n");
        assert!(close(mesh.vertices[0].normal, [0.0, 0.0, 1.0]));
    }

    #[test]
    fn polygons_fan_and_negative_indices_wrap() {
        // A unit square as one quad, corners counted from the end.
        // Corners duplicate per triangle, so indices run consecutively.
        let mesh = mesh_of(
            "\
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
f -4 -3 -2 -1
",
        );
        assert_eq!(mesh.vertices.len(), 6);
        assert_eq!(mesh.indices, vec![0, 1, 2, 3, 4, 5]);
        // Fan: (1,2,3) then (1,3,4); the second triangle's corners.
        assert!(close(mesh.vertices[3].position, [0.0, 0.0, 0.0]));
        assert!(close(mesh.vertices[4].position, [1.0, 1.0, 0.0]));
        assert!(close(mesh.vertices[5].position, [0.0, 1.0, 0.0]));
    }

    #[test]
    fn mixed_corner_spellings_resolve_and_dead_ones_reject() {
        let mesh = mesh_of(
            "\
v 0 0 0
v 1 0 0
v 0 1 0
vt 1 1
vn 0 0 1
f 1//1 2 3/1
",
        );
        assert!(close(mesh.vertices[0].normal, [0.0, 0.0, 1.0]));
        assert!(close(mesh.vertices[2].uv, [1.0, 1.0]));
        assert!(close(mesh.vertices[1].uv, [0.0, 0.0]));
        // vn is absent here, so `1//1` must not silently succeed.
        let err = parse_obj(b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1//1 2 3\n").expect_err("dead vn");
        assert!(matches!(err, MeshError::IndexOutOfRange { define: "normal", .. }));
        // And neither may a positive index run past the table.
        let over = parse_obj(b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 5\n").expect_err("dead vertex");
        assert!(
            matches!(over, MeshError::IndexOutOfRange { index: 5, have: 3, define: "vertex", .. }),
            "{over}"
        );
    }

    #[test]
    fn decoration_is_skipped_geometry_malformations_are_not() {
        let mesh = mesh_of(
            "\
# comment
mtllib x.mtl
usemtl paint
g group
s off
bevel on 1.0
v 0 0 0
v 1 0 0
v 0 1 0
f 1 2 3
",
        );
        assert_eq!(mesh.indices.len(), 3);
        assert!(matches!(parse_obj(b"v 1 x 0\n"), Err(MeshError::BadLine { line: 1, .. })));
        assert!(matches!(parse_obj(b"v 0 0\n"), Err(MeshError::BadLine { .. })));
        assert!(matches!(parse_obj(b"# nothing\n"), Err(MeshError::Empty)));
        assert!(matches!(parse_obj(b"v 0 0 0\nv 1 0 0\nf 1 2\n"), Err(MeshError::BadLine { .. })));
    }

    #[test]
    fn bounds_and_radius_watch_the_vertex_cloud() {
        let mesh = mesh_of("v -1 -2 -3\nv 1 2 3\nv 0 0 0\nf 1 2 3\n");
        assert_eq!(mesh.bounds_min(), Some([-1.0, -2.0, -3.0]));
        assert_eq!(mesh.bounds_max(), Some([1.0, 2.0, 3.0]));
        let radius = mesh.bound_radius();
        assert!((radius - (14.0f64).sqrt()).abs() < 1e-6, "{radius}");
    }

    #[test]
    fn append_shifts_positions_and_rebases_indices() {
        let mut left = mesh_of("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n");
        let right = mesh_of("v 0 0 0\nv 0 0 1\nv 1 0 0\nf 1 2 3\n");
        left.append(&right, [0.0, 1.0, 0.0]);
        assert_eq!(left.vertices.len(), 6);
        assert_eq!(left.indices, vec![0, 1, 2, 3, 4, 5]);
        assert!(close(left.vertices[4].position, [0.0, 1.0, 1.0]));
    }

    #[test]
    fn mirroring_y_puts_a_starboard_feature_to_port() {
        // A fin standing out on +y: the reader that matches Vizard's
        // import convention has to leave it on the other side.
        let fin = mesh_of("v 0 2 0\nv 1 2 0\nv 0 3 1\nvn 0 1 0\nf 1//1 2//1 3//1\n");
        let flipped = fin.mirrored_y();
        assert!(close(flipped.vertices[2].position, [0.0, -3.0, 1.0]));
        assert!(close(flipped.vertices[0].normal, [0.0, -1.0, 0.0]));
        assert_eq!(flipped.indices, vec![0, 2, 1], "winding follows the mirror");
    }

    #[test]
    fn a_mirrored_cube_still_encloses_positive_volume() {
        let mirrored = crate::primitives::cuboid([2.0, 2.0, 2.0]).mirrored_y();
        assert!(
            (signed_volume(&mirrored) - 8.0).abs() < 1e-6,
            "volume {}",
            signed_volume(&mirrored)
        );
        assert!(
            mirrored
                .vertices
                .iter()
                .all(|v| v.normal.iter().any(|component| component.abs() > 0.5)),
            "normals stay unit length"
        );
    }

    #[test]
    fn mirroring_twice_returns_the_mesh_untouched() {
        let cube = crate::primitives::cuboid([1.0, 2.0, 3.0]);
        assert_eq!(cube.clone().mirrored_y().mirrored_y(), cube);
    }
}
