//! Wavefront `obj`: the spacecraft mesh format the wire carries in
//! `CustomModel.modelPath`.
//!
//! The loader reads `v`/`vt`/`vn`/`f` (all four corner spellings,
//! negative indices, polygons fan-triangulated) and skips everything
//! else — objects, groups, smoothing, and the odd directive exporters
//! emit. Paint is read apart from geometry: [`material_request`] here
//! collects what the file asks for and [`crate::mtl`] reads the file it
//! names. A mesh and its colour are different questions, and the
//! geometry loader has no use for the answer.
//!
//! Corners are never shared between faces: each face corner becomes its
//! own vertex, which keeps hard edges crisp and makes the loader immune
//! to mixed `v/vt/vn` index sets. Meshes stay small because spacecraft
//! meshes are small.
//!
//! Texture coordinates are passed through verbatim, in the format's
//! bottom-left origin, which is how the catalog's equirectangular maps
//! are sampled too: a mesh and a planet read an image the same way up.
//! Nothing measured here depends on it yet: the paint laws in
//! `crates/scryer/tests/frame_laws.rs` use solid-colour images, where a
//! flip or an off-by-one-texel origin has no effect. A texture with
//! something recognisable in it is what would show a mistake there.
//!
//! [`ObjMesh::to_obj`] writes the format back out, which is how scryer's own
//! stand-ins get sent to the reference renderer for comparison: an experiment
//! that changes the mesh and the renderer at once answers neither question, so
//! the same file goes to both.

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
    /// Whether the mesh carries a texture mapping worth painting with.
    ///
    /// A file with no `vt` lines leaves every corner at `(0, 0)`, and the
    /// procedural solids are built the same way: an image drawn on such a mesh
    /// would show exactly one texel across it, so a caller deciding between an
    /// image and a flat colour asks this first. A single non-zero corner is
    /// enough to count as mapped — a real mapping spans the image, and nothing
    /// here can tell a deliberate `(0, 0)` from an absent one.
    #[must_use]
    pub fn has_uvs(&self) -> bool {
        self.vertices.iter().any(|vertex| vertex.uv != [0.0, 0.0])
    }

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
    /// The file-axis convention for obj text: one flip and no permutation, applied
    /// to disk files and catalog assets alike because both are obj text read the
    /// same way. Primitives never reach it.
    ///
    /// How much of a file's orientation this recovers is only partly measurable
    /// from pictures, and the measurement is worth knowing about before this line
    /// is edited. `tests/parity/tools/axis_probe.sh` scores all 48 axis-aligned
    /// signed transforms of a model against two camera views; `marker_probe.sh`
    /// flies a chiral marker - bars of 6, 4 and 3 m and a block in one octant, so
    /// no turn and no mirror map the shape onto itself. A boresight view alone
    /// proves nothing: projecting along an axis is invariant under reversing it.
    /// Two extents of equal length hide a permutation of those two axes, which is
    /// why the marker carries three unequal ones.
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

    /// Wavefront text for this mesh: one `v` and one `vn` per corner, one
    /// `f v//vn` per triangle, corners unshared.
    ///
    /// The point is to hand another renderer the same spacecraft scryer draws —
    /// a comparison that changes the model and the renderer together explains
    /// neither. `same_model_read.py` grades what comes of it, and
    /// `the_writer_hands_the_loader_the_same_triangles` keeps this text and the
    /// loader honest, because a writer that drifts would silently send the
    /// reference a different object.
    #[must_use]
    pub fn to_obj(&self) -> String {
        self.obj_body(None)
    }

    /// The mesh with every face placed in the material group of the axis it
    /// faces, and the `mtl` text those groups name.
    ///
    /// This exists to be *looked at*. A flat grey craft cannot tell a reader
    /// which face a frame shows, and "which face" is the whole question when
    /// two renderers disagree about what a panel's back looks like. Six
    /// distinct colours, one per axis direction, answer it — the array's two
    /// broad faces arrive as red and cyan.
    ///
    /// Returns `(obj text, mtl text)`, the obj naming its material file through
    /// `mtllib`, so the caller writes both side by side. The colours travel as
    /// data: an importer that reads `mtl` paints them with no help from a
    /// shader. `Vizard` does, per `Basilisk`'s own custom-model import; scryer's
    /// loader does not yet, so its own frames of this file stay flat until it
    /// grows that, which is a loader feature and not a test fixture.
    ///
    /// `mtllib` names the material file by itself, not by the stem it was
    /// given: an importer resolves it relative to the `obj`, so a stem carrying
    /// a directory (`target/models/probe`) has to name `probe.mtl`.
    #[must_use]
    pub fn to_obj_faceted(&self, stem: &str) -> (String, String) {
        let name = std::path::Path::new(stem)
            .file_name()
            .map_or_else(|| stem.to_string(), |file| file.to_string_lossy().into_owned());
        (self.obj_body(Some(&name)), material_text(FACE_MATERIALS))
    }

    /// The `obj` body, grouping faces under `mtl_name`'s materials when one is
    /// given.
    fn obj_body(&self, mtl_name: Option<&str>) -> String {
        use std::fmt::Write as _;
        let mut out = String::new();
        let _ = writeln!(
            out,
            "# scryer {}: {} triangles",
            mtl_name.unwrap_or("mesh"),
            self.indices.len() / 3
        );
        if let Some(name) = mtl_name {
            let _ = writeln!(out, "mtllib {name}.mtl");
        }
        for vertex in &self.vertices {
            let [x, y, z] = vertex.position;
            let _ = writeln!(out, "v {x} {y} {z}");
        }
        for vertex in &self.vertices {
            let [x, y, z] = vertex.normal;
            let _ = writeln!(out, "vn {x} {y} {z}");
        }
        let mut group: Option<&str> = None;
        for triangle in self.indices.chunks_exact(3) {
            // Grouping is driven by the face normal, which is constant across
            // a primitive's face because corners are never shared.
            if mtl_name.is_some() {
                let normal = self.vertices[usize::try_from(triangle[0]).unwrap_or(0)].normal;
                let name = FACE_MATERIALS[face_index(normal)].0;
                if group != Some(name) {
                    let _ = writeln!(out, "usemtl {name}");
                    group = Some(name);
                }
            }
            let corners: Vec<String> = triangle
                .iter()
                .map(|index| {
                    let one_based = index + 1;
                    format!("{one_based}//{one_based}")
                })
                .collect();
            let _ = writeln!(out, "f {}", corners.join(" "));
        }
        out
    }
}

/// Six distinct colours, one per axis-facing direction, in [`face_index`]'
/// order: name, then `Kd` as the `mtl` wants it.
///
/// Chosen to stay apart in grey as well as in colour — a silhouette reader sees
/// luminance first — and bright enough that the craft's own shading still shows
/// through them. They leave this crate only as file contents, which is the
/// point: whoever draws the mesh reads the colour out of the model, so the
/// picture does not depend on a switch in one program.
const FACE_MATERIALS: [(&str, [f32; 3]); 6] = [
    ("face_px", [0.20, 0.80, 0.30]),
    ("face_nx", [0.85, 0.25, 0.75]),
    ("face_py", [0.25, 0.45, 0.95]),
    ("face_ny", [0.95, 0.85, 0.20]),
    ("face_pz", [0.90, 0.20, 0.20]),
    ("face_nz", [0.20, 0.85, 0.90]),
];

/// Which of [`FACE_MATERIALS`] a face with this normal belongs to: the dominant
/// axis, signed.
fn face_index(normal: [f32; 3]) -> usize {
    let [x, y, z] = normal;
    let (ax, ay, az) = (x.abs(), y.abs(), z.abs());
    if ax >= ay && ax >= az {
        usize::from(x <= 0.0)
    } else if ay >= ax && ay >= az {
        2 + usize::from(y <= 0.0)
    } else {
        4 + usize::from(z <= 0.0)
    }
}

/// The `mtl` text for a palette: one `newmtl` block per entry, `Kd` its colour.
fn material_text(palette: [(&str, [f32; 3]); 6]) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let _ = writeln!(out, "# scryer face palette: which way a model faces");
    for (name, kd) in palette {
        let _ = writeln!(out, "newmtl {name}\nKd {} {} {}", kd[0], kd[1], kd[2]);
    }
    out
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

/// What a mesh asks to be painted with: the material files it names and the
/// material its faces switch to.
///
/// Split out of [`parse_obj`] because the mesh itself does not carry paint —
/// this is decoration the geometry loader has always skipped, and a caller that
/// wants to honour it needs the file's own words.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MaterialRequest {
    /// Files named by `mtllib`, written exactly as the obj wrote them. Resolve
    /// them against the obj's own directory.
    pub libraries: Vec<String>,
    /// The one material the file used, when every `usemtl` said the same thing.
    /// `None` when the file named none, or named more than one: this renderer
    /// draws a mesh with one material, so a file that switches between several
    /// has no answer here, and `materials` says how many it wanted.
    pub material: Option<String>,
    /// How many distinct materials the file switched between.
    pub materials: usize,
}

/// Read the material decoration out of `obj` text without touching geometry.
///
/// Bytes that are not text ask for nothing. A caller reaching here has normally
/// just parsed the same bytes as a mesh, which would already have refused them.
#[must_use]
pub fn material_request(text: &[u8]) -> MaterialRequest {
    let Ok(text) = std::str::from_utf8(text) else {
        return MaterialRequest::default();
    };
    let mut request = MaterialRequest::default();
    let mut names: Vec<String> = Vec::new();
    for source in text.lines() {
        let words: Vec<&str> = source.split_whitespace().collect();
        let Some(directive) = words.first().copied() else { continue };
        if words.len() < 2 {
            continue;
        }
        match directive {
            "mtllib" => request.libraries.extend(words[1..].iter().map(|name| (*name).to_owned())),
            "usemtl" => {
                let name = words[1].to_owned();
                if !names.contains(&name) {
                    names.push(name);
                }
            }
            _ => {}
        }
    }
    request.materials = names.len();
    if names.len() == 1 {
        request.material = names.pop();
    }
    request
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
        // A fin standing out on +y: whatever convention a loader settles on, the
        // mirror has to leave that fin on the other side, with its normal with it.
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

    /// The writer has to hand the loader back the same triangles. Its text goes
    /// to `Vizard` as a custom model in `same_model_probe.sh`, and a drift here
    /// would send the reference a different spacecraft than scryer draws -
    /// which would quietly void the whole comparison.
    ///
    /// Triangles, not vertices: the loader gives every corner of every triangle
    /// its own vertex, so a mesh built from quads comes back with twice the
    /// corners. The winding is compared with the positions, because a reversed
    /// triangle is the same shape drawn for a renderer that culls back faces to
    /// disappear.
    #[test]
    fn the_writer_hands_the_loader_the_same_triangles() {
        for mesh in [
            crate::primitives::cuboid([2.6, 2.4, 3.1]),
            crate::builtin::bsk_sat(),
            crate::builtin::cube_sat(),
        ] {
            let back = parse_obj(mesh.to_obj().as_bytes()).expect("written text parses");
            assert_eq!(back.indices.len(), mesh.indices.len(), "triangle count");
            let corners: Vec<[f32; 3]> = mesh
                .indices
                .chunks_exact(3)
                .flat_map(|triangle| {
                    triangle.iter().map(|&i| mesh.vertices[usize::try_from(i).unwrap()].position)
                })
                .collect();
            let read_back: Vec<[f32; 3]> = back.vertices.iter().map(|v| v.position).collect();
            assert_eq!(corners, read_back, "corner positions, in order");
            let normals: Vec<[f32; 3]> = mesh
                .indices
                .chunks_exact(3)
                .flat_map(|triangle| {
                    triangle.iter().map(|&i| mesh.vertices[usize::try_from(i).unwrap()].normal)
                })
                .collect();
            let read_normals: Vec<[f32; 3]> = back.vertices.iter().map(|v| v.normal).collect();
            assert_eq!(normals, read_normals, "corner normals, in order");
            // And the solid is still a solid: the file encloses the same
            // volume, which a lost face or a flipped winding would break.
            let volume = |m: &ObjMesh| crate::testing::signed_volume(m);
            assert!(
                (volume(&back) - volume(&mesh)).abs() < 1e-4,
                "volume {} vs {}",
                volume(&back),
                volume(&mesh)
            );
        }
    }

    #[test]
    fn a_faceted_cube_names_the_six_faces_once_each() {
        let (obj, mtl) = crate::primitives::cuboid([1.0, 2.0, 3.0]).to_obj_faceted("probe");
        let groups: Vec<&str> =
            obj.lines().filter_map(|line| line.strip_prefix("usemtl ")).collect();
        let painted: Vec<&str> =
            mtl.lines().filter_map(|line| line.strip_prefix("newmtl ")).collect();
        assert_eq!(obj.lines().next(), Some("# scryer probe: 12 triangles"));
        assert!(obj.contains("mtllib probe.mtl"), "the mtl is named");
        for (name, _) in FACE_MATERIALS {
            assert_eq!(groups.iter().filter(|group| **group == name).count(), 1, "{name}");
            assert!(painted.contains(&name), "{name} absent from the mtl");
        }
        assert_eq!(mtl.lines().filter(|line| line.starts_with("Kd")).count(), 6);
    }

    /// Whether two colours differ by more than a rounding step, which is the
    /// claim under test: an exact compare would pass on colours no reader can
    /// tell apart, and `clippy::float_cmp` rightly refuses one here.
    fn differ(a: &[f32; 3], b: &[f32; 3]) -> bool {
        a.iter().zip(b).any(|(x, y)| (x - y).abs() > 1e-3)
    }

    #[test]
    fn face_index_picks_the_dominant_axis_signed() {
        for (normal, want) in [
            ([1.0, 0.2, 0.0], 0),
            ([-1.0, 0.2, 0.0], 1),
            ([0.0, 1.0, 0.2], 2),
            ([0.0, -1.0, 0.2], 3),
            ([0.2, 0.0, 1.0], 4),
            ([0.0, 0.0, -1.0], 5),
        ] {
            assert_eq!(face_index(normal), want, "{normal:?}");
        }
        // The array's two broad faces must not share a colour: telling them
        // apart is the entire reason the palette exists.
        assert!(
            differ(
                &FACE_MATERIALS[face_index([0.0, 0.0, 1.0])].1,
                &FACE_MATERIALS[face_index([0.0, 0.0, -1.0])].1
            ),
            "a reader cannot tell the two sides of the array apart"
        );
        // And no two entries collide at all, or a reader cannot name what it sees.
        for (a, (_, one)) in FACE_MATERIALS.iter().enumerate() {
            for (b, (_, other)) in FACE_MATERIALS.iter().enumerate() {
                if a != b {
                    assert!(differ(one, other), "entries {a} and {b} share a colour");
                }
            }
        }
    }

    #[test]
    fn a_mesh_naming_one_material_asks_for_that_one() {
        let got = material_request(
            b"mtllib craft.mtl\no bus\nusemtl hull\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
        );
        assert_eq!(got.libraries, vec!["craft.mtl".to_owned()]);
        assert_eq!(got.material.as_deref(), Some("hull"));
        assert_eq!(got.materials, 1);
    }

    #[test]
    fn a_mesh_switching_materials_asks_for_none_and_says_how_many() {
        // One mesh, one material is all this renderer draws, so a file that
        // switches has no answer here — and `materials` says it wanted three.
        let got =
            material_request(b"usemtl hull\nusemtl engine\nusemtl hull\nusemtl array\nv 0 0 0\n");
        assert_eq!(got.material, None);
        assert_eq!(got.materials, 3);
    }

    #[test]
    fn several_libraries_are_kept_in_the_order_the_file_gave_them() {
        let got = material_request(b"mtllib first.mtl second.mtl\nmtllib third.mtl\n");
        assert_eq!(
            got.libraries,
            vec!["first.mtl".to_owned(), "second.mtl".to_owned(), "third.mtl".to_owned()]
        );
    }

    #[test]
    fn a_mesh_that_names_no_paint_asks_for_nothing() {
        let got = material_request(b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n");
        assert!(got.libraries.is_empty());
        assert_eq!(got.material, None);
        assert_eq!(got.materials, 0);
        // A bare `mtllib`/`usemtl` with nothing after it asks for nothing too:
        // decoration with no content is not a request.
        let bare = material_request(b"mtllib\nusemtl\n");
        assert_eq!(bare, MaterialRequest::default());
    }
}
