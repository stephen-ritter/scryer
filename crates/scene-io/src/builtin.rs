//! Procedural spacecraft models, at true size, for `modelDictionaryKey` values
//! with no mesh file. An `.obj` in the `--assets` directory takes precedence.

use crate::obj::ObjMesh;
use crate::primitives::{capsule, cuboid, cylinder, sphere};

/// High tessellation for the `HI_DEF_SPHERE` primitive.
const HI_DEF_SEGMENTS: u32 = 96;

/// Procedural mesh for a lower-cased `modelDictionaryKey`, `None` if unknown.
#[must_use]
pub fn builtin(key: &str) -> Option<ObjMesh> {
    match key {
        "" | "bsksat" => Some(bsk_sat()),
        "6usat" | "3usat" => Some(cube_sat()),
        _ => None,
    }
}

/// Unit-sized primitive named by `CustomModel.modelPath`.
#[must_use]
pub fn primitive_model(path: &str) -> Option<ObjMesh> {
    match path.to_ascii_uppercase().as_str() {
        "CUBE" => Some(cuboid([1.0, 1.0, 1.0])),
        "SPHERE" => Some(sphere(0.5, 32, 16)),
        "HI_DEF_SPHERE" => Some(sphere(0.5, HI_DEF_SEGMENTS, HI_DEF_SEGMENTS / 2)),
        "CYLINDER" => Some(cylinder(0.5, 2.0, 32)),
        "CAPSULE" => Some(capsule(0.5, 2.0, 32)),
        _ => None,
    }
}

/// Default spacecraft placeholder: a 5.0 × 5.7 m solar array on a 2.6 × 2.4 m bus.
#[must_use]
pub fn bsk_sat() -> ObjMesh {
    let mut mesh = cuboid([2.6, 2.4, 3.1]);
    mesh.append(&cuboid([5.0, 5.7, 0.06]), [0.0, 0.0, -0.9]);
    mesh
}

/// Vizard's `6USat`/`3USat`: a 0.1 × 0.29 × 0.1 m chassis with body-mounted panels.
#[must_use]
pub fn cube_sat() -> ObjMesh {
    let mut mesh = cuboid([0.1, 0.29, 0.1]);
    let face_panel = cuboid([0.118, 0.26, 0.004]);
    let side_panel = cuboid([0.004, 0.26, 0.118]);
    mesh.append(&face_panel, [0.0, 0.0, 0.053]);
    mesh.append(&face_panel, [0.0, 0.0, -0.053]);
    mesh.append(&side_panel, [0.053, 0.0, 0.0]);
    mesh.append(&side_panel, [-0.053, 0.0, 0.0]);
    mesh
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(got: [f32; 3], want: [f32; 3]) -> bool {
        got.iter().zip(want).all(|(a, b)| (a - b).abs() <= 1e-6)
    }

    fn extents(mesh: &ObjMesh) -> [f32; 3] {
        let (lo, hi) = (mesh.bounds_min().unwrap(), mesh.bounds_max().unwrap());
        [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]]
    }

    #[test]
    fn known_keys_resolve_unknown_ones_do_not() {
        assert!(builtin("").is_some());
        assert!(builtin("bsksat").is_some());
        assert!(builtin("6usat").is_some());
        assert!(builtin("3usat").is_some());
        assert!(builtin("aquarius").is_none());
    }

    /// The placeholder's array face is 5.0 m across and 5.7 m tall.
    #[test]
    fn bsk_sat_spans_a_5_by_5_7_metre_array_face() {
        let mesh = bsk_sat();
        let [x, y, z] = extents(&mesh);
        assert!(close([x, y, z], [5.0, 5.7, 3.1]), "{x} {y} {z}");
        assert_eq!(mesh.vertices.len(), 48);
        assert_eq!(mesh.indices.len(), 72);
    }

    #[test]
    fn cube_sat_is_a_decimetre_class_solid() {
        let mesh = cube_sat();
        let [x, y, z] = extents(&mesh);
        assert!((x - 0.118).abs() < 1e-3 && (z - 0.118).abs() < 1e-3, "{x} {z}");
        assert!((y - 0.29).abs() < 1e-3, "{y}");
    }

    #[test]
    fn primitives_cover_every_vizinterface_primitive_name() {
        for path in ["CUBE", "cylinder", "CAPSULE", "SPHERE", "HI_DEF_SPHERE"] {
            assert!(primitive_model(path).is_some(), "{path}");
        }
        assert!(primitive_model("/path/to/thing.obj").is_none());
        let cube = primitive_model("CUBE").expect("cube");
        assert!(close(extents(&cube), [1.0, 1.0, 1.0]), "{:?}", extents(&cube));
        let ball = primitive_model("SPHERE").expect("sphere");
        let [x, y, z] = extents(&ball);
        for value in [x, y, z] {
            assert!((value - 1.0).abs() < 0.01, "{value}");
        }
        let capsule = primitive_model("CAPSULE").expect("capsule");
        assert!((extents(&capsule)[2] - 2.0).abs() < 0.02);
    }
}
