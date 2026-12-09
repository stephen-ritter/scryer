//! Built-in spacecraft models.
//!
//! The wire sends a `modelDictionaryKey` (`""`/`"bskSat"`, `"6USat"`,
//! `"3USat"`) or a `CustomModel.modelPath` naming a primitive. Vizard
//! ships its defaults as Unity prefabs wrapping an AVT-licensed mesh
//! set; scryer cannot redistribute those, so it draws procedural
//! approximations calibrated to Vizard's measured apparent sizes —
//! bskSat spanning 5.9 × 3.1 × 5.1 m, `CubeSat`s near 0.1 × 0.3 m, both
//! drawn at true physical size as opnav images see them.
//!
//! An operator who owns the Vizard assets may drop the original `.obj`
//! files into the `--assets` overlay (stems `bsksat`, `6usat`, ...);
//! the app prefers an overlay mesh over these approximations and never
//! fetches Vizard content itself.

use crate::obj::ObjMesh;
use crate::primitives::{capsule, cuboid, cylinder, sphere};

/// A high tessellation for the primitive spheres, matching Vizard's
/// `HI_DEF_SPHERE` intent if not its exact icosphere.
const HI_DEF_SEGMENTS: u32 = 96;

/// Procedural mesh for a built-in `modelDictionaryKey` (already
/// lower-cased), `None` when the key is unknown. Vizard falls back to
/// the bskSat default for unknown keys; do the same at the call site.
#[must_use]
pub fn builtin(key: &str) -> Option<ObjMesh> {
    match key {
        "" | "bsksat" => Some(bsk_sat()),
        "6usat" | "3usat" => Some(cube_sat()),
        _ => None,
    }
}

/// The primitive named in `CustomModel.modelPath`, sized to Vizard's
/// Unity primitives: a unit cube, unit-diameter sphere, and
/// unit-diameter two-tall cylinder/capsule.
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

/// Vizard's default craft. Its shipped `bskSpacecraft.obj` spans
/// 5.86 × 3.10 × 5.08 m and, measured against Vizard at 200 m, draws
/// at that full size — the prefab's local scale does not shrink it.
///
/// The stand-in reproduces the envelope with a bus and two solar wings;
/// Vizard's real mesh is a hollow truss-and-panel assembly, so its
/// *area* is smaller than a solid box of the same extents while its
/// silhouette extents agree.
#[must_use]
pub fn bsk_sat() -> ObjMesh {
    let mut mesh = cuboid([2.0, 3.1, 5.08]);
    let wing = cuboid([1.93, 0.04, 2.54]);
    mesh.append(&wing, [1.965, 0.0, 0.0]);
    mesh.append(&wing, [-1.965, 0.0, 0.0]);
    mesh
}

/// Vizard's `6USat`/`3USat`: an ICECube-derived chassis whose composed
/// prefabs measure about 0.1 × 0.29 × 0.1 m with body-mounted solar
/// panels proud of each long face.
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

    /// Component-wise compare with the tolerance floats deserve.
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

    #[test]
    fn bsk_sat_fills_the_measured_five_metre_envelope() {
        let mesh = bsk_sat();
        let [x, y, z] = extents(&mesh);
        assert!(close([x, y, z], [5.86, 3.1, 5.08]), "{x} {y} {z}");
        // Bus plus two wings: 3 solids x 24 corners.
        assert_eq!(mesh.vertices.len(), 72);
        assert_eq!(mesh.indices.len(), 108);
    }

    #[test]
    fn cube_sat_is_a_decimetre_class_solid() {
        let mesh = cube_sat();
        let [x, y, z] = extents(&mesh);
        assert!((x - 0.118).abs() < 1e-3 && (z - 0.118).abs() < 1e-3, "{x} {z}");
        assert!((y - 0.29).abs() < 1e-3, "{y}");
    }

    #[test]
    fn primitives_cover_the_wire_vocabulary() {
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
