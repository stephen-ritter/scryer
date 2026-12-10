//! Built-in spacecraft models.
//!
//! The wire sends a `modelDictionaryKey` (`""`/`"bskSat"`, `"6USat"`,
//! `"3USat"`) or a `CustomModel.modelPath` naming a primitive. Where a key
//! names a model scryer holds no mesh for, it draws a procedural
//! approximation calibrated to what the reference renderer is measured to draw
//! at close range — `bskSat` an array and bus spanning 5.0 × 5.7 m broadside,
//! `CubeSat`s near 0.1 × 0.3 m, both drawn at true physical size as opnav
//! images see them.
//!
//! An operator's own `.obj` files in the `--assets` overlay (stems `bsksat`,
//! `6usat`, ...) take precedence over these approximations.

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
/// named solids: a unit cube, unit-diameter sphere, and unit-diameter
/// two-tall cylinder/capsule.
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

/// Vizard's default craft, shaped by what the reference *draws* rather than by
/// the mesh file it ships — that file is licensed, and is not read here.
///
/// `tests/parity/tools/default_model_probe.sh` flies the built-in model in a
/// known pose at both renderers, and in sweep mode (`SPIN_AXIS=y`) through a
/// full turn. At 17.07 px/m the reference measures 5.0 m across and 5.7 m tall
/// at zero attitude; its vertical span holds there from 300 deg through 90 deg,
/// falls to ~2.5 m from 120 deg to 250 deg, and at two attitudes nothing is lit
/// at all. That is the signature of one big flat array with a normal, lit on
/// one side, carried on a small bus. The stand-in this repo had — a bus with
/// two paper-thin wings, from a transcription of the shipped mesh's extents —
/// reproduced none of it: its span swung from 2.4 m to 5.3 m where the
/// reference held 5.0-5.7 m, and it never went dark.
///
/// So: an array 5.0 × 5.7 m, broadside to the camera at zero attitude and thin
/// along that axis, carried on a bus of the measured ~2.6 × 2.4 m
/// cross-section. The reference's mesh is a lattice — its largest lit region
/// fills 37 % of its own bounding box — which is why the probe grades spans per
/// attitude and reports area rather than gating it.
#[must_use]
pub fn bsk_sat() -> ObjMesh {
    let mut mesh = cuboid([2.6, 2.4, 3.1]);
    mesh.append(&cuboid([5.0, 5.7, 0.06]), [0.0, 0.0, -0.9]);
    mesh
}

/// Vizard's `6USat`/`3USat`: an ICECube-derived chassis measuring about
/// 0.1 × 0.29 × 0.1 m with body-mounted solar panels proud of each long
/// face.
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

    /// The shape the reference is measured to draw, not the shape of the mesh
    /// file it ships: see `tests/parity/tools/default_model_probe.sh` in sweep
    /// mode, whose frames the reference fills 5.0 m across and 5.7 m tall at
    /// zero attitude (85 x 98 px at 17.07 px/m) and whose lit band through the
    /// turn is one big flat array's. An earlier version of this test pinned a
    /// transcription of the shipped obj's extents (5.86 x 3.10 x 5.08) which no
    /// camera ever checked, and which the reference contradicts.
    #[test]
    fn bsk_sat_spans_the_measured_array_face() {
        let mesh = bsk_sat();
        let [x, y, z] = extents(&mesh);
        assert!(close([x, y, z], [5.0, 5.7, 3.1]), "{x} {y} {z}");
        // Bus plus array: 2 solids x 24 corners.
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
