//! The celestial body dictionary: physical defaults every known body carries,
//! plus the per-tick kinematic state decoded from the wire.
//!
//! The dictionary mirrors Vizard's `celestialBodyDictionary`
//! (`CelestialBodyStateUtilities.cs`), which itself quotes `astroConstants.h`
//! from Basilisk — so scryer and Vizard agree on planet sizes by construction.
//! ISC-derived values: the notice is `LICENSES/DERIVATIONS.md`. Equatorial
//! radii are stored in meters (SI, like every length in this crate); the wire
//! carries kilometers.

use viz_wire::pb;

use crate::math::{Mat3, Vec3};

/// Atmosphere shell parameters for a body that has one.
///
/// Values mirror Vizard's `BodySpecificAtmosphereSettings` (base color
/// normalized to 0..1, strength and scale as shader-relative numbers, cloud
/// speed in km/h).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AtmosphereSpec {
    /// Shell base color `(r, g, b, a)`, each in `0..=1`.
    pub base_color: [f32; 4],
    /// Relative glow strength.
    pub strength: f32,
    /// Shell radius as a multiple of the body radius.
    pub scale_ratio: f32,
    /// Mean cloud drift speed [km/h], driving animation rate.
    pub cloud_speed_kmh: f32,
}

/// Static physical description of a known celestial body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodySpec {
    /// Lowercase canonical name, as it appears on the wire.
    pub name: &'static str,
    /// Equatorial radius [m].
    pub radius_m: f64,
    /// Polar-to-equatorial radius ratio (1 minus flattening).
    pub polar_ratio: f64,
    /// Atmosphere shell, if this body renders one.
    pub atmosphere: Option<AtmosphereSpec>,
    /// Body-specific mesh key (Phobos and Deimos render irregular meshes
    /// instead of spheres).
    pub mesh_key: Option<&'static str>,
}

/// The dictionary. Radii [km], flattening and mesh keys transcribed from
/// Vizard's table on 2026-12-09; Phobos/Deimos radii are the scaled mesh
/// x-extents Vizard uses, not true figure values.
const DICT: &[BodySpec] = &[
    BodySpec {
        name: "sun",
        radius_m: 695_000_000.0,
        polar_ratio: 1.0 - 0.00005,
        atmosphere: None,
        mesh_key: None,
    },
    BodySpec {
        name: "mercury",
        radius_m: 2_439_700.0,
        polar_ratio: 1.0,
        atmosphere: None,
        mesh_key: None,
    },
    BodySpec {
        name: "venus",
        radius_m: 6_051_800.0,
        polar_ratio: 1.0,
        atmosphere: Some(AtmosphereSpec {
            base_color: [189.0 / 255.0, 176.0 / 255.0, 152.0 / 255.0, 1.0],
            strength: 15.0,
            scale_ratio: 1.015,
            cloud_speed_kmh: 240.0,
        }),
        mesh_key: None,
    },
    BodySpec {
        name: "earth",
        radius_m: 6_378_136.6,
        polar_ratio: 1.0 - 0.003_352_8,
        atmosphere: Some(AtmosphereSpec {
            base_color: [77.0 / 255.0, 153.0 / 255.0, 184.0 / 255.0, 1.0],
            strength: 15.0,
            scale_ratio: 1.015,
            cloud_speed_kmh: 120.0,
        }),
        mesh_key: None,
    },
    BodySpec {
        name: "moon",
        radius_m: 1_737_400.0,
        polar_ratio: 1.0 - 0.0012,
        atmosphere: None,
        mesh_key: None,
    },
    BodySpec {
        name: "mars",
        radius_m: 3_396_190.0,
        polar_ratio: 1.0 - 0.005_886,
        atmosphere: Some(AtmosphereSpec {
            base_color: [113.0 / 255.0, 94.0 / 255.0, 27.0 / 255.0, 1.0],
            strength: 10.0,
            scale_ratio: 1.015,
            cloud_speed_kmh: 10.0,
        }),
        mesh_key: None,
    },
    BodySpec {
        name: "jupiter",
        radius_m: 71_492_000.0,
        polar_ratio: 1.0 - 0.06487,
        atmosphere: Some(AtmosphereSpec {
            base_color: [189.0 / 255.0, 176.0 / 255.0, 152.0 / 255.0, 1.0],
            strength: 15.0,
            scale_ratio: 1.015,
            cloud_speed_kmh: 240.0,
        }),
        mesh_key: None,
    },
    BodySpec {
        name: "saturn",
        radius_m: 60_268_000.0,
        polar_ratio: 1.0 - 0.09796,
        atmosphere: Some(AtmosphereSpec {
            base_color: [189.0 / 255.0, 176.0 / 255.0, 152.0 / 255.0, 1.0],
            strength: 15.0,
            scale_ratio: 1.015,
            cloud_speed_kmh: 240.0,
        }),
        mesh_key: None,
    },
    BodySpec {
        name: "uranus",
        radius_m: 25_559_000.0,
        polar_ratio: 1.0 - 0.02293,
        atmosphere: Some(AtmosphereSpec {
            base_color: [189.0 / 255.0, 176.0 / 255.0, 152.0 / 255.0, 1.0],
            strength: 15.0,
            scale_ratio: 1.015,
            cloud_speed_kmh: 240.0,
        }),
        mesh_key: None,
    },
    BodySpec {
        name: "neptune",
        radius_m: 24_746_000.0,
        polar_ratio: 1.0 - 0.01708,
        atmosphere: Some(AtmosphereSpec {
            base_color: [189.0 / 255.0, 176.0 / 255.0, 152.0 / 255.0, 1.0],
            strength: 15.0,
            scale_ratio: 1.015,
            cloud_speed_kmh: 240.0,
        }),
        mesh_key: None,
    },
    BodySpec {
        name: "pluto",
        radius_m: 1_137_000.0,
        polar_ratio: 1.0,
        atmosphere: None,
        mesh_key: None,
    },
    BodySpec {
        name: "phobos",
        radius_m: 13_518.76,
        polar_ratio: 1.0,
        atmosphere: None,
        mesh_key: Some("Phobos"),
    },
    BodySpec {
        name: "deimos",
        radius_m: 7_506.228,
        polar_ratio: 1.0,
        atmosphere: None,
        mesh_key: Some("Deimos"),
    },
];

/// Look up a body by wire name (case-insensitive, like Vizard's dictionary).
#[must_use]
pub fn lookup(name: &str) -> Option<&'static BodySpec> {
    let lower = name.to_ascii_lowercase();
    DICT.iter().find(|spec| spec.name == lower.as_str())
}

/// All known bodies, for enumeration (asset preloading, diagnostics).
#[must_use]
pub const fn all() -> &'static [BodySpec] {
    DICT
}

/// Per-tick kinematic state of one celestial body.
#[derive(Clone, Debug, PartialEq)]
pub struct CelestialBodyState {
    /// Wire name, verbatim (capitalization follows the mission scripts).
    pub name: String,
    /// Model dictionary override from the wire, if non-empty.
    pub model_key: Option<String>,
    /// Position of the body center in the inertial frame [m].
    pub position: Vec3,
    /// Velocity in the inertial frame [m/s].
    pub velocity: Vec3,
    /// Rotation from J2000 inertial axes to body-fixed axes (row-major).
    pub dcm_j2000_to_body: Mat3,
    /// Equatorial radius [m]: wire override if present, else the dictionary.
    pub radius_m: f64,
    /// Polar-to-equatorial ratio: wire `radiusRatio` if present, else the
    /// dictionary flattening, else 1.
    pub polar_ratio: f64,
}

impl CelestialBodyState {
    /// Resolve a wire body against the dictionary. Positions must carry
    /// three components and rotations nine; anything else returns `None`
    /// (a malformed body message should be dropped, not guessed at).
    #[must_use]
    pub fn from_pb(pb: &pb::viz_message::CelestialBody) -> Option<Self> {
        let position = Vec3::from_slice(&pb.position)?;
        let velocity = Vec3::from_slice(&pb.velocity).unwrap_or(Vec3::ZERO);
        let dcm_j2000_to_body = Mat3::from_slice(&pb.rotation)?;
        let spec = lookup(&pb.body_name);
        // The wire carries km (radiusEq) and a bare polar/equatorial ratio;
        // both default to the dictionary when absent or zero.
        let radius_m = if pb.radius_eq > 0.0 {
            pb.radius_eq * 1000.0
        } else {
            spec.map_or(0.0, |s| s.radius_m)
        };
        let polar_ratio = if pb.radius_ratio > 0.0 {
            pb.radius_ratio
        } else {
            spec.map_or(1.0, |s| s.polar_ratio)
        };
        Some(Self {
            name: pb.body_name.clone(),
            model_key: (!pb.model_dictionary_key.is_empty())
                .then(|| pb.model_dictionary_key.clone()),
            position,
            velocity,
            dcm_j2000_to_body,
            radius_m,
            polar_ratio,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    // Exact float comparisons are deliberate here: table values and
    // identity round-trips, not accumulated arithmetic.
    #[allow(clippy::float_cmp)]
    fn dictionary_matches_vizard_table() {
        // Spot values straight from CelestialBodyStateUtilities.cs.
        let earth = lookup("Earth").expect("earth present");
        assert_eq!(earth.radius_m, 6_378_136.6);
        assert!((earth.polar_ratio - (1.0 - 0.003_352_8)).abs() < 1e-12);
        let sun = lookup("sun").expect("sun present");
        assert_eq!(sun.radius_m, 695_000_000.0);
        assert!(sun.atmosphere.is_none());
        let phobos = lookup("PHOBOS").expect("lookup is case-insensitive");
        assert_eq!(phobos.mesh_key, Some("Phobos"));
        assert!(lookup("kerbin").is_none());
        assert_eq!(all().len(), 13);
    }

    #[test]
    // Exact float comparisons are deliberate here: table values and
    // identity round-trips, not accumulated arithmetic.
    #[allow(clippy::float_cmp)]
    fn wire_body_resolves_radius_over_dictionary() {
        let pb = viz_wire::pb::viz_message::CelestialBody {
            body_name: "earth".into(),
            position: vec![7_000_000.0, 0.0, 0.0],
            velocity: vec![0.0; 3],
            rotation: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            mu: 0.0,
            radius_eq: 100.0, // a fiction; the wire must win
            radius_ratio: 0.5,
            model_dictionary_key: String::new(),
        };
        let body = CelestialBodyState::from_pb(&pb).expect("valid body");
        assert_eq!(body.radius_m, 100_000.0);
        assert_eq!(body.polar_ratio, 0.5);
        assert_eq!(body.position.x, 7_000_000.0);
    }

    #[test]
    fn malformed_body_is_dropped() {
        let pb = viz_wire::pb::viz_message::CelestialBody {
            body_name: "mars".into(),
            position: vec![1.0, 2.0], // not a Vec3
            velocity: vec![0.0; 3],
            rotation: vec![1.0; 9],
            ..Default::default()
        };
        assert!(CelestialBodyState::from_pb(&pb).is_none());
    }
}
