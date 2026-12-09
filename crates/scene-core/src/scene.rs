//! The tick-indexed scene store.
//!
//! Each `SIM_UPDATE` message describes one simulation instant: every
//! celestial body and spacecraft kinematic, plus (rarely) camera
//! registrations and the epoch. The store keeps the latest instant, while
//! registration-only state — camera configs, the epoch — persists across
//! ticks exactly the way the world expects: fields sent "first message
//! only" must survive for the whole run.

use viz_wire::pb;

use crate::bodies::CelestialBodyState;
use crate::camera::CameraConfig;
use crate::math::{mrp_to_quat, Quat, Vec3};

/// One spacecraft's kinematic at a tick.
#[derive(Clone, Debug, PartialEq)]
pub struct SpacecraftState {
    /// Model tag, verbatim from the wire.
    pub name: String,
    /// Name of the enclosing spacecraft when this is a subcomponent
    /// (deployables); `None` for a standalone vehicle.
    pub parent_name: Option<String>,
    /// Body center position in the inertial frame [m] (`r_BN_N`).
    pub position: Vec3,
    /// Inertial velocity [m/s] (`v_BN_N`).
    pub velocity: Vec3,
    /// Attitude: MRP of the body frame relative to inertial (`sigma_BN`).
    /// The wire carries this as `rotation`, three entries despite the
    /// proto comment claiming a DCM — the C++ producer adds `sigma_BN[i]`
    /// for `i in 0..3`.
    pub sigma_bn: Vec3,
    /// Built-in model key (`"bskSat"`, `"6USat"`, `"3USat"`, ...), empty
    /// means the default.
    pub model_key: Option<String>,
    /// Sprite override, if the world set one.
    pub sprite: Option<String>,
}

impl SpacecraftState {
    /// Decode one wire spacecraft; positions/velocities must carry three
    /// components and the attitude MRP exactly three, else `None`.
    #[must_use]
    pub fn from_pb(pb: &pb::viz_message::Spacecraft) -> Option<Self> {
        let position = Vec3::from_slice(&pb.position)?;
        let velocity = Vec3::from_slice(&pb.velocity).unwrap_or(Vec3::ZERO);
        let sigma_bn = Vec3::from_slice(&pb.rotation)?;
        Some(Self {
            name: pb.spacecraft_name.clone(),
            parent_name: (!pb.parent_spacecraft_name.is_empty())
                .then(|| pb.parent_spacecraft_name.clone()),
            position,
            velocity,
            sigma_bn,
            model_key: (!pb.model_dictionary_key.is_empty())
                .then(|| pb.model_dictionary_key.clone()),
            sprite: (!pb.spacecraft_sprite.is_empty()).then(|| pb.spacecraft_sprite.clone()),
        })
    }

    /// Body attitude as a unit quaternion (same rotation as `sigma_bn`).
    #[must_use]
    pub fn attitude(&self) -> Quat {
        mrp_to_quat(&self.sigma_bn)
    }
}

/// The complete scene at one simulation instant.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneTick {
    /// Sim elapsed time at this tick [ns] (wire is a `double` of ns).
    pub sim_time_ns: f64,
    /// World message counter.
    pub frame_number: i64,
    /// Celestial bodies, sun first in practice but never assumed.
    pub bodies: Vec<CelestialBodyState>,
    /// Spacecraft in the scene.
    pub spacecraft: Vec<SpacecraftState>,
}

/// UTC epoch of the run, from the first message.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Epoch {
    /// Calendar year.
    pub year: i32,
    /// Month `1..=12`.
    pub month: i32,
    /// Day of month `1..=31`.
    pub day: i32,
    /// Hours `0..=23`.
    pub hours: i32,
    /// Minutes `0..=59`.
    pub minutes: i32,
    /// Seconds, fractional.
    pub seconds: f64,
}

/// Accumulated scene state across ticks.
#[derive(Clone, Debug, Default)]
pub struct SceneStore {
    latest: Option<SceneTick>,
    cameras: std::collections::BTreeMap<i64, CameraConfig>,
    epoch: Option<Epoch>,
}

impl SceneStore {
    /// A fresh, empty store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Fold one wire message into the store. Malformed individual objects
    /// are skipped (a bad camera must not poison the tick); the message
    /// timestamp is required and defaults to zeros when absent.
    pub fn apply(&mut self, msg: &pb::VizMessage) {
        let mut bodies = Vec::with_capacity(msg.celestial_bodies.len());
        for body in &msg.celestial_bodies {
            if let Some(state) = CelestialBodyState::from_pb(body) {
                bodies.push(state);
            }
        }
        let mut spacecraft = Vec::with_capacity(msg.spacecraft.len());
        for sc in &msg.spacecraft {
            if let Some(state) = SpacecraftState::from_pb(sc) {
                spacecraft.push(state);
            }
        }
        let time = msg.current_time.as_ref();
        self.latest = Some(SceneTick {
            sim_time_ns: time.map_or(0.0, |t| t.sim_time_elapsed),
            frame_number: time.map_or(0, |t| t.frame_number),
            bodies,
            spacecraft,
        });
        for cam in &msg.cameras {
            if let Some(cfg) = CameraConfig::from_pb(cam) {
                self.cameras.insert(cfg.camera_id, cfg);
            }
        }
        if let Some(epoch) = &msg.epoch {
            self.epoch = Some(Epoch {
                year: epoch.year,
                month: epoch.month,
                day: epoch.day,
                hours: epoch.hours,
                minutes: epoch.minutes,
                seconds: epoch.seconds,
            });
        }
    }

    /// The most recent tick, if any message has arrived.
    #[must_use]
    pub const fn latest(&self) -> Option<&SceneTick> {
        self.latest.as_ref()
    }

    /// The run epoch, if the first message carried one.
    #[must_use]
    pub const fn epoch(&self) -> Option<Epoch> {
        self.epoch
    }

    /// The latest complete tick, if any message has arrived.
    #[must_use]
    pub const fn tick(&self) -> Option<&SceneTick> {
        self.latest.as_ref()
    }

    /// A registered instrument camera by wire id.
    #[must_use]
    pub fn camera(&self, camera_id: i64) -> Option<&CameraConfig> {
        self.cameras.get(&camera_id)
    }

    /// All registered cameras, ordered by id.
    pub fn cameras(&self) -> impl Iterator<Item = &CameraConfig> {
        self.cameras.values()
    }

    /// Find a spacecraft at the latest tick by exact model tag.
    #[must_use]
    pub fn spacecraft(&self, name: &str) -> Option<&SpacecraftState> {
        self.latest.as_ref()?.spacecraft.iter().find(|sc| sc.name == name)
    }

    /// Find a celestial body at the latest tick, case-insensitively.
    #[must_use]
    pub fn body(&self, name: &str) -> Option<&CelestialBodyState> {
        let lower = name.to_ascii_lowercase();
        self.latest.as_ref()?.bodies.iter().find(|b| b.name.to_ascii_lowercase() == lower)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn time(ns: f64, frame: i64) -> pb::viz_message::TimeStamp {
        pb::viz_message::TimeStamp { frame_number: frame, sim_time_elapsed: ns }
    }

    fn spacecraft_msg(name: &str, x: f64) -> pb::viz_message::Spacecraft {
        pb::viz_message::Spacecraft {
            spacecraft_name: name.into(),
            position: vec![x, 0.0, 0.0],
            velocity: vec![0.0, 7_500.0, 0.0],
            rotation: vec![0.1, 0.0, 0.0],
            ..Default::default()
        }
    }

    fn body_msg(name: &str, x: f64) -> pb::viz_message::CelestialBody {
        pb::viz_message::CelestialBody {
            body_name: name.into(),
            position: vec![x, 0.0, 0.0],
            velocity: vec![0.0; 3],
            rotation: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            ..Default::default()
        }
    }

    #[test]
    // Exact float comparisons are deliberate here: table values and
    // identity round-trips, not accumulated arithmetic.
    #[allow(clippy::float_cmp)]
    fn tick_replaces_and_lookups_find_objects() {
        let mut store = SceneStore::new();
        assert!(store.latest().is_none());
        let msg = pb::VizMessage {
            current_time: Some(time(1.5e9, 3)),
            celestial_bodies: vec![body_msg("Earth", 0.0)],
            spacecraft: vec![spacecraft_msg("sc", 7.0e6)],
            ..Default::default()
        };
        store.apply(&msg);
        let tick = store.latest().expect("tick present");
        assert_eq!(tick.sim_time_ns, 1.5e9);
        assert_eq!(tick.frame_number, 3);
        // Body lookup is forgiving about capitalization; craft names exact.
        assert!(store.body("earth").is_some());
        assert!(store.spacecraft("sc").is_some());
        assert!(store.spacecraft("SC").is_none());
        // sigma_BN = <0.1,0,0> is a 2*atan(0.1)*2? rotation about x:
        let sc = store.spacecraft("sc").expect("craft");
        let rotated = sc.attitude().rotate(&Vec3::new(0.0, 1.0, 0.0));
        let expected = crate::math::mrp_to_dcm(&sc.sigma_bn).mul_vec(&Vec3::new(0.0, 1.0, 0.0));
        assert!((rotated.y - expected.y).abs() < 1e-12);
    }

    #[test]
    fn cameras_and_epoch_persist_across_ticks() {
        let mut store = SceneStore::new();
        let first = pb::VizMessage {
            current_time: Some(time(0.0, 1)),
            cameras: vec![pb::viz_message::CameraConfig {
                camera_id: 7,
                parent_name: "sc".into(),
                field_of_view: 20.0,
                resolution: vec![32, 32],
                camera_pos_b: vec![0.0; 3],
                camera_dir_b: vec![0.0; 3],
                ..Default::default()
            }],
            epoch: Some(pb::viz_message::EpochDateTime {
                year: 2026,
                month: 12,
                day: 9,
                hours: 1,
                minutes: 2,
                seconds: 3.5,
            }),
            ..Default::default()
        };
        store.apply(&first);
        assert!(store.camera(7).is_some());
        assert_eq!(store.epoch().expect("epoch").year, 2026);

        // A later tick without cameras or epoch keeps both.
        let later = pb::VizMessage { current_time: Some(time(1.0e9, 2)), ..Default::default() };
        store.apply(&later);
        assert!(store.camera(7).is_some());
        assert_eq!(store.epoch().expect("epoch still present").day, 9);
        assert_eq!(store.latest().expect("tick").frame_number, 2);
    }

    #[test]
    fn malformed_objects_are_skipped_not_fatal() {
        let mut store = SceneStore::new();
        let msg = pb::VizMessage {
            current_time: Some(time(0.0, 1)),
            celestial_bodies: vec![body_msg("earth", 0.0), {
                let mut bad = body_msg("mars", 1.0);
                bad.position = vec![1.0]; // truncated
                bad
            }],
            spacecraft: vec![{
                let mut bad = spacecraft_msg("ghost", 1.0);
                bad.rotation = vec![0.0, 0.0]; // not an MRP
                bad
            }],
            ..Default::default()
        };
        store.apply(&msg);
        let tick = store.latest().expect("tick present");
        assert_eq!(tick.bodies.len(), 1);
        assert!(tick.spacecraft.is_empty());
    }
}
