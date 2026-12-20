//! The tick-indexed scene store.
//!
//! The store keeps the latest `SIM_UPDATE` instant. State Basilisk sends only in
//! early messages (cameras, epoch, settings) persists for the whole run.

use viz_wire::pb;

use crate::bodies::CelestialBodyState;
use crate::camera::CameraConfig;
use crate::math::{mrp_to_quat, Quat, Vec3};

/// One spacecraft's kinematic at a tick.
#[derive(Clone, Debug, PartialEq)]
pub struct SpacecraftState {
    /// Model tag, as received.
    pub name: String,
    /// Enclosing spacecraft of a subcomponent; `None` for a standalone vehicle.
    pub parent_name: Option<String>,
    /// Body center position in the inertial frame \[m\] (`r_BN_N`).
    pub position: Vec3,
    /// Inertial velocity \[m/s\] (`v_BN_N`).
    pub velocity: Vec3,
    /// Attitude MRP `sigma_BN`, sent in the three-entry `rotation` field.
    pub sigma_bn: Vec3,
    /// Built-in model key (`"bskSat"`, `"6USat"`, ...); empty means the default.
    pub model_key: Option<String>,
    /// Sprite override, if set.
    pub sprite: Option<String>,
    /// Multi-shape primitives drawn with the body; shapes switched off are left out.
    pub shapes: Vec<ShapeState>,
}

/// One `MultiShape`: a primitive in a spacecraft's body frame.
#[derive(Clone, Debug, PartialEq)]
pub struct ShapeState {
    /// `CUBE`, `CYLINDER`, `CAPSULE` or `SPHERE`, as sent; blank means a sphere.
    pub kind: String,
    /// Position in the body frame \[m\].
    pub position: Vec3,
    /// Attitude MRP of the shape in the body frame (`sigma_SB`).
    pub sigma_sb: Vec3,
    /// Per-axis scale of the unit primitive: full extents for a cube or sphere, a
    /// cylinder's diameter and half-height.
    pub dimensions: Vec3,
    /// The positive colour for a value of zero or more, the negative one below.
    pub color: [u8; 4],
}

/// Vizard's default colours for a shape's positive and negative values.
const SHAPE_POSITIVE: [u8; 4] = [0, 255, 0, 255];
const SHAPE_NEGATIVE: [u8; 4] = [255, 0, 0, 255];

impl ShapeState {
    /// Decode a shape; `None` when it is switched off or has no extent.
    #[must_use]
    pub fn from_pb(pb: &pb::viz_message::MultiShape) -> Option<Self> {
        if pb.is_on == -1 {
            return None;
        }
        let dimensions = Vec3::from_slice(&pb.dimensions)
            .filter(|d| d.x > 0.0 || d.y > 0.0 || d.z > 0.0)
            .or_else(|| (pb.radius > 0.0).then(|| Vec3::new(1.0, 1.0, 1.0) * (2.0 * pb.radius)))?;
        let (colors, fallback) = if pb.current_value < 0.0 {
            (&pb.negative_color, SHAPE_NEGATIVE)
        } else {
            (&pb.positive_color, SHAPE_POSITIVE)
        };
        Some(Self {
            kind: if pb.shape.is_empty() { "SPHERE".into() } else { pb.shape.clone() },
            position: Vec3::from_slice(&pb.position).unwrap_or(Vec3::ZERO),
            sigma_sb: Vec3::from_slice(&pb.rotation).unwrap_or(Vec3::ZERO),
            dimensions,
            color: rgba(colors).unwrap_or(fallback),
        })
    }
}

impl SpacecraftState {
    /// Decode a spacecraft message; `None` unless every vector has three components.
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
            shapes: pb.multi_shapes.iter().filter_map(ShapeState::from_pb).collect(),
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
    /// Elapsed sim time at this tick \[ns\].
    pub sim_time_ns: f64,
    /// Message counter.
    pub frame_number: i64,
    /// Celestial bodies, in no guaranteed order.
    pub bodies: Vec<CelestialBodyState>,
    /// Spacecraft in the scene.
    pub spacecraft: Vec<SpacecraftState>,
}

/// A `VizSettingsPb.CustomModel` entry: a model replacing named bodies.
#[derive(Clone, Debug, PartialEq)]
pub struct CustomModelSpec {
    /// `modelPath`: an obj path or a primitive name (`CUBE`, ...).
    pub model_path: String,
    /// `simBodiesToModify`: exact spacecraft names, or `ALL_SPACECRAFT`.
    pub bodies: Vec<String>,
    /// Offset in the spacecraft frame \[m\].
    pub offset: Vec3,
    /// Euler rotation of the model in the spacecraft frame \[deg\].
    pub rotation_deg: Vec3,
    /// Per-axis model scale in the spacecraft frame.
    pub scale: Vec3,
    /// Albedo color (RGBA 0..=255); `None` keeps the default gray.
    pub color: Option<[u8; 4]>,
    /// `customTexturePath`: a texture for the model, overriding its material.
    pub texture_path: Option<String>,
}

impl CustomModelSpec {
    /// Decode one entry; `None` for a blank `modelPath`.
    #[must_use]
    pub fn from_pb(pb: &pb::viz_message::CustomModel) -> Option<Self> {
        if pb.model_path.is_empty() {
            return None;
        }
        let color = rgba(&pb.color);
        Some(Self {
            model_path: pb.model_path.clone(),
            bodies: pb.sim_bodies_to_modify.clone(),
            offset: Vec3::from_slice(&pb.offset).unwrap_or(Vec3::ZERO),
            rotation_deg: Vec3::from_slice(&pb.rotation).unwrap_or(Vec3::ZERO),
            scale: Vec3::from_slice(&pb.scale).unwrap_or(Vec3::new(1.0, 1.0, 1.0)),
            color,
            texture_path: (!pb.custom_texture_path.is_empty())
                .then(|| pb.custom_texture_path.clone()),
        })
    }

    /// Whether this entry applies to `spacecraft_name`.
    #[must_use]
    pub fn applies_to(&self, spacecraft_name: &str) -> bool {
        self.bodies.iter().any(|body| body == "ALL_SPACECRAFT" || body == spacecraft_name)
    }
}

/// An RGB or RGBA colour of 0..=255 entries; `None` with fewer than three.
fn rgba(values: &[i32]) -> Option<[u8; 4]> {
    match *values {
        [r, g, b] => Some([clamp_byte(r), clamp_byte(g), clamp_byte(b), 255]),
        [r, g, b, a, ..] => Some([clamp_byte(r), clamp_byte(g), clamp_byte(b), clamp_byte(a)]),
        _ => None,
    }
}

fn clamp_byte(value: i32) -> u8 {
    u8::try_from(value).unwrap_or(if value < 0 { 0 } else { 255 })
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

impl Epoch {
    /// Decode an epoch message. Basilisk sends it only in a run's first messages.
    #[must_use]
    pub const fn from_pb(epoch: &pb::viz_message::EpochDateTime) -> Self {
        Self {
            year: epoch.year,
            month: epoch.month,
            day: epoch.day,
            hours: epoch.hours,
            minutes: epoch.minutes,
            seconds: epoch.seconds,
        }
    }
}

/// Accumulated scene state across ticks.
#[derive(Clone, Debug, Default)]
pub struct SceneStore {
    latest: Option<SceneTick>,
    cameras: std::collections::BTreeMap<i64, CameraConfig>,
    custom_models: Vec<CustomModelSpec>,
    epoch: Option<Epoch>,
    /// `atmospheresOff` from the first settings block; defaults to drawing atmospheres.
    atmospheres_off: bool,
    settings_seen: bool,
}

impl SceneStore {
    /// A fresh, empty store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Apply one message. Malformed objects are skipped; a missing timestamp reads as zero.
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
            self.epoch = Some(Epoch::from_pb(epoch));
        }
        // The first settings block wins; later ones are ignored.
        if let Some(settings) = &msg.settings {
            if !self.settings_seen {
                self.settings_seen = true;
                // 0 is the default and -1 means on; only 1 turns atmospheres off.
                self.atmospheres_off = settings.atmospheres_off == 1;
            }
            if self.custom_models.is_empty() {
                self.custom_models =
                    settings.custom_models.iter().filter_map(CustomModelSpec::from_pb).collect();
            }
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

    /// Whether celestial bodies wear their atmosphere effect.
    #[must_use]
    pub const fn atmospheres_on(&self) -> bool {
        !self.atmospheres_off
    }

    /// The latest complete tick, if any message has arrived.
    #[must_use]
    pub const fn tick(&self) -> Option<&SceneTick> {
        self.latest.as_ref()
    }

    /// A registered camera by id.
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

    /// The first custom-model entry for this spacecraft, if any.
    #[must_use]
    pub fn model_override(&self, spacecraft_name: &str) -> Option<&CustomModelSpec> {
        self.custom_models.iter().find(|spec| spec.applies_to(spacecraft_name))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape_msg(current_value: f64) -> pb::viz_message::MultiShape {
        pb::viz_message::MultiShape {
            is_on: 1,
            position: vec![1.0, 2.0, 3.0],
            current_value,
            positive_color: vec![10, 20, 30],
            negative_color: vec![40, 50, 60, 70],
            shape: "CUBE".into(),
            dimensions: vec![2.0, 1.0, 0.5],
            rotation: vec![0.0, 0.0, 0.1],
            ..Default::default()
        }
    }

    #[test]
    fn a_shape_takes_its_colour_from_the_sign_of_its_value() {
        let positive = ShapeState::from_pb(&shape_msg(1.0)).expect("a shape");
        assert_eq!(positive.color, [10, 20, 30, 255], "positive: {positive:?}");
        assert_eq!(positive.dimensions, Vec3::new(2.0, 1.0, 0.5));
        assert_eq!(positive.sigma_sb, Vec3::new(0.0, 0.0, 0.1));
        let negative = ShapeState::from_pb(&shape_msg(-1.0)).expect("a shape");
        assert_eq!(negative.color, [40, 50, 60, 70], "negative: {negative:?}");
    }

    #[test]
    fn a_shape_switched_off_or_without_extent_is_left_out() {
        let off = pb::viz_message::MultiShape { is_on: -1, ..shape_msg(1.0) };
        assert_eq!(ShapeState::from_pb(&off), None);
        let empty = pb::viz_message::MultiShape { dimensions: vec![], ..shape_msg(1.0) };
        assert_eq!(ShapeState::from_pb(&empty), None);
    }

    #[test]
    fn a_bare_shape_is_a_green_sphere_sized_by_its_radius() {
        let legacy = pb::viz_message::MultiShape { radius: 0.5, ..Default::default() };
        let shape = ShapeState::from_pb(&legacy).expect("a sphere");
        assert_eq!(shape.kind, "SPHERE");
        assert_eq!(shape.dimensions, Vec3::new(1.0, 1.0, 1.0), "diameter from radius");
        assert_eq!(shape.color, SHAPE_POSITIVE);
    }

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
    // Exact values copied through, not computed.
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
        // Body lookup ignores case; spacecraft names are exact.
        assert!(store.body("earth").is_some());
        assert!(store.spacecraft("sc").is_some());
        assert!(store.spacecraft("SC").is_none());
        // The quaternion and the DCM rotate a vector alike.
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

    fn custom_model_msg(
        path: &str,
        bodies: &[&str],
        color: Vec<i32>,
    ) -> pb::viz_message::CustomModel {
        pb::viz_message::CustomModel {
            model_path: path.into(),
            sim_bodies_to_modify: bodies.iter().map(|b| (*b).to_owned()).collect(),
            color,
            ..Default::default()
        }
    }

    #[test]
    fn atmospheres_off_is_first_message_state_and_only_one_means_off() {
        let settings = |off: i32| pb::VizMessage {
            current_time: Some(time(0.0, 1)),
            settings: Some(pb::viz_message::VizSettingsPb {
                atmospheres_off: off,
                ..Default::default()
            }),
            ..Default::default()
        };
        // No settings, or the field at its default, draws atmospheres.
        assert!(SceneStore::new().atmospheres_on());
        let mut untouched = SceneStore::new();
        untouched.apply(&settings(0));
        assert!(untouched.atmospheres_on(), "0 defers to the default");
        let mut denied = SceneStore::new();
        denied.apply(&settings(-1));
        assert!(denied.atmospheres_on(), "-1 says explicitly not off");

        // 1 turns atmospheres off, and a later tick cannot turn them back on.
        let mut off = SceneStore::new();
        off.apply(&settings(1));
        assert!(!off.atmospheres_on());
        off.apply(&settings(0));
        off.apply(&pb::VizMessage { current_time: Some(time(1.0, 2)), ..Default::default() });
        assert!(!off.atmospheres_on(), "first settings block owns the answer");
    }

    #[test]
    fn custom_models_are_first_message_state_and_resolve_by_spacecraft_name() {
        let mut store = SceneStore::new();
        let first = pb::VizMessage {
            current_time: Some(time(0.0, 1)),
            settings: Some(pb::viz_message::VizSettingsPb {
                custom_models: vec![
                    custom_model_msg("/m/dragon.obj", &["dragon"], vec![10, 20, 30, 200]),
                    custom_model_msg("CUBE", &["ALL_SPACECRAFT"], vec![]),
                ],
                ..Default::default()
            }),
            ..Default::default()
        };
        store.apply(&first);
        let dragon = store.model_override("dragon").expect("model named for dragon");
        assert_eq!(dragon.model_path, "/m/dragon.obj");
        assert_eq!(dragon.color, Some([10, 20, 30, 200]));
        // First entry wins over the ALL_SPACECRAFT catch-all.
        assert_eq!(store.model_override("other").expect("wildcard").model_path, "CUBE");
        // Defaults fill in: unit scale, zero offset.
        assert_eq!(dragon.scale, Vec3::new(1.0, 1.0, 1.0));
        assert_eq!(dragon.offset, Vec3::ZERO);
        assert_eq!(dragon.rotation_deg, Vec3::ZERO);

        // Later settings, or their absence, keep the first list.
        store.apply(&pb::VizMessage {
            current_time: Some(time(1.0, 2)),
            settings: Some(pb::viz_message::VizSettingsPb {
                custom_models: vec![custom_model_msg("SPHERE", &["dragon"], vec![])],
                ..Default::default()
            }),
            ..Default::default()
        });
        store.apply(&pb::VizMessage { current_time: Some(time(2.0, 3)), ..Default::default() });
        assert_eq!(
            store.model_override("dragon").expect("still dragon").model_path,
            "/m/dragon.obj"
        );
    }

    #[test]
    fn a_blank_model_path_declares_nothing() {
        assert!(CustomModelSpec::from_pb(&custom_model_msg("", &["x"], vec![])).is_none());
        // Color values clamp rather than wrap.
        let spec =
            CustomModelSpec::from_pb(&custom_model_msg("CUBE", &["x"], vec![-5, 300, 7, 999]))
                .expect("cube");
        assert_eq!(spec.color, Some([0, 255, 7, 255]));
    }
}
