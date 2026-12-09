//! Scene assembly: the wire's accumulated state becomes a renderable
//! [`Scene`].
//!
//! The GPU objects the scene draws with — one shared unit sphere for
//! every body and a flat albedo per body name — live in [`SceneGpu`]
//! until the asset slice replaces flat colors with decoded textures.

use std::collections::HashMap;

use renderer_vk::{
    uv_sphere, Frame, Mesh, PlanetInstance, Renderer, RendererError, Scene, SceneView, Texture,
};
use scene_assets::Catalog;
use scene_core::bodies::CelestialBodyState;
use scene_core::camera::{CameraConfig, WorldPose};
use scene_core::math::Vec3;
use scene_core::scene::{SceneStore, SceneTick};
use scene_core::sun;
use tracing::{error, warn};

/// Upper bound on requested image dimensions; larger requests are
/// rejected rather than allocated.
const MAX_DIMENSION: u32 = 8192;

/// Longitudes of the shared planet sphere.
const SPHERE_SEGMENTS: u32 = 48;

/// Latitudes of the shared planet sphere.
const SPHERE_RINGS: u32 = 24;

/// The sun lights the scene; it draws as sky, not as a planet.
const fn is_sun(name: &str) -> bool {
    name.eq_ignore_ascii_case("sun")
}

/// A body draws when it is not the sun and has a usable radius.
fn drawable(body: &CelestialBodyState) -> bool {
    !is_sun(&body.name) && body.radius_m > 0.0
}

/// Flat albedo per body until the asset slice brings textures. The
/// values sit near the mean disk colors of NASA's natural-color
/// panoramas so an untextured render still reads as the right planet.
fn flat_albedo(name: &str) -> [u8; 4] {
    match name.to_ascii_lowercase().as_str() {
        "earth" => [64, 120, 190, 255],
        "mars" => [168, 104, 72, 255],
        "moon" => [152, 150, 148, 255],
        "mercury" => [136, 132, 126, 255],
        "venus" => [214, 194, 152, 255],
        "jupiter" => [202, 172, 142, 255],
        "saturn" => [216, 200, 162, 255],
        "uranus" => [164, 212, 222, 255],
        "neptune" => [72, 104, 200, 255],
        "pluto" => [182, 162, 142, 255],
        _ => [136, 136, 136, 255],
    }
}

/// The GPU objects the renderer thread shares across frames.
pub struct SceneGpu {
    sphere: Mesh,
    albedos: HashMap<String, Texture>,
    /// Equirectangular star panorama, when the catalog supplied one.
    panorama: Option<Texture>,
}

impl SceneGpu {
    /// Upload the shared sphere and the catalog's panorama; albedos
    /// upload lazily, once per body.
    ///
    /// # Errors
    ///
    /// [`RendererError`] if the mesh upload fails.
    pub fn new(renderer: &mut Renderer, catalog: &Catalog) -> Result<Self, RendererError> {
        let panorama = catalog
            .panorama()
            .map(|image| {
                renderer.upload_texture(
                    &image.rgba,
                    image.width,
                    image.height,
                    renderer_vk::WrapU::Repeat,
                )
            })
            .transpose()?;
        Ok(Self {
            sphere: renderer.upload_mesh(&uv_sphere(SPHERE_SEGMENTS, SPHERE_RINGS))?,
            albedos: HashMap::new(),
            panorama,
        })
    }

    /// Free every GPU object this cache holds.
    pub fn destroy(self, renderer: &mut Renderer) {
        for (_, texture) in self.albedos {
            renderer.destroy_texture(texture);
        }
        renderer.destroy_mesh(self.sphere);
    }

    /// Make sure `name` has an albedo uploaded: the catalog's texture
    /// when it has one, else a flat disk color. Failures are logged;
    /// the body is simply absent from frames until one succeeds.
    fn ensure_albedo(&mut self, renderer: &mut Renderer, catalog: &Catalog, name: &str) {
        let key = name.to_ascii_lowercase();
        if self.albedos.contains_key(&key) {
            return;
        }
        // A 1x1 flat color is a legitimate albedo: every uv reads the
        // same value, so the catalog entry is only an upgrade.
        let upload = match catalog.texture(&key) {
            Some(image) => renderer.upload_texture(
                &image.rgba,
                image.width,
                image.height,
                renderer_vk::WrapU::Repeat,
            ),
            None => renderer.upload_texture(
                flat_albedo(&key).as_slice(),
                1,
                1,
                renderer_vk::WrapU::Repeat,
            ),
        };
        match upload {
            Ok(texture) => {
                self.albedos.insert(key, texture);
            }
            Err(err) => error!(name, %err, "albedo upload failed; body skipped"),
        }
    }

    /// The uploaded albedo for `name`, if one exists.
    fn albedo(&self, name: &str) -> Option<&Texture> {
        self.albedos.get(&name.to_ascii_lowercase())
    }
}

/// Render one registered camera's view of the stored scene.
///
/// `None` answers an unknown camera, a camera whose parent never
/// appeared in the state, or a render failure; each case is logged.
pub fn render_view(
    renderer: &mut Renderer,
    gpu: &mut SceneGpu,
    catalog: &Catalog,
    store: &SceneStore,
    camera_id: i64,
) -> Option<Frame> {
    let config = store.camera(camera_id)?;
    let (width, height) = checked_dimensions(config.resolution)?;
    let tick = store.tick()?;
    let pose = camera_pose(store, config)?;

    for body in tick.bodies.iter().filter(|body| drawable(body)) {
        gpu.ensure_albedo(renderer, catalog, &body.name);
    }
    let mut planets = Vec::new();
    for body in tick.bodies.iter().filter(|body| drawable(body)) {
        let Some(albedo) = gpu.albedo(&body.name) else {
            continue;
        };
        planets.push(PlanetInstance {
            mesh: &gpu.sphere,
            albedo,
            normal: None,
            c_bn: body.dcm_j2000_to_body,
            r_bn: body.position,
            radius: body.radius_m,
        });
    }

    let sun_dir = sun_direction(store, tick, pose.r_cn);
    let depth_planes = depth_bounds(&pose, &tick.bodies);
    tracing::debug!(
        camera_id,
        bodies = tick.bodies.len(),
        planets = planets.len(),
        r_cn = ?pose.r_cn,
        ?sun_dir,
        ?depth_planes,
        "scene assembled"
    );
    let scene = Scene {
        view: SceneView { pose: &pose, fov_y_rad: config.fov_y_rad, depth_planes },
        sun_dir,
        sky: gpu.panorama.as_ref(),
        planets,
    };
    renderer
        .render_scene(&scene, width, height)
        .map_err(|err| error!(camera_id, %err, "render failed"))
        .ok()
}

/// Place a camera in the inertial frame from its parent's state.
/// Spacecraft carry an MRP, celestial bodies a DCM.
fn camera_pose(store: &SceneStore, config: &CameraConfig) -> Option<WorldPose> {
    if let Some(spacecraft) = store.spacecraft(&config.parent_name) {
        return Some(config.world_pose(&spacecraft.sigma_bn, spacecraft.position));
    }
    store.body(&config.parent_name).map_or_else(
        || {
            warn!(
                camera_id = config.camera_id,
                parent = %config.parent_name,
                "camera parent never seen on the wire"
            );
            None
        },
        |body| Some(config.world_pose_dcm(&body.dcm_j2000_to_body, body.position)),
    )
}

/// Unit inertial direction toward the sun for scene-wide parallel
/// lighting. The wire's sun body wins; otherwise Meeus fixes the sun
/// from the run epoch and sim time.
fn sun_direction(store: &SceneStore, tick: &SceneTick, origin: Vec3) -> Vec3 {
    let center = store
        .body("sun")
        .map(|body| body.position)
        .or_else(|| store.epoch().map(|epoch| sun::position_m(&epoch, tick.sim_time_ns)));
    center.map_or_else(
        || {
            warn!("no sun body on the wire and no run epoch; lighting along +z");
            Vec3::new(0.0, 0.0, 1.0)
        },
        |position| {
            let delta =
                Vec3::new(position.x - origin.x, position.y - origin.y, position.z - origin.z);
            // A camera parked exactly on the sun falls back to the raw
            // position, then to a fixed direction.
            delta.normalized().or_else(|| position.normalized()).unwrap_or(Vec3::new(0.0, 0.0, 1.0))
        },
    )
}

/// Depth planes bracketing every drawable body as seen from `pose`.
///
/// The camera's wire `depth_clip_planes` belong to depth-map mode, and
/// their defaults (0.1, 100) m would clip planetary distances away; the
/// visual pass sizes its frustum from the scene instead.
fn depth_bounds(pose: &WorldPose, bodies: &[CelestialBodyState]) -> (f64, f64) {
    let mut near = f64::INFINITY;
    let mut far: f64 = 0.0;
    for body in bodies.iter().filter(|body| drawable(body)) {
        let delta = Vec3::new(
            body.position.x - pose.r_cn.x,
            body.position.y - pose.r_cn.y,
            body.position.z - pose.r_cn.z,
        );
        let distance = delta.norm();
        near = near.min(distance - body.radius_m);
        far = far.max(distance + body.radius_m);
    }
    if far <= 0.0 {
        // Nothing to frame; only the (depth-free) sky can draw anyway.
        (0.1, 1.0)
    } else {
        // A camera inside a body makes `near` non-positive: clamp it
        // so the projection stays sane.
        (near.max(1e-3), far.mul_add(1.001, 1.0))
    }
}

/// Accept a camera resolution only if both sides fit `(0, MAX_DIMENSION]`.
fn checked_dimensions(resolution: [i64; 2]) -> Option<(u32, u32)> {
    let width = u32::try_from(resolution[0]).ok()?;
    let height = u32::try_from(resolution[1]).ok()?;
    if width > 0 && height > 0 && width <= MAX_DIMENSION && height <= MAX_DIMENSION {
        Some((width, height))
    } else {
        warn!(width, height, "rejecting out-of-range camera resolution");
        None
    }
}

#[cfg(test)]
mod tests {
    use viz_wire::pb;

    use super::*;
    use scene_core::math::mrp_to_dcm;

    fn body_msg(name: &str, x: f64) -> pb::viz_message::CelestialBody {
        pb::viz_message::CelestialBody {
            body_name: name.into(),
            position: vec![x, 0.0, 0.0],
            velocity: vec![0.0; 3],
            rotation: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            ..Default::default()
        }
    }

    fn store_with(bodies: Vec<pb::viz_message::CelestialBody>) -> SceneStore {
        let mut store = SceneStore::new();
        store.apply(&pb::VizMessage {
            current_time: Some(pb::viz_message::TimeStamp {
                frame_number: 1,
                sim_time_elapsed: 0.0,
            }),
            celestial_bodies: bodies,
            ..Default::default()
        });
        store
    }

    #[test]
    fn the_sun_lights_from_its_position_across_the_scene() {
        let store = store_with(vec![body_msg("Sun", -1.0e11), body_msg("Earth", 0.0)]);
        let tick = store.tick().expect("tick stored");
        // Camera at Earth: the sun sits toward -x.
        let dir = sun_direction(&store, tick, Vec3::ZERO);
        assert!((dir.x + 1.0).abs() < 1e-12, "{dir:?}");
    }

    #[test]
    fn without_a_sun_body_the_epoch_fixes_the_direction() {
        let mut store = store_with(vec![body_msg("Earth", 0.0)]);
        store.apply(&pb::VizMessage {
            current_time: Some(pb::viz_message::TimeStamp {
                frame_number: 1,
                sim_time_elapsed: 0.0,
            }),
            epoch: Some(pb::viz_message::EpochDateTime {
                year: 2000,
                month: 3,
                day: 20,
                hours: 7,
                minutes: 0,
                seconds: 0.0,
            }),
            ..Default::default()
        });
        let tick = store.tick().expect("tick stored");
        // 2000 vernal equinox: the sun sits near J2000 +x.
        let dir = sun_direction(&store, tick, Vec3::ZERO);
        assert!(dir.x > 0.9995, "equinox sun: {dir:?}");
    }

    #[test]
    fn depth_planes_bracket_the_nearest_surface_and_far_limb() {
        let pose = WorldPose { c_cn: mrp_to_dcm(&Vec3::ZERO), r_cn: Vec3::ZERO };
        let store = store_with(vec![body_msg("Sun", -1.0e11), body_msg("Earth", 7_000_000.0)]);
        let bodies: Vec<_> = store
            .tick()
            .expect("tick")
            .bodies
            .iter()
            .filter(|body| drawable(body))
            .cloned()
            .collect();
        let (near, far) = depth_bounds(&pose, &bodies);
        // Earth radius from the table, center at 7000 km: the planes
        // bracket 636 km to 13.4 million km, the sun excluded.
        assert!((near - (7_000_000.0 - 6_378_136.6)).abs() < 1.0, "{near}");
        assert!(far > 13.37e6 && far < 13.38e7, "{far}");
    }

    #[test]
    fn an_empty_scene_keeps_a_sane_frustum() {
        let pose = WorldPose { c_cn: mrp_to_dcm(&Vec3::ZERO), r_cn: Vec3::ZERO };
        let (near, far) = depth_bounds(&pose, &[]);
        assert!((near - 0.1).abs() < 1e-12 && (far - 1.0).abs() < 1e-12);
    }

    #[test]
    fn dimensions_outside_the_bounds_are_rejected() {
        assert_eq!(checked_dimensions([640, 480]), Some((640, 480)));
        assert_eq!(checked_dimensions([0, 480]), None);
        assert_eq!(checked_dimensions([8193, 480]), None);
        assert_eq!(checked_dimensions([-1, 480]), None);
    }
}
