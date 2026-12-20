//! Pixel checks on rendered frames: size, position, brightness and colour are
//! compared with geometry computed independently here.

use std::path::{Path, PathBuf};
use std::process::Command;

use image::ImageReader;
use renderer_vk::Material;
use scene_core::bodies;
use viz_wire::pb::viz_message::{
    CameraConfig, CelestialBody, CustomModel, MultiShape, Spacecraft, TimeStamp, VizSettingsPb,
};
use viz_wire::pb::VizMessage;
use viz_wire::recording::encode_record;

/// Luma above which a pixel counts as lit.
const SKY_THRESHOLD: f64 = 40.0;

/// Vertical field of view [rad].
const FOV_Y: f64 = 0.5;

/// Square frame size [px].
const SIZE: i64 = 512;

/// A `skybox` selector that draws no background.
const NO_SKY: &str = "black";

/// A vector computed independently of the renderer's math.
type V3 = [f64; 3];

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: V3, b: V3) -> f64 {
    a[0].mul_add(b[0], a[1].mul_add(b[1], a[2] * b[2]))
}

fn unit(a: V3) -> Option<V3> {
    let len = dot(a, a).sqrt();
    (len > 0.0).then(|| [a[0] / len, a[1] / len, a[2] / len])
}

/// Squared distance between two points.
fn distance_sq(dx: f64, dy: f64) -> f64 {
    dx.mul_add(dx, dy * dy)
}

/// Rec. 601 luma, as the image crate's greyscale conversion uses.
const fn luma_weights() -> [f64; 3] {
    [0.299, 0.587, 0.114]
}

/// Rec. 601 luma of an `(r, g, b)` triple in `0..=255`.
fn luma(rgb: [u8; 3]) -> f64 {
    let [r, g, b] = rgb.map(f64::from);
    let [wr, wg, wb] = luma_weights();
    wr.mul_add(r, wg.mul_add(g, wb * b))
}

/// Rec. 601 luma of a `0..=1` triple.
fn luma_of_unit(rgb: [f64; 3]) -> f64 {
    let [wr, wg, wb] = luma_weights();
    wr.mul_add(rgb[0], wg.mul_add(rgb[1], wb * rgb[2]))
}

/// A pixel index as `f64`.
fn axis(index: usize) -> f64 {
    wide(u64::try_from(index).unwrap_or(0))
}

/// Half the frame size [px].
fn center() -> f64 {
    wide(u64::try_from(SIZE).unwrap_or(0)) / 2.0
}

/// A count as `f64`.
fn wide(value: u64) -> f64 {
    f64::from(u32::try_from(value).unwrap_or(u32::MAX))
}

/// Builds one scene message and renders it from a one-record scene file.
#[derive(Debug)]
struct Scene {
    message: VizMessage,
}

impl Default for Scene {
    fn default() -> Self {
        Self {
            message: VizMessage {
                current_time: Some(TimeStamp { frame_number: 1, sim_time_elapsed: 1e9 }),
                ..Default::default()
            },
        }
    }
}

impl Scene {
    /// A celestial body at a position; size and atmosphere come from the body table.
    fn body(mut self, name: &str, position: V3) -> Self {
        self.message.celestial_bodies.push(CelestialBody {
            body_name: name.to_owned(),
            position: position.to_vec(),
            rotation: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            ..Default::default()
        });
        self
    }

    /// A spacecraft at a position with an MRP attitude.
    fn craft(mut self, name: &str, position: V3, sigma_bn: V3) -> Self {
        self.message.spacecraft.push(Spacecraft {
            spacecraft_name: name.to_owned(),
            position: position.to_vec(),
            rotation: sigma_bn.to_vec(),
            ..Default::default()
        });
        self
    }

    /// A part of `parent` at a position with an MRP attitude, sent as its child.
    fn part(mut self, name: &str, parent: &str, position: V3, sigma_bn: V3) -> Self {
        self.message.spacecraft.push(Spacecraft {
            spacecraft_name: name.to_owned(),
            parent_spacecraft_name: parent.to_owned(),
            position: position.to_vec(),
            rotation: sigma_bn.to_vec(),
            ..Default::default()
        });
        self
    }

    /// A camera on a parent, pointed along the parent's `+z`.
    fn camera(mut self, parent: &str, sky: &str) -> Self {
        self.message.cameras.push(CameraConfig {
            camera_id: 1,
            parent_name: parent.to_owned(),
            field_of_view: FOV_Y.to_degrees(),
            resolution: vec![SIZE, SIZE],
            camera_pos_b: vec![0.0, 0.0, 0.0],
            camera_dir_b: vec![1.0 / 3.0, 1.0 / 3.0, -1.0 / 3.0],
            skybox: sky.to_owned(),
            ..Default::default()
        });
        self
    }

    /// A `MultiShape` on the spacecraft entry `on`: a primitive of `dimensions` at a
    /// body-frame position and MRP; `on_off` is the message's `isOn`.
    fn shape(
        mut self,
        on: &str,
        kind: &str,
        dimensions: V3,
        position: V3,
        sigma: V3,
        on_off: i32,
    ) -> Self {
        let craft = self
            .message
            .spacecraft
            .iter_mut()
            .find(|craft| craft.spacecraft_name == on)
            .expect("the shape's spacecraft is in the scene");
        craft.multi_shapes.push(MultiShape {
            is_on: on_off,
            position: position.to_vec(),
            current_value: 1.0,
            max_value: 1.0,
            positive_color: vec![200, 200, 200, 255],
            shape: kind.to_owned(),
            dimensions: dimensions.to_vec(),
            rotation: sigma.to_vec(),
            ..Default::default()
        });
        self
    }

    /// A spacecraft's mesh: a named primitive or obj path, scaled in metres and
    /// offset in the body frame. Sent as a `CustomModel` in the first message.
    fn model(self, path: &str, on: &str, scale: V3, offset: V3) -> Self {
        self.model_with(path, on, scale, offset, None, "")
    }

    /// As [`Self::model`], with `CustomModel.color` and `customTexturePath`.
    /// An empty texture and `None` colour name neither.
    fn model_with(
        mut self,
        path: &str,
        on: &str,
        scale: V3,
        offset: V3,
        color: Option<[u8; 3]>,
        texture: &str,
    ) -> Self {
        let spec = CustomModel {
            model_path: path.to_owned(),
            sim_bodies_to_modify: vec![on.to_owned()],
            scale: scale.to_vec(),
            offset: offset.to_vec(),
            color: color
                .map(|c| c.iter().map(|&byte| i32::from(byte)).collect())
                .unwrap_or_default(),
            custom_texture_path: texture.to_owned(),
            ..Default::default()
        };
        let settings = self.message.settings.get_or_insert_with(VizSettingsPb::default);
        settings.custom_models.push(spec);
        self
    }

    /// Write the scene file and render its instant, passing extra CLI flags.
    fn draw(self, name: &str, extra: &[&str]) -> Frame {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
        if dir.exists() {
            std::fs::remove_dir_all(&dir).expect("the scratch directory is ours to clear");
        }
        let out = dir.join("frames");
        std::fs::create_dir_all(&out).expect("creating the output directory");
        let file = dir.join("scene.bin");
        std::fs::write(&file, encode_record(&self.message)).expect("writing the scene file");

        let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets");
        let mut command = Command::new(env!("CARGO_BIN_EXE_scryer"));
        command.args([
            "--replay",
            &file.to_string_lossy(),
            "--assets",
            &assets.to_string_lossy(),
            "--out-dir",
            &out.to_string_lossy(),
        ]);
        command.args(extra);
        let result = command.output().expect("the renderer was just built");
        assert!(
            result.status.success(),
            "rendering {name} failed: {}",
            String::from_utf8_lossy(&result.stderr)
        );

        let frames: Vec<PathBuf> = std::fs::read_dir(&out)
            .expect("the output directory was created")
            .filter_map(std::result::Result::ok)
            .map(|entry| entry.path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "png"))
            .collect();
        assert_eq!(frames.len(), 1, "one instant, one frame: {frames:?}");
        let image = (|| -> Result<image::DynamicImage, image::ImageError> {
            ImageReader::open(&frames[0])?.decode()
        })()
        .unwrap_or_else(|err| panic!("{} is not readable: {err}", frames[0].display()));
        let rgb = image.to_rgb8();
        Frame {
            width: usize::try_from(rgb.width()).unwrap_or(0),
            height: usize::try_from(rgb.height()).unwrap_or(0),
            pixels: rgb.pixels().map(|p| p.0).collect(),
        }
    }
}

/// One rendered frame.
struct Frame {
    width: usize,
    height: usize,
    pixels: Vec<[u8; 3]>,
}

impl Frame {
    fn at(&self, x: usize, y: usize) -> [u8; 3] {
        self.pixels[y * self.width + x]
    }

    /// A low luma percentile: the background in a scene with one lit object.
    fn sky(&self) -> f64 {
        let mut sorted: Vec<f64> = self.pixels.iter().copied().map(luma).collect();
        sorted.sort_by(f64::total_cmp);
        sorted[sorted.len() / 8]
    }

    /// The brightest channel value in the frame.
    fn peak(&self) -> u8 {
        self.pixels.iter().flat_map(|rgb| rgb.iter().copied()).max().unwrap_or(0)
    }

    /// Every pixel above the lit threshold.
    fn lit(&self) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for y in 0..self.height {
            for x in 0..self.width {
                if luma(self.at(x, y)) > SKY_THRESHOLD {
                    out.push((x, y));
                }
            }
        }
        out
    }

    /// Centroid, half-extents and area of the lit pixels; asserts something is lit.
    fn blob(&self) -> Blob {
        let lit = self.lit();
        assert!(
            !lit.is_empty(),
            "nothing above the sky threshold (peak {}, sky {}): the frame is empty",
            self.peak(),
            self.sky()
        );
        let count = wide(u64::try_from(lit.len()).unwrap_or(0));
        let xs: Vec<f64> = lit.iter().map(|&(x, _)| axis(x)).collect();
        let ys: Vec<f64> = lit.iter().map(|&(_, y)| axis(y)).collect();
        let span = |v: &[f64]| {
            let max = v.iter().copied().fold(f64::MIN, f64::max);
            let min = v.iter().copied().fold(f64::MAX, f64::min);
            // Extents count columns: pixels 10 through 15 are 6 px wide.
            max - min + 1.0
        };
        Blob {
            cx: xs.iter().sum::<f64>() / count,
            cy: ys.iter().sum::<f64>() / count,
            width: span(&xs),
            height: span(&ys),
            area: count,
        }
    }

    /// Mean luma over the pixels selected by `keep`, and their count; asserts the set is non-empty.
    fn mean_luma(&self, keep: impl Fn(usize, usize) -> bool) -> (f64, usize) {
        let mut total = 0.0;
        let mut count = 0usize;
        for y in 0..self.height {
            for x in 0..self.width {
                if keep(x, y) {
                    total += luma(self.at(x, y));
                    count += 1;
                }
            }
        }
        assert!(count > 0, "the measurement selected no pixels");
        (total / wide(u64::try_from(count).unwrap_or(0)), count)
    }
}

/// Shape of the lit region.
struct Blob {
    cx: f64,
    cy: f64,
    width: f64,
    height: f64,
    area: f64,
}

/// A camera at the origin, looking down `+z`, with no sky declared.
fn observer() -> Scene {
    observer_under(NO_SKY)
}

/// The same camera with a given `skybox` selector.
fn observer_under(sky: &str) -> Scene {
    Scene::default().craft("observer", [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]).camera("observer", sky)
}

/// The same camera with the sun directly behind it, so bodies in view are fully lit.
fn observer_and_sun() -> Scene {
    observer().body("sun", [0.0, 0.0, -1.0e11])
}

/// Focal length [px per radian off boresight].
fn focal_px() -> f64 {
    center() / (FOV_Y / 2.0).tan()
}

/// Pixels per metre at a range.
fn pixels_per_metre(range_m: f64) -> f64 {
    focal_px() / range_m
}

/// A sphere's silhouette radius on this camera [px].
fn apparent_radius(radius_m: f64, range_m: f64) -> f64 {
    let sine = radius_m / range_m;
    let tangent = sine / sine.mul_add(-sine, 1.0).sqrt();
    tangent * focal_px()
}

/// A body with an atmosphere shows glow outside its surface.
#[test]
fn the_glow_on_a_body_with_air_matches_the_cpu_model() {
    let earth_at: V3 = [0.0, 0.0, 6.0e7];
    let sun_at: V3 = [0.0, 0.0, -1.0e11];
    let scene = || observer_and_sun().body("earth", earth_at);
    let with = scene().draw("glow-on", &[]);
    let without = scene().draw("glow-off", &["--no-glow"]);

    // Earth's glow strength from the body table the renderer uses.
    let air = bodies::lookup("earth")
        .and_then(|spec| spec.atmosphere)
        .expect("earth has air in the body table");
    let planet = Material::PLANET.with_haze(Some(f64::from(air.strength)));

    // Two bands by `cos_view`: disc centre and limb.
    let (limb_measured, limb_predicted, limb_pixels) =
        band(&with, &without, earth_at, sun_at, 0.10, 0.35, &planet);
    let (middle_measured, middle_predicted, middle_pixels) =
        band(&with, &without, earth_at, sun_at, 0.55, 0.70, &planet);
    eprintln!(
        "near limb: measured {limb_measured:.2} against model {limb_predicted:.2} over \
         {limb_pixels} px; mid disc: measured {middle_measured:.2} against model \
         {middle_predicted:.2} over {middle_pixels} px"
    );

    for (label, measured, predicted, pixels) in [
        ("near limb", limb_measured, limb_predicted, limb_pixels),
        ("mid disc", middle_measured, middle_predicted, middle_pixels),
    ] {
        assert!(
            pixels > 2_000,
            "the {label} band held only {pixels} pixels: the planet is not where the scene says"
        );
        let ratio = measured / predicted;
        assert!(
            (0.7..=1.4).contains(&ratio),
            "the glow reads {measured:.2} of luma {label} where the model predicts {predicted:.2}, a \
             ratio of {ratio:.2}: the shader and its CPU model disagree"
        );
    }
    // A longer sight path scatters more.
    assert!(
        limb_measured > middle_measured * 2.0,
        "the glow does not grow toward the limb ({limb_measured:.2} against \
         {middle_measured:.2}), so what is being added is not a sight-path effect"
    );
}

/// Mean luma difference and the model's prediction over an annulus of a body.
fn band(
    with: &Frame,
    without: &Frame,
    body_at: V3,
    sun_at: V3,
    cos_lo: f64,
    cos_hi: f64,
    planet: &Material,
) -> (f64, f64, usize) {
    let sun_dir = unit(sub(sun_at, body_at)).expect("the sun is not at the body");
    let radius = bodies::lookup("earth").expect("earth is in the body table").radius_m;
    let mut measured = 0.0;
    let mut predicted = 0.0;
    let mut count = 0usize;
    for y in 0..with.height {
        for x in 0..with.width {
            let Some((cos_view, cos_sun)) = surface(x, y, body_at, radius, sun_dir) else {
                continue;
            };
            if cos_view < cos_lo || cos_view > cos_hi {
                continue;
            }
            let on = with.at(x, y);
            let off = without.at(x, y);
            if on.iter().any(|&v| v > 250) || off.iter().any(|&v| v > 250) {
                continue;
            }
            // Planet glow adds in display units: `pixel` with no surface returns the tint alone.
            let tinted = planet.pixel([0.0; 3], 0.0, planet.haze(cos_view, cos_sun));
            measured += luma(on) - luma(off);
            predicted = 255.0f64.mul_add(luma_of_unit(tinted), predicted);
            count += 1;
        }
    }
    let divisor = wide(u64::try_from(count).unwrap_or(0));
    (measured / divisor, predicted / divisor, count)
}

/// Where a pixel's ray meets a sphere, and the shading cosines there.
fn surface(x: usize, y: usize, body_at: V3, radius: f64, sun_dir: V3) -> Option<(f64, f64)> {
    let tangent_x = (axis(x) - center()) / focal_px();
    let tangent_y = (axis(y) - center()) / focal_px();
    let ray = unit([tangent_x, tangent_y, 1.0])?;
    // Nearer root of |t*ray - body| = radius.
    let along = dot(ray, body_at);
    let inside = along.mul_add(along, radius.mul_add(radius, -dot(body_at, body_at)));
    if inside < 0.0 {
        return None;
    }
    let hit = along - inside.sqrt();
    let point = [
        hit.mul_add(ray[0], -body_at[0]),
        hit.mul_add(ray[1], -body_at[1]),
        hit.mul_add(ray[2], -body_at[2]),
    ];
    let normal = unit(point)?;
    let towards_camera = [-ray[0], -ray[1], -ray[2]];
    Some((dot(normal, towards_camera), dot(normal, sun_dir)))
}

/// Mean of `max(0, cos_sun)` over a body's silhouette.
fn mean_illumination(body_at: V3, radius: f64, sun_at: V3) -> f64 {
    let sun_dir = unit(sub(sun_at, body_at)).expect("the sun is not at the body");
    let mut total = 0.0;
    let mut count = 0usize;
    for y in 0..SIZE {
        for x in 0..SIZE {
            let pixel = surface(
                usize::try_from(x).unwrap_or(0),
                usize::try_from(y).unwrap_or(0),
                body_at,
                radius,
                sun_dir,
            );
            if let Some((_, cos_sun)) = pixel {
                total += cos_sun.max(0.0);
                count += 1;
            }
        }
    }
    assert!(count > 1_000, "the body subtends {count} pixels: it is not in view");
    total / wide(u64::try_from(count).unwrap_or(0))
}

/// A body without an atmosphere draws no glow.
#[test]
fn a_world_without_air_draws_no_glow_at_all() {
    let moon_at: V3 = [0.0, 0.0, 2.0e7];
    let scene = || observer_and_sun().body("moon", moon_at);
    let with = scene().draw("airless-on", &[]);
    let without = scene().draw("airless-off", &["--no-glow"]);

    let blob = with.blob();
    let radius =
        apparent_radius(bodies::lookup("moon").expect("moon is in the body table").radius_m, 2.0e7);
    let dx = blob.cx - center();
    let dy = blob.cy - center();
    let measured = blob.width / 2.0;
    eprintln!(
        "moon reads {:.1} x {:.1} px half-extents against {radius:.1} predicted, centroid \
         ({dx:+.1}, {dy:+.1})",
        measured,
        blob.height / 2.0
    );
    let ratio = measured / radius;
    assert!(
        (0.97..=1.03).contains(&ratio),
        "the moon measures {:.1} px across against {radius:.1} predicted, ratio {ratio:.2}",
        blob.width
    );

    let mut lifted = 0usize;
    let mut worst = 0.0f64;
    let mut seen = 0usize;
    let inside = (radius - 2.0) * (radius - 2.0);
    for y in 0..with.height {
        for x in 0..with.width {
            if distance_sq(axis(x) - blob.cx, axis(y) - blob.cy) > inside {
                continue;
            }
            seen += 1;
            let difference = luma(with.at(x, y)) - luma(without.at(x, y));
            if difference.abs() > 0.5 {
                lifted += 1;
                worst = worst.max(difference.abs());
            }
        }
    }
    eprintln!("{lifted} of {seen} pixels inside the limb differ between on and off");
    assert!(seen > 10_000, "only {seen} pixels fell inside the moon's disc");
    assert!(
        lifted == 0,
        "{lifted} pixels of an airless body differ by up to {worst:.1} when the atmosphere is \
         switched, so the glow measured on Earth is not only the atmosphere"
    );
}

/// A planet at a known range shows its expected radius.
#[test]
fn a_planet_at_a_known_range_measures_its_own_radius() {
    for (name, range_m) in [("earth", 6.0e7_f64), ("moon", 2.0e7)] {
        let frame =
            observer_and_sun().body(name, [0.0, 0.0, range_m]).draw(&format!("radius-{name}"), &[]);
        let blob = frame.blob();
        let expected = apparent_radius(
            bodies::lookup(name).unwrap_or_else(|| panic!("{name} is in the body table")).radius_m,
            range_m,
        );
        let ratio = blob.width / (2.0 * expected);
        eprintln!(
            "{name}: {:.1} px radius against {expected:.1} predicted, ratio {ratio:.4}",
            blob.width / 2.0
        );
        assert!(
            (0.97..=1.03).contains(&ratio),
            "{name} reads {:.1} px radius at {range_m:.0} m against {expected:.1} predicted, \
             ratio {ratio:.4}: the body is not drawn at its own size",
            blob.width / 2.0
        );
        assert!(
            (blob.cx - center()).abs() < 3.0 && (blob.cy - center()).abs() < 3.0,
            "{name} is off center by ({:+.1}, {:+.1}) px though the scene puts it on the boresight",
            blob.cx - center(),
            blob.cy - center()
        );
    }
}

/// A mesh at a known range shows its expected size.
#[test]
fn a_mesh_at_a_known_range_measures_its_own_size() {
    let frame = observer_and_sun()
        .craft("target", [0.0, 0.0, 1_000.0], [0.0, 0.0, 0.0])
        .model("CUBE", "target", [30.0, 6.0, 6.0], [0.0, 0.0, 0.0])
        .draw("mesh-size", &[]);

    let blob = frame.blob();
    let ppm = pixels_per_metre(1_000.0);
    eprintln!(
        "measured {:.0} x {:.0} columns against {:.1} x {:.1} px predicted at {:.4} px per metre",
        blob.width,
        blob.height,
        30.0 * ppm,
        6.0 * ppm,
        ppm
    );

    for (label, measured, metres) in [("across", blob.width, 30.0), ("tall", blob.height, 6.0)] {
        let expected = metres * ppm;
        let ratio = measured / expected;
        assert!(
            (0.95..=1.1).contains(&ratio),
            "the craft reads {measured:.0} px {label} against {expected:.1} predicted, ratio \
             {ratio:.2}: the mesh is not drawn at its own size"
        );
    }
}

/// A part is drawn at its own pose with its own model, and not at all without one.
#[test]
fn a_part_draws_at_its_own_pose_and_only_with_a_model() {
    let scene = |modelled: bool| {
        let scene = observer_and_sun()
            .craft("target", [0.0, 0.0, 1_000.0], [0.0, 0.0, 0.0])
            .model("CUBE", "target", [4.0, 4.0, 4.0], [0.0, 0.0, 0.0])
            .part("target_array", "target", [20.0, 0.0, 1_000.0], [0.0, 0.0, 0.0]);
        if modelled {
            scene.model("CUBE", "target_array", [4.0, 4.0, 4.0], [0.0, 0.0, 0.0])
        } else {
            scene
        }
    };
    let bare = scene(false).draw("part-bare", &[]).blob();
    let drawn = scene(true).draw("part-drawn", &[]).blob();
    let ppm = pixels_per_metre(1_000.0);
    let alone = 4.0 * ppm;
    eprintln!(
        "bare: {:.0} px wide at dx {:+.1}; with the part: {:.0} px wide at dx {:+.1}; \
         {ppm:.4} px per metre",
        bare.width,
        bare.cx - center(),
        drawn.width,
        drawn.cx - center(),
    );
    assert!(
        (bare.width - alone).abs() < 0.2 * alone,
        "with no model the part drew anyway: the frame is {:.0} px wide, not the {:.1} px \
         of the vehicle alone",
        bare.width,
        alone
    );
    let spread = 24.0 * ppm;
    assert!(
        (drawn.width - spread).abs() < 0.2 * spread,
        "the vehicle and its part 20 m away span {:.0} px, not the {spread:.1} px their \
         poses put them apart",
        drawn.width
    );
}

/// A multi-shape is drawn at its body-frame offset and size, and not when switched off.
#[test]
fn a_shape_draws_at_its_offset_and_size_until_switched_off() {
    let scene = |on_off: i32| {
        observer_and_sun()
            .craft("target", [0.0, 0.0, 1_000.0], [0.0, 0.0, 0.0])
            .model("CUBE", "target", [4.0, 4.0, 4.0], [0.0, 0.0, 0.0])
            .shape("target", "CUBE", [4.0, 4.0, 4.0], [20.0, 0.0, 0.0], [0.0, 0.0, 0.0], on_off)
    };
    let ppm = pixels_per_metre(1_000.0);
    let shown = scene(1).draw("shape-on", &[]).blob();
    let hidden = scene(-1).draw("shape-off", &[]).blob();
    eprintln!(
        "with the shape {:.0} px wide, switched off {:.0} px; {ppm:.4} px per metre",
        shown.width, hidden.width
    );
    let spread = 24.0 * ppm;
    assert!(
        (shown.width - spread).abs() < 0.2 * spread,
        "the body and its shape 20 m along +x span {:.0} px, not the {spread:.1} px their \
         offset puts them apart",
        shown.width
    );
    let alone = 4.0 * ppm;
    assert!(
        (hidden.width - alone).abs() < 0.2 * alone,
        "a shape switched off still drew: the frame is {:.0} px wide, not the {alone:.1} px \
         of the body alone",
        hidden.width
    );
}

/// A shape's MRP turns it in the body frame, on a part drawn by its shapes alone.
#[test]
fn a_turned_shape_lies_along_its_rotated_axis() {
    // A 90 deg turn about body +z is the MRP tan(22.5 deg) along +z.
    let quarter = (std::f64::consts::FRAC_PI_4 / 2.0).tan();
    let rod = |sigma_z: f64| {
        observer_and_sun()
            .part("target_rod", "target", [0.0, 0.0, 1_000.0], [0.0, 0.0, 0.0])
            .shape("target_rod", "CUBE", [30.0, 3.0, 3.0], [0.0, 0.0, 0.0], [0.0, 0.0, sigma_z], 1)
            .draw(&format!("shape-turn-{sigma_z:.3}"), &[])
            .blob()
    };
    let level = rod(0.0);
    let turned = rod(quarter);
    eprintln!(
        "rod level {:.0} x {:.0} px, turned {:.0} x {:.0} px",
        level.width, level.height, turned.width, turned.height
    );
    assert!(
        level.width > 4.0 * level.height,
        "a rod along body +x reads {:.0} x {:.0} px, not long across",
        level.width,
        level.height
    );
    assert!(
        turned.height > 4.0 * turned.width,
        "the rod turned 90 deg about +z reads {:.0} x {:.0} px, not long upright",
        turned.width,
        turned.height
    );
}

/// A rotated spacecraft is drawn with the same rotation sense.
#[test]
fn a_yawed_craft_moves_its_payload_the_way_the_attitude_says() {
    // The MRP for a 90 deg yaw about +z is tan(22.5 deg) = 0.414 along +z.
    let quarter = (std::f64::consts::FRAC_PI_4 / 2.0).tan();
    let turned = |sigma_z: f64| {
        observer_and_sun()
            .craft("target", [0.0, 0.0, 1_000.0], [0.0, 0.0, sigma_z])
            .model("CUBE", "target", [4.0, 4.0, 4.0], [10.0, 0.0, 0.0])
            .draw(&format!("attitude-{sigma_z:.3}"), &[])
            .blob()
    };

    let level = turned(0.0);
    let right = turned(quarter);
    let left = turned(-quarter);
    let drift = pixels_per_metre(1_000.0) * 10.0;
    let (rdx, rdy) = (right.cx - center(), right.cy - center());
    let (ldx, ldy) = (left.cx - center(), left.cy - center());
    eprintln!(
        "10 m out along body +x: level dx {:+.1} dy {:+.1}; +90 deg dx {rdx:+.1} dy {rdy:+.1}; \
         -90 deg dx {ldx:+.1} dy {ldy:+.1}; expected drift {drift:.1} px",
        level.cx - center(),
        level.cy - center(),
    );

    let level_dx = level.cx - center();
    assert!(
        level_dx.abs() > drift * 0.5,
        "a payload 10 m off the body axis sits at dx {level_dx:+.1} px, which is not off center \
         at all"
    );
    assert!(
        (level.cy - center()).abs() < drift * 0.25,
        "the payload drifted {:+.1} px vertically with no rotation applied",
        level.cy - center()
    );

    assert!(
        rdx.abs() < drift * 0.25 && ldx.abs() < drift * 0.25,
        "a 90 deg yaw left the payload horizontally off center: {rdx:+.1} and {ldx:+.1} px"
    );
    assert!(
        rdy.abs() > drift * 0.5 && ldy.abs() > drift * 0.5,
        "the yaw moved the payload {rdy:+.1} and {ldy:+.1} px vertically, which is not the 10 m \
         offset showing up"
    );
    assert!(
        rdy.signum() != ldy.signum(),
        "+90 and -90 deg put the payload on the same side ({rdy:+.1}, {ldy:+.1}): the turn has no \
         direction"
    );
    assert!(
        rdy > 0.0,
        "a +90 deg yaw put body +x at {rdy:+.1} px vertically — above the middle. Either the \
         attitude is drawn inverted, or the camera basis is not the x-right, y-down, +z-forward \
         one the code documents"
    );
}

/// Disc brightness follows the sun's phase as the Lambert shading model predicts.
#[test]
fn a_lit_disc_follows_the_sun_through_its_phases() {
    let moon_at: V3 = [0.0, 0.0, 2.0e7];
    let radius_m = bodies::lookup("moon").expect("moon is in the body table").radius_m;
    let distance = 1.0e11_f64;
    // Phase angle `deg`, toward `-x`: 0 deg behind the camera, 180 deg behind the body.
    let sun_at = |deg: f64| -> V3 {
        let rad = deg.to_radians();
        [-distance * rad.sin(), 0.0, moon_at[2].mul_add(1.0, -distance * rad.cos())]
    };
    let disc = apparent_radius(radius_m, moon_at[2]);
    let in_disc = |x: usize, y: usize| {
        distance_sq(axis(x) - center(), axis(y) - center()) < (disc - 1.0) * (disc - 1.0)
    };
    let shot = |deg: f64| -> (Frame, f64) {
        let frame = observer()
            .body("moon", moon_at)
            .body("sun", sun_at(deg))
            .draw(&format!("phase-{deg:.0}"), &[]);
        let (mean, pixels) = frame.mean_luma(in_disc);
        assert!(pixels > 15_000, "only {pixels} pixels fell inside the disc at phase {deg:.0}");
        (frame, mean)
    };

    // The full disc calibrates the surface; other phases are predictions.
    let (_, full) = shot(0.0);
    let Material { ambient, intensity, .. } = Material::PLANET;
    let predicted_luma = |deg: f64| {
        let lit = mean_illumination(moon_at, radius_m, sun_at(deg));
        255.0 * intensity.mul_add(lit, ambient)
    };
    let surface = full / predicted_luma(0.0);
    eprintln!("full disc reads {full:.1}; that fixes the surface map at {surface:.3} of full");
    assert!(
        (0.1..=0.95).contains(&surface),
        "the full disc implies a surface brightness of {surface:.3}, which is no map at all"
    );

    let mut previous = full;
    for deg in [60.0, 90.0, 120.0] {
        let (_, mean) = shot(deg);
        let expected = surface * predicted_luma(deg);
        let ratio = mean / expected;
        eprintln!("phase {deg:.0} deg: mean {mean:.1}, expected {expected:.1}, ratio {ratio:.3}");
        // Disc means sit a few percent under the model: edge pixels blend with the black sky.
        assert!(
            (0.85..=1.15).contains(&ratio),
            "at phase {deg:.0} deg the disc reads {mean:.1} where the shading model predicts \
             {expected:.1}, ratio {ratio:.2}: the sun's position is not driving the picture the \
             way the model does"
        );
        assert!(
            mean < previous,
            "the disc brightened as the sun went behind it: {mean:.1} after {previous:.1}"
        );
        previous = mean;
    }
}

/// The lit half of a half-lit body faces the sun and follows it.
#[test]
fn the_bright_side_of_a_half_lit_body_is_the_side_the_sun_is_on() {
    let moon_at: V3 = [0.0, 0.0, 2.0e7];
    let radius_m = bodies::lookup("moon").expect("moon is in the body table").radius_m;
    let disc = apparent_radius(radius_m, moon_at[2]);
    let in_disc = |x: usize, y: usize| {
        distance_sq(axis(x) - center(), axis(y) - center()) < (disc * 0.92) * (disc * 0.92)
    };

    for sun_x in [-1.0e11_f64, 1.0e11] {
        let frame = observer()
            .body("moon", moon_at)
            .body("sun", [sun_x, 0.0, moon_at[2]])
            .draw(&format!("flank-{sun_x:.0}"), &[]);
        // Screen x grows with world x.
        let lit_left = sun_x < 0.0;
        let on_sun_side = |x: usize| {
            let offset = axis(x) - center();
            (lit_left && offset < 0.0) || (!lit_left && offset > 0.0)
        };
        let (day, day_px) = frame.mean_luma(|x, y| in_disc(x, y) && on_sun_side(x));
        let (night, night_px) = frame.mean_luma(|x, y| in_disc(x, y) && !on_sun_side(x));
        eprintln!(
            "sun on {}: day {day:.1} over {day_px} px, night {night:.1} over {night_px} px",
            if lit_left { "the left" } else { "the right" }
        );

        assert!(
            day_px > 3_000 && night_px > 3_000,
            "the two halves held {day_px} and {night_px} pixels: the disc is not where the \
             scene puts it"
        );
        assert!(
            day > night * 3.0,
            "with the sun at x {sun_x:.0} the sunward half reads {day:.1} and the far half \
             {night:.1}: the sun's direction is not deciding which side is lit"
        );
        assert!(
            night > 0.5,
            "the night half reads {night:.1}, which is not an ambient floor but nothing at all"
        );
    }
}

/// A camera with no sky gets a black field; one with a sky does not.
#[test]
fn no_sky_is_black_and_a_named_sky_is_not() {
    let dark = observer().draw("sky-black", &[]);
    let stars = observer_under("ESO").draw("sky-named", &[]);
    eprintln!("no sky peaks at {}, a named sky peaks at {}", dark.peak(), stars.peak());

    assert!(
        dark.peak() <= 8,
        "a camera with no sky peaks at {}: something is drawn that the world did not ask for",
        dark.peak()
    );
    assert!(
        stars.peak() > 8,
        "a named sky peaks at {}, no brighter than no sky at all: the star field never arrives",
        stars.peak()
    );
}

/// A lit planet in view is drawn, and an empty view draws nothing.
#[test]
fn a_lit_planet_never_draws_an_empty_frame_and_an_empty_view_does() {
    let full = observer_and_sun().body("earth", [0.0, 0.0, 6.0e7]).draw("planet-present", &[]);
    let blob = full.blob();
    let total = wide(u64::try_from(full.width * full.height).unwrap_or(0));
    let fraction = blob.area / total;
    eprintln!("earth fills {fraction:.4} of the frame, peak {}", full.peak());
    assert!(
        (0.02..=0.6).contains(&fraction),
        "a planet 60 000 km out fills {fraction:.4} of the frame"
    );

    let empty = observer().draw("planet-absent", &[]);
    let lit = empty.lit().len();
    assert!(lit == 0, "a view with nothing in it has {lit} lit pixels (peak {})", empty.peak());
}

// Spacecraft colour and texture.

/// A 2 m texture-mapped cube as obj text.
const CUBE_OBJ: &str = "\
v -1 -1 -1
v 1 -1 -1
v 1 1 -1
v -1 1 -1
v -1 -1 1
v 1 -1 1
v 1 1 1
v -1 1 1
vt 0 0
vt 1 0
vt 1 1
vt 0 1
vn 0 0 -1
vn 0 0 1
vn -1 0 0
vn 1 0 0
vn 0 -1 0
vn 0 1 0
mtllib hull.mtl
usemtl hull
f 1/1/1 3/3/1 2/2/1
f 1/1/1 4/4/1 3/3/1
f 6/2/2 8/4/2 5/1/2
f 6/2/2 7/3/2 8/4/2
f 5/1/3 4/4/3 1/1/3
f 5/1/3 8/4/3 4/4/3
f 2/2/4 7/3/4 6/2/4
f 2/2/4 3/3/4 7/3/4
f 5/1/5 2/2/5 6/2/5
f 5/1/5 1/1/5 2/2/5
f 4/4/6 7/3/6 3/3/6
f 4/4/6 8/4/6 7/3/6
";

/// Write a mesh and the named paint files to a fixture directory; returns the obj path.
fn paint_fixture(tag: &str, mtl: Option<&str>) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("fixture-{tag}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("fixture directory");
    let obj = dir.join("craft.obj");
    std::fs::write(&obj, CUBE_OBJ).expect("mesh written");
    if let Some(text) = mtl {
        std::fs::write(dir.join("hull.mtl"), text).expect("material written");
    }
    obj
}

/// Write a solid image beside a mesh and return its path.
fn paint_image(mesh: &Path, colour: [u8; 4]) -> PathBuf {
    let path = mesh.with_file_name("paint.png");
    image::RgbaImage::from_pixel(4, 4, image::Rgba(colour)).save(&path).expect("image written");
    path
}

/// Per-channel mean over lit pixels, and their count.
fn paint_means(frame: &Frame) -> ([f64; 3], usize) {
    lit_means(frame, |_, _| true)
}

/// Per-channel mean over lit pixels within a frame region.
fn lit_means(frame: &Frame, keep: impl Fn(usize, usize) -> bool) -> ([f64; 3], usize) {
    let lit = frame.lit().into_iter().filter(|(x, y)| keep(*x, *y)).collect::<Vec<_>>();
    let (mut r, mut g, mut b) = (0u64, 0u64, 0u64);
    for (x, y) in &lit {
        let [pr, pg, pb] = frame.at(*x, *y);
        r += u64::from(pr);
        g += u64::from(pg);
        b += u64::from(pb);
    }
    let count = lit.len().max(1);
    ([r as f64 / count as f64, g as f64 / count as f64, b as f64 / count as f64], lit.len())
}

/// Render one spacecraft 1 km down the boresight, fully lit from behind the camera.
fn craft_frame(tag: &str, mesh: &Path, colour: Option<[u8; 3]>, texture: &str) -> Frame {
    observer_and_sun()
        .craft("target", [0.0, 0.0, 1_000.0], [0.0, 0.0, 0.0])
        .model_with(
            &mesh.to_string_lossy(),
            "target",
            [20.0, 20.0, 20.0],
            [0.0, 0.0, 0.0],
            colour,
            texture,
        )
        .draw(tag, &[])
}

/// Channel names for failure messages.
const CHANNELS: [&str; 3] = ["red", "green", "blue"];

#[test]
fn a_craft_wears_the_colour_its_material_file_declares() {
    let painted = craft_frame(
        "paint-red",
        &paint_fixture("red", Some("newmtl hull\nKd 0.9 0.1 0.1\n")),
        None,
        "",
    );
    // The same mesh without a material file, as a control.
    let bare = craft_frame("paint-bare", &paint_fixture("bare", None), None, "");

    let (red, lit_red) = paint_means(&painted);
    let (neutral, lit_bare) = paint_means(&bare);
    assert!(
        lit_red > 200 && lit_bare > 200,
        "both frames must show a craft: {lit_red}, {lit_bare}"
    );
    let spread = |means: [f64; 3]| {
        means
            .iter()
            .enumerate()
            .map(|(i, v)| format!("{} {v:.0}", CHANNELS[i]))
            .collect::<Vec<_>>()
            .join(", ")
    };
    eprintln!("painted: {} | unpainted: {}", spread(red), spread(neutral));
    assert!(
        red[0] > red[1] + 60.0 && red[0] > red[2] + 60.0,
        "a material that declares red should paint a red craft: {}",
        spread(red)
    );
    assert!(
        neutral[0].abs() < neutral[1] + 10.0
            && (neutral[0] - neutral[2]).abs() < 10.0
            && (neutral[1] - neutral[2]).abs() < 10.0,
        "the control mesh names no paint and must stay neutral: {}",
        spread(neutral)
    );
}

#[test]
fn two_craft_sharing_one_mesh_keep_their_own_colours() {
    // One mesh, two spacecraft 60 m apart with different colours: the upload cache
    // must key on colour as well as mesh.
    let mesh = paint_fixture("two", None);
    let on = |name: &str, x: f64, colour: [u8; 3]| {
        observer_and_sun()
            .craft(name, [x, 0.0, 1_000.0], [0.0, 0.0, 0.0])
            .model_with(
                &mesh.to_string_lossy(),
                name,
                [20.0, 20.0, 20.0],
                [0.0, 0.0, 0.0],
                Some(colour),
                "",
            )
            .message
    };
    let mut both = on("left", -30.0, [220, 20, 20]);
    let right = on("right", 30.0, [20, 20, 220]);
    both.spacecraft.extend(right.spacecraft);
    let settings = both.settings.get_or_insert_with(VizSettingsPb::default);
    settings.custom_models.extend(right.settings.expect("the second model").custom_models);
    let frame = Scene { message: both }.draw("paint-two", &[]);

    let (left, lit_left) = lit_means(&frame, |x, _| (x as f64) < center());
    let (right, lit_right) = lit_means(&frame, |x, _| (x as f64) >= center());
    eprintln!("left {left:?} over {lit_left} px; right {right:?} over {lit_right} px");
    assert!(
        lit_left > 150 && lit_right > 150,
        "both craft must be in view: {lit_left}, {lit_right}"
    );
    assert!(left[0] > left[2] + 60.0, "the red craft should sit on the red side: {left:?}");
    assert!(right[2] > right[0] + 60.0, "and the blue craft on the blue side: {right:?}");
}
#[test]
fn an_image_a_material_names_paints_the_craft() {
    let mesh = paint_fixture("image", Some("newmtl hull\nKd 0.9 0.1 0.1\nmap_Kd paint.png\n"));
    paint_image(&mesh, [20, 30, 240, 255]);
    let imaged = craft_frame("paint-image", &mesh, None, "");

    // Same material without the image line: blue where red was shows the image is used.
    let coloured = craft_frame(
        "paint-colour",
        &paint_fixture("colour-only", Some("newmtl hull\nKd 0.9 0.1 0.1\n")),
        None,
        "",
    );

    let (blue, lit_blue) = paint_means(&imaged);
    let (red, lit_red) = paint_means(&coloured);
    eprintln!("map_Kd reads {blue:?} over {lit_blue} px, against {red:?} for the colour alone over {lit_red}");
    assert!(lit_blue > 200, "the imaged craft must fill a craft-sized patch: {lit_blue} px");
    assert!(blue[2] > blue[0] + 60.0, "a blue image should put blue well past red: {blue:?}");
    assert!(red[0] > red[2] + 60.0, "and without it the same file is still red: {red:?}");
}

#[test]
fn a_texture_the_world_names_reaches_the_frame() {
    // No material file, so the colour can only come from the `CustomModel` field.
    let mesh = paint_fixture("message-texture", None);
    let image = paint_image(&mesh, [20, 220, 30, 255]);

    let named = craft_frame("paint-named", &mesh, None, &image.to_string_lossy());
    let plain = craft_frame("paint-plain", &mesh, None, "");

    let (green, lit_green) = paint_means(&named);
    let (neutral, lit_plain) = paint_means(&plain);
    eprintln!("customTexturePath reads {green:?} over {lit_green} px; the same mesh unpainted reads {neutral:?} over {lit_plain}");
    assert!(lit_green > 200, "the painted craft must be there to measure: {lit_green} px");
    assert!(
        green[1] > green[0] + 60.0 && green[1] > green[2] + 60.0,
        "a green image named in the message should paint a green craft: {green:?}"
    );
    assert!(
        (neutral[0] - neutral[1]).abs() < 10.0 && (neutral[1] - neutral[2]).abs() < 10.0,
        "the control mesh names no paint and must stay neutral: {neutral:?}"
    );
}

/// A craft in Earth's shadow keeps only a faint share of its sunlit brightness.
#[test]
fn a_craft_in_earths_shadow_goes_dark() {
    // Sun 45 degrees off the boresight behind the camera; Earth on the line from the
    // target to the sun, 7000 km from the target and outside the view.
    let target = [0.0, 0.0, 100.0];
    let sun = [-1.0e11, 0.0, -1.0e11];
    let earth = [-4.95e6, 0.0, -4.95e6 + 100.0];
    let scene = |with_earth: bool| {
        let base = observer().body("sun", sun);
        let base = if with_earth { base.body("earth", earth) } else { base };
        base.craft("target", target, [0.0, 0.0, 0.0]).model(
            "CUBE",
            "target",
            [20.0, 20.0, 20.0],
            [0.0, 0.0, 0.0],
        )
    };
    let face = |x: usize, y: usize| {
        let (dx, dy) = (axis(x) - center(), axis(y) - center());
        dx.abs() < 6.0 && dy.abs() < 6.0
    };
    let (sunlit, _) = scene(false).draw("craft-sunlit", &[]).mean_luma(face);
    let (eclipsed, _) = scene(true).draw("craft-eclipsed", &[]).mean_luma(face);
    eprintln!("cube face luma: {sunlit:.1} in sunlight, {eclipsed:.1} in Earth's shadow");
    assert!(sunlit > 60.0, "the sunlit face reads {sunlit:.1}: the cube is not lit");
    assert!(
        eclipsed < 0.35 * sunlit,
        "the eclipsed face reads {eclipsed:.1} against {sunlit:.1} sunlit: the shadow does not dim it"
    );
    assert!(
        eclipsed > 2.0,
        "the eclipsed face reads {eclipsed:.1}: it should stay faintly visible"
    );
}
