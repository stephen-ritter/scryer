//! What a rendered frame owes the world it was drawn from.
//!
//! These tests hand-write scene messages, frame them as a scene file, and play
//! them back through the binary. The scene is then exactly the numbers written
//! below: no simulation, no ephemeris, no luck about what happened to be in
//! view. The frames have to agree with facts that come from somewhere other than
//! the picture — the radius of a body at a range, the direction of the sun, the
//! size of a mesh, the sense of an attitude, whether a world has air.
//!
//! Nothing here compares our frames to another renderer's, and nothing grades a
//! picture against a committed image. Each assertion is one number with a reason
//! attached, and where a claim is load-bearing another test takes it away on
//! purpose: the glow law is measured on an airless body too, where it must come
//! out zero, and the day/night law is run with the sun on both sides.
//!
//! Frames are measured in luma, `0.299 R + 0.587 G + 0.114 B`. `SKY_THRESHOLD`
//! separates a lit surface from the black of an undeclared sky — a wide margin
//! when a lit face runs above 200 and the sky sits at 0. Every test prints what
//! it measured, so a failure reads as a number rather than a mystery.

use std::path::{Path, PathBuf};
use std::process::Command;

use image::ImageReader;
use renderer_vk::Material;
use scene_core::bodies;
use viz_wire::pb::viz_message::{
    CameraConfig, CelestialBody, CustomModel, Spacecraft, TimeStamp, VizSettingsPb,
};
use viz_wire::pb::VizMessage;
use viz_wire::recording::encode_record;

/// Luma above which a pixel counts as lit rather than sky.
const SKY_THRESHOLD: f64 = 40.0;

/// Vertical field of view these scenes use [rad], edge to edge.
const FOV_Y: f64 = 0.5;

/// Frame size, square [px].
const SIZE: i64 = 512;

/// A `skybox` selector that means "draw nothing behind the scene".
const NO_SKY: &str = "black";

/// A position or direction, kept in plain arrays so the geometry below is
/// visible rather than borrowed from the library under test.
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

/// Squared distance of a point from a center, without a square root.
fn distance_sq(dx: f64, dy: f64) -> f64 {
    dx.mul_add(dx, dy * dy)
}

/// Rec. 601 luma, the weights the image crate's own greyscale conversion uses.
const fn luma_weights() -> [f64; 3] {
    [0.299, 0.587, 0.114]
}

/// Rec. 601 luma of a stored `(r, g, b)` triple in `0..=255`.
fn luma(rgb: [u8; 3]) -> f64 {
    let [r, g, b] = rgb.map(f64::from);
    let [wr, wg, wb] = luma_weights();
    wr.mul_add(r, wg.mul_add(g, wb * b))
}

/// Rec. 601 luma of a `0..=1` triple, as the shading law's own scale.
fn luma_of_unit(rgb: [f64; 3]) -> f64 {
    let [wr, wg, wb] = luma_weights();
    wr.mul_add(rgb[0], wg.mul_add(rgb[1], wb * rgb[2]))
}

/// A pixel index as f64, so measurement arithmetic never mixes widths.
fn axis(index: usize) -> f64 {
    wide(u64::try_from(index).unwrap_or(0))
}

/// Half a frame, in f64, because every measurement is relative to it.
fn center() -> f64 {
    wide(u64::try_from(SIZE).unwrap_or(0)) / 2.0
}

/// A count as f64, widened through u32 rather than cast.
fn wide(value: u64) -> f64 {
    f64::from(u32::try_from(value).unwrap_or(u32::MAX))
}

/// Builds one scene message and renders it as a scene file of one instant.
///
/// One message is a whole instant: the store accumulates what it is told, so a
/// record carrying bodies, craft, a camera and a model is a complete world.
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
    /// A celestial body at a position. Radius and flattening come from the body
    /// dictionary, so naming it is enough — and it is the dictionary that says
    /// which bodies have air.
    fn body(mut self, name: &str, position: V3) -> Self {
        self.message.celestial_bodies.push(CelestialBody {
            body_name: name.to_owned(),
            position: position.to_vec(),
            rotation: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            ..Default::default()
        });
        self
    }

    /// A spacecraft at a position with an attitude, given as a modified Rodrigues
    /// vector — the same three numbers the world sends.
    fn craft(mut self, name: &str, position: V3, sigma_bn: V3) -> Self {
        self.message.spacecraft.push(Spacecraft {
            spacecraft_name: name.to_owned(),
            position: position.to_vec(),
            rotation: sigma_bn.to_vec(),
            ..Default::default()
        });
        self
    }

    /// A camera on a parent, pointed along that parent's `+z`.
    ///
    /// `cameraDir_B` on the wire carries a Unity frame correction, so the three
    /// numbers a mission script means by "no rotation relative to my spacecraft"
    /// are that correction itself: they cancel it and leave the camera aligned
    /// with its parent. Scryer's camera basis is then `x` right, `y` down,
    /// looking along `+z`. Position at the parent's own origin is a body-fixed
    /// eye.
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

    /// The mesh a craft draws: a named primitive or an obj path, scaled in
    /// metres, offset in the body frame. Custom models ride in the settings
    /// message, which is where a first tick carries them.
    fn model(self, path: &str, on: &str, scale: V3, offset: V3) -> Self {
        self.model_with(path, on, scale, offset, None, "")
    }

    /// The same, with the two paint fields the wire carries: `color` is
    /// `CustomModel.color` and `texture` its `customTexturePath`. An empty
    /// texture and a `None` colour say the world named neither, which is what
    /// the mesh's own material file is then asked for.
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

    /// Write the scene file and render its one instant, passing any renderer
    /// switches through — `--no-glow` is how the controls below take a law away
    /// and check that a test notices.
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

    /// A low percentile of all luma: the background, in a scene where one object
    /// is lit and the rest of the frame is empty sky.
    fn sky(&self) -> f64 {
        let mut sorted: Vec<f64> = self.pixels.iter().copied().map(luma).collect();
        sorted.sort_by(f64::total_cmp);
        sorted[sorted.len() / 8]
    }

    /// The brightest channel value anywhere in the frame.
    fn peak(&self) -> u8 {
        self.pixels.iter().flat_map(|rgb| rgb.iter().copied()).max().unwrap_or(0)
    }

    /// Every pixel above the sky threshold.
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

    /// Centroid, half-extents and area of everything lit. A scene built to hold
    /// something that draws nothing is a failure, not a zero, so this asserts.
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
            // A body that covers columns 10 through 15 is 6 px wide, not 5: the
            // measure is a count of columns, not a difference of indices.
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

    /// Mean luma over the pixels named by `keep`, plus how many there were.
    /// Asserts the set is not empty, so a measurement can never be taken over
    /// nothing and reported as a pass.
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

/// The measured shape of everything lit in a frame.
struct Blob {
    cx: f64,
    cy: f64,
    width: f64,
    height: f64,
    area: f64,
}

/// A camera at the origin, looking down `+z`, with no sky declared.
fn eye() -> Scene {
    eye_under(NO_SKY)
}

/// The same eye with a chosen `skybox` selector.
fn eye_under(sky: &str) -> Scene {
    Scene::default().craft("eye", [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]).camera("eye", sky)
}

/// The same camera with a sun directly behind it, so whatever is in view is lit
/// full-face: the terminator hides behind the limb and cannot confuse a
/// measurement of size or of air.
fn eye_and_sun() -> Scene {
    eye().body("sun", [0.0, 0.0, -1.0e11])
}

/// Focal length of this eye, in pixels: a ray one radian off the boresight lands
/// this many pixels from the middle.
fn focal_px() -> f64 {
    center() / (FOV_Y / 2.0).tan()
}

/// Pixels per metre at a range, through this field of view at this size: the
/// conversion every size assertion below runs on.
fn pixels_per_metre(range_m: f64) -> f64 {
    focal_px() / range_m
}

/// The radius a sphere's silhouette makes on this eye, in pixels.
///
/// The limb is the tangent line, at `asin(radius/range)` off the boresight, and a
/// perspective eye places an angle where its tangent says, so the silhouette is
/// slightly wider than the small-angle `radius/range` suggests: 107.2 px rather
/// than 106.6 for Earth at 60 000 km, a difference the size laws below are tuned
/// to see.
fn apparent_radius(radius_m: f64, range_m: f64) -> f64 {
    let sine = radius_m / range_m;
    let tangent = sine / sine.mul_add(-sine, 1.0).sqrt();
    tangent * focal_px()
}

/// A world with air scatters light where its surface is not.
///
/// The law under test is ours, in `renderer_vk::Material`: a grazing sight path
/// through the atmosphere adds a tint, strongest near the limb and closed off on
/// the night side. That law has a CPU twin, `Material::haze`, and a shader. This
/// test compares the shader's output, in pixels, against the twin — at a mid-disc
/// band and at a near-limb band — from geometry computed independently here: a
/// ray through each pixel, its intersection with the sphere the dictionary says
/// Earth is, and the two cosines the law wants.
///
/// Measured on the difference between this scene with the glow switched on and
/// switched off, because for a planet the glow is added to the stored display
/// value: whatever the surface underneath is, the difference between the two
/// frames is the glow.
#[test]
fn the_glow_on_a_world_with_air_matches_the_law_its_cpu_twin_prints() {
    let earth_at: V3 = [0.0, 0.0, 6.0e7];
    let sun_at: V3 = [0.0, 0.0, -1.0e11];
    let scene = || eye_and_sun().body("earth", earth_at);
    let with = scene().draw("twin-glow-on", &[]);
    let without = scene().draw("twin-glow-off", &["--no-glow"]);

    // The law the renderer applies to Earth, read from the same body table.
    let air = bodies::lookup("earth")
        .and_then(|spec| spec.atmosphere)
        .expect("earth has air in the body table");
    let planet = Material::PLANET.with_haze(Some(f64::from(air.strength)));

    // Two bands by `cos_view`: near the middle of the disc, and grazing the limb.
    let (limb_measured, limb_predicted, limb_pixels) =
        band(&with, &without, earth_at, sun_at, 0.10, 0.35, &planet);
    let (middle_measured, middle_predicted, middle_pixels) =
        band(&with, &without, earth_at, sun_at, 0.55, 0.70, &planet);
    eprintln!(
        "near limb: measured {limb_measured:.2} against law {limb_predicted:.2} over \
         {limb_pixels} px; mid disc: measured {middle_measured:.2} against law \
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
            "the glow reads {measured:.2} of luma {label} where the law says {predicted:.2}, a \
             ratio of {ratio:.2}: the shader and its CPU twin no longer describe the same air"
        );
    }
    // The shape of the law, not just its size: a longer sight path scatters more.
    assert!(
        limb_measured > middle_measured * 2.0,
        "the glow does not grow toward the limb ({limb_measured:.2} against \
         {middle_measured:.2}), so what is being added is not a sight-path effect"
    );
}

/// Mean luma difference and the law's own prediction over an annulus of a body.
///
/// Pixels are named by the cosine between the surface normal where a ray through
/// them meets the sphere, and the direction back at the camera — `cos_view`.
/// Saturated pixels are left out: an 8-bit buffer clips, and a clipped addition
/// measures the buffer rather than the law.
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
            // For a planet the glow is added in display units, so the difference
            // between the two frames is the glow alone: `pixel` with no surface
            // under it returns exactly the tint contribution the shader adds.
            let tinted = planet.pixel([0.0; 3], 0.0, planet.haze(cos_view, cos_sun));
            measured += luma(on) - luma(off);
            predicted = 255.0f64.mul_add(luma_of_unit(tinted), predicted);
            count += 1;
        }
    }
    let divisor = wide(u64::try_from(count).unwrap_or(0));
    (measured / divisor, predicted / divisor, count)
}

/// Where a pixel's ray meets a sphere, and the two cosines the shading law wants.
///
/// The camera basis is the one the renderer documents: `x` right, `y` down,
/// looking along `+z`, with the scene rebased onto the camera. A pixel `f` off the
/// boresight sees along a ray whose off-axis tangent is `f / focal`, so the ray is
/// built from those tangents and a unit `z`: mixing a metre-scale offset into `z`
/// would tilt every ray in the frame and leave only the centre pixel hitting
/// anything. Returns `None` for a ray that misses the body.
fn surface(x: usize, y: usize, body_at: V3, radius: f64, sun_dir: V3) -> Option<(f64, f64)> {
    let tangent_x = (axis(x) - center()) / focal_px();
    let tangent_y = (axis(y) - center()) / focal_px();
    let ray = unit([tangent_x, tangent_y, 1.0])?;
    // |t*ray - body| = radius, nearer solution: the front of the sphere.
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

/// The mean of `max(0, cos_sun)` across a body's own silhouette.
///
/// That is all the geometry a lit disc's brightness depends on: the sun's
/// direction, the sphere, the eye. It is computed here rather than taken from the
/// renderer, so a shader that agrees with a broken twin still fails.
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

/// An airless body draws no glow at all, at any radius.
///
/// The measurement above compares two frames of the same scene. Run on the Moon,
/// which the body table gives no atmosphere, that difference has to be exactly
/// zero everywhere inside the disc: if anything lifted its limb, then the glow
/// test was measuring a screen effect that has nothing to do with air. The frame
/// also has to be a disc of the right size, or the comparison would be over
/// nothing.
#[test]
fn a_world_without_air_draws_no_glow_at_all() {
    let moon_at: V3 = [0.0, 0.0, 2.0e7];
    let scene = || eye_and_sun().body("moon", moon_at);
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

/// A planet at a known range measures its own radius.
///
/// Earth at 60 000 km is 6 378 137 m across the equator: through this eye that is
/// 106.6 px of radius, and the Moon at 20 000 km is 87.1. Both are checked, at
/// different scales and different distances, against the body dictionary rather
/// than against any picture.
#[test]
fn a_planet_at_a_known_range_measures_its_own_radius() {
    for (name, range_m) in [("earth", 6.0e7_f64), ("moon", 2.0e7)] {
        let frame =
            eye_and_sun().body(name, [0.0, 0.0, range_m]).draw(&format!("radius-{name}"), &[]);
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

/// A mesh at a known range measures the size the mesh says it is.
///
/// A cuboid 30 m along `x`, 6 m along `y` and `z`, 1 000 m out through a 0.5 rad
/// eye: a shade over one pixel per metre, so about 30 px across and 6 px tall.
/// Both axes are checked, which is what makes this a scale law rather than a
/// presence law — a renderer that drew every craft at some nominal size regardless
/// of the mesh would sail through a width-only check.
#[test]
fn a_mesh_at_a_known_range_measures_its_own_size() {
    let frame = eye_and_sun()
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

/// A turned craft is drawn turned, not turned back the other way.
///
/// A small cube hung 10 m out along the body's `+x`, so the whole target sits
/// off-center in whichever direction body `+x` points. Yaw the body 90 deg about
/// its own `+z` and `+x` comes to rest on inertial `+y`, which this camera basis
/// puts below the middle. An inverse attitude puts it above, and no envelope
/// measurement would ever notice: a body spun the wrong way has the same width,
/// the same area, and the same distance from the middle at every angle. Only an
/// arrangement of parts says which way it went.
#[test]
fn a_yawed_craft_moves_its_payload_the_way_the_attitude_says() {
    // A modified Rodrigues vector for a turn of angle t along an axis is
    // tan(t/4) along it, so a 90 deg yaw is tan(22.5 deg) = 0.414 along +z.
    let quarter = (std::f64::consts::FRAC_PI_4 / 2.0).tan();
    let turned = |sigma_z: f64| {
        eye_and_sun()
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

/// A lit disc brightens and dims with the sun's phase the way a Lambert sphere
/// and this renderer's own shading law say it must.
///
/// A body on the boresight is photographed with the sun at four phases: full,
/// then 60, 90 and 120 deg around. The mean luma across the disc then has one
/// unknown, the average brightness of the surface map, and the full-disc frame
/// measures it. With that single number fixed, the other three means follow from
/// `mean_illumination` — the sun's incidence summed over the sphere from the same
/// scene numbers the wire carried — and the ambient floor and gain of
/// `Material::PLANET`. Predicting three phases off one calibration is the test: a
/// renderer that ignored the sun's position would read the same at all four, one
/// with the wrong geometry would drift with phase, and a wrong ambient floor
/// shows up first at 120 deg where almost nothing is lit.
#[test]
fn a_lit_disc_follows_the_sun_through_its_phases() {
    let moon_at: V3 = [0.0, 0.0, 2.0e7];
    let radius_m = bodies::lookup("moon").expect("moon is in the body table").radius_m;
    let distance = 1.0e11_f64;
    // The sun at phase angle `deg`, swung toward `-x`: 0 deg is behind the camera,
    // 90 deg square on the flank, 180 deg hidden behind the body.
    let sun_at = |deg: f64| -> V3 {
        let rad = deg.to_radians();
        [-distance * rad.sin(), 0.0, moon_at[2].mul_add(1.0, -distance * rad.cos())]
    };
    let disc = apparent_radius(radius_m, moon_at[2]);
    let in_disc = |x: usize, y: usize| {
        distance_sq(axis(x) - center(), axis(y) - center()) < (disc - 1.0) * (disc - 1.0)
    };
    let shot = |deg: f64| -> (Frame, f64) {
        let frame = eye()
            .body("moon", moon_at)
            .body("sun", sun_at(deg))
            .draw(&format!("phase-{deg:.0}"), &[]);
        let (mean, pixels) = frame.mean_luma(in_disc);
        assert!(pixels > 15_000, "only {pixels} pixels fell inside the disc at phase {deg:.0}");
        (frame, mean)
    };

    // The full disc calibrates the surface; every other phase is a prediction.
    let (_, full) = shot(0.0);
    let Material { ambient, intensity, .. } = Material::PLANET;
    let law = |deg: f64| {
        let lit = mean_illumination(moon_at, radius_m, sun_at(deg));
        255.0 * intensity.mul_add(lit, ambient)
    };
    let surface = full / law(0.0);
    eprintln!("full disc reads {full:.1}; that fixes the surface map at {surface:.3} of full");
    assert!(
        (0.1..=0.95).contains(&surface),
        "the full disc implies a surface brightness of {surface:.3}, which is no map at all"
    );

    let mut previous = full;
    for deg in [60.0, 90.0, 120.0] {
        let (_, mean) = shot(deg);
        let expected = surface * law(deg);
        let ratio = mean / expected;
        eprintln!(
            "phase {deg:.0} deg: mean {mean:.1}, the law says {expected:.1}, ratio {ratio:.3}"
        );
        // Measured means sit a few percent under the law at every phase: the disc
        // is measured over the silhouette the geometry predicts, whose outermost
        // ring is partly covered and blends toward the black sky, while the law
        // counts a ray that hits at all as fully lit. The offset is the same at
        // 0.946, 0.920 and 0.933, which is what makes it a coverage effect rather
        // than a phase error — a wrong phase would move the three by different
        // amounts, and moving the sun wrongly is what the assertions are for.
        assert!(
            (0.85..=1.15).contains(&ratio),
            "at phase {deg:.0} deg the disc reads {mean:.1} where the shading law says \
             {expected:.1}, ratio {ratio:.2}: the sun's position is not driving the picture the \
             way the law does"
        );
        assert!(
            mean < previous,
            "the disc brightened as the sun went behind it: {mean:.1} after {previous:.1}"
        );
        previous = mean;
    }
}

/// The bright half of a half-lit body is the half the sun is on, and moving the
/// sun moves the bright half with it.
///
/// The phase law above measures the whole disc, so it could in principle be
/// satisfied by a light that ignored which side the sun was on. This one cannot:
/// the same body and the same phase are lit from opposite flanks, and the two
/// halves of the disc have to change places. The ambient floor is 5% of the
/// surface, so the night half stays dim without becoming a hole.
#[test]
fn the_bright_side_of_a_half_lit_body_is_the_side_the_sun_is_on() {
    let moon_at: V3 = [0.0, 0.0, 2.0e7];
    let radius_m = bodies::lookup("moon").expect("moon is in the body table").radius_m;
    let disc = apparent_radius(radius_m, moon_at[2]);
    let in_disc = |x: usize, y: usize| {
        distance_sq(axis(x) - center(), axis(y) - center()) < (disc * 0.92) * (disc * 0.92)
    };

    for sun_x in [-1.0e11_f64, 1.0e11] {
        let frame = eye()
            .body("moon", moon_at)
            .body("sun", [sun_x, 0.0, moon_at[2]])
            .draw(&format!("flank-{sun_x:.0}"), &[]);
        // Screen x grows with world x, so the lit half is the one the sun is on.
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

/// A camera that asks for no sky gets a black field; one that asks for a sky gets
/// something in it.
///
/// Neither frame has a body in it, so there is nothing to light and the only
/// difference is the sky selector on the wire. A `black` frame that peaks as high
/// as a named sky is drawing a background the world never asked for; a named sky
/// that peaks as low as `black` is not reaching the frame at all.
#[test]
fn no_sky_is_black_and_a_named_sky_is_not() {
    let dark = eye().draw("sky-black", &[]);
    let stars = eye_under("ESO").draw("sky-named", &[]);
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

/// A lit planet in view never draws an empty frame — and a view with nothing in it
/// draws exactly that.
///
/// The second half is what stops the first from being trivial: a renderer that
/// smeared something across every frame would pass it, and then the size and glow
/// laws would be measuring an object that was never there.
#[test]
fn a_lit_planet_never_draws_an_empty_frame_and_an_empty_view_does() {
    let full = eye_and_sun().body("earth", [0.0, 0.0, 6.0e7]).draw("planet-present", &[]);
    let blob = full.blob();
    let total = wide(u64::try_from(full.width * full.height).unwrap_or(0));
    let fraction = blob.area / total;
    eprintln!("earth fills {fraction:.4} of the frame, peak {}", full.peak());
    assert!(
        (0.02..=0.6).contains(&fraction),
        "a planet 60 000 km out fills {fraction:.4} of the frame"
    );

    let empty = eye().draw("planet-absent", &[]);
    let lit = empty.lit().len();
    assert!(lit == 0, "a view with nothing in it has {lit} lit pixels (peak {})", empty.peak());
}

// --- what a craft is painted with ----------------------------------------

/// A 2 m cube, texture-mapped, as obj text.
///
/// Corners wind clockwise as seen from outside — the same convention the
/// primitives use, and the one the size laws above already draw lit. Each
/// corner's `uv` is its own quadrant of the image, so a paint that arrives as an
/// image covers the mesh instead of showing it one texel.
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

/// Writes a mesh beside whatever paint files a case names and hands back the obj
/// path the wire would carry. These are the test's own files in the test's own
/// directory, named apart from the frames [`craft_frame`] renders so a draw never
/// clears the fixture it is drawing from: nothing is fetched, nothing shipped is
/// read.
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

/// Writes a solid image beside a mesh and returns its path.
fn paint_image(mesh: &Path, colour: [u8; 4]) -> PathBuf {
    let path = mesh.with_file_name("paint.png");
    image::RgbaImage::from_pixel(4, 4, image::Rgba(colour)).save(&path).expect("image written");
    path
}

/// Mean of each channel over a frame's lit pixels, and how many there were.
///
/// A neutral paint keeps the three equal whatever the light level, because gray
/// scales every channel the same way; a painted one cannot. So this reads paint
/// without reading brightness, and the same measure serves a `Kd`, a `map_Kd`, a
/// wire field, and a mesh with none of them.
fn paint_means(frame: &Frame) -> ([f64; 3], usize) {
    lit_means(frame, |_, _| true)
}

/// The same, over part of the frame: how two objects in one picture are told
/// apart is by where they are, so each gets its own measurement.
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

/// One craft, one mesh, one frame: 1 km out along the boresight, sun behind the
/// eye so the face toward the camera is fully lit and its colour is the
/// brightest thing in the picture.
fn craft_frame(tag: &str, mesh: &Path, colour: Option<[u8; 3]>, texture: &str) -> Frame {
    eye_and_sun()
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

/// Names of the channels, for failures that say which one they meant.
const CHANNELS: [&str; 3] = ["red", "green", "blue"];

#[test]
fn a_craft_wears_the_colour_its_material_file_declares() {
    let painted = craft_frame(
        "paint-red",
        &paint_fixture("red", Some("newmtl hull\nKd 0.9 0.1 0.1\n")),
        None,
        "",
    );
    // The same mesh with no material file at all: if colour reached the frame
    // through anything other than that file, these two would read alike.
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
    // One mesh, two vehicles 60 m apart, named different colours. Uploaded
    // meshes are cached, so this is the case a cache keyed on the mesh alone
    // would quietly collapse: the second craft would wear the first one's paint
    // and both halves of the frame would read alike.
    let mesh = paint_fixture("two", None);
    let on = |name: &str, x: f64, colour: [u8; 3]| {
        eye_and_sun()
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

    // Same mesh, same material name, same `Kd` — with only the image line
    // removed. Blue where red was is the image arriving.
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
    // No material file in this fixture: the only paint is the one the wire
    // names, so a frame that carries it could only have read the protocol field.
    let mesh = paint_fixture("wire-texture", None);
    let image = paint_image(&mesh, [20, 220, 30, 255]);

    let named = craft_frame("paint-named", &mesh, None, &image.to_string_lossy());
    let plain = craft_frame("paint-plain", &mesh, None, "");

    let (green, lit_green) = paint_means(&named);
    let (neutral, lit_plain) = paint_means(&plain);
    eprintln!("customTexturePath reads {green:?} over {lit_green} px; the same mesh unpainted reads {neutral:?} over {lit_plain}");
    assert!(lit_green > 200, "the painted craft must be there to measure: {lit_green} px");
    assert!(
        green[1] > green[0] + 60.0 && green[1] > green[2] + 60.0,
        "a green image named by the wire should paint a green craft: {green:?}"
    );
    assert!(
        (neutral[0] - neutral[1]).abs() < 10.0 && (neutral[1] - neutral[2]).abs() < 10.0,
        "the control mesh names no paint and must stay neutral: {neutral:?}"
    );
}
