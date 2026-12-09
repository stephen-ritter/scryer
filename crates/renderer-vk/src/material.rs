//! How a lit mesh turns albedo and a sun direction into a pixel.
//!
//! One pipeline draws planets and spacecraft, but Vizard shades them with
//! two different materials, and the difference is not cosmetic: on a white
//! sphere turned broadside to the sun, the raw multiply reads 13/255 where
//! Vizard reads 88 — a craft the size of a bus goes from charcoal to
//! mid-grey. What follows is therefore measured rather than chosen.
//!
//! Probed with a UV sphere (`tests/parity/tools/light_probe.py`), one sun,
//! one camera, so every pixel of the disk has a known incidence angle and
//! luma against incidence *is* the lighting law:
//!
//! | incidence cos | scryer, raw | Vizard, planet surface | Vizard, model |
//! |---|---|---|---|
//! | −0.5 | 13 | — | 88 |
//! | 0.0  | 13 | — | 88 |
//! | 0.35 | 104 | — | 197 |
//! | 0.6  | 167 | — | 255 |
//!
//! The model column is Unity's standard material: lighting done in linear
//! light, output encoded to sRGB, an ambient floor of 0.097 and a sun of
//! about 1.35. Planets are not: Vizard's planet shader's output tracks
//! `albedo * shade` byte for byte (Earth's disk reads within a few levels
//! of scryer's raw multiply), so its maps pass straight through.
//!
//! Planets then add one thing scryer did not have: light along grazing paths,
//! the limb band. Three bodies under one sun
//! (`tests/parity/tools/bodies_probe_world.py`) and the same body at three sun
//! phases say what it is:
//!
//! | grazing cos | body, phase | Vizard minus scryer |
//! |---|---|---|
//! | 0.90 | Earth, 0 / 34 / 80 deg | +2.9 / +1.7 / +1.6 |
//! | 0.52 | Earth, 0 / 34 / 80 deg | +10.4 / +10.4 / +8.5 |
//! | 0.22 | Earth, 0 / 34 / 80 deg | +22.2 / +23.9 / +19.7 |
//! | 0.11 | Earth, 0 / 34 / 80 deg | +35.1 / +36.4 / +30.9 |
//! | 0.11 | Mars | +25.8 |
//! | 0.11 | Moon | map only, no band |
//!
//! Three properties follow, and all three are measured rather than assumed.
//! It is a function of the *view* — the same at all three sun phases, so the
//! sun's incidence barely matters once the surface is lit at all — and it
//! needs daylight, since the night side of the limb reads the same in both
//! renderers. It carries a per-body strength, Earth's being about 1.5 times
//! Mars's, which is the ratio of the `strength` numbers in Vizard's own body
//! dictionary. And the airless Moon shows no band of the kind at all, so this
//! is not a term shared by every planet: it belongs to bodies with air.
//!
//! Nothing is drawn *beyond* the silhouette by either renderer — a shell 1.5%
//! to 6% larger than the body reads 0.00 in Vizard's frames — so the band is
//! airglow composited inside the disk, not a halo, and a rim sprite around a
//! planet would be wrong.

use std::fmt;

/// Linear-light floor every face gets, whatever it points at.
///
/// Also the ambient of [`Material::PLANET`], which is where the value came
/// from before any of this was measured.
pub const AMBIENT: f64 = 0.05;

/// Display levels of grazing glow per unit of the body table's atmosphere
/// `strength`.
///
/// The body dictionary carries Vizard's own relative numbers — 15 for Earth,
/// 10 for Mars, nothing for the Moon — and this single constant turns them into
/// the measured band: 44 levels at the horizon on Earth, 29 on Mars. Fitted by
/// `tests/parity/tools/haze_shape_fit.py` over 24 Earth annuli at three sun
/// phases, with one free brightness gain per world to absorb the map scryer
/// ships instead of Vizard's — 0.9 levels rms, and 1.1 to 1.8 with a whole
/// geometry held out. The fit then carries to Mars changing nothing but the
/// table strength: within 4 levels everywhere except the outermost annulus,
/// which antialiasing dominates and nothing is tuned against.
pub const HAZE_GAIN: f64 = 2.92;

/// Scale of the glow's fall-off in the grazing cosine: `exp(-dot(n, view) / HAZE_WIDTH)`.
///
/// An exponential, measured better than the two alternatives tried — a power of
/// `(1 - mu)` fitted to 1.1 levels and the shell path length `1/mu` to 1.2,
/// against this at 0.9 (`haze_shape_fit.py` prints all three).
pub const HAZE_WIDTH: f64 = 0.36;

/// Colour of the glow, in `0..=1` map units and relative to itself: a pale
/// blue, from the channel ratios of the limb band on both Earth and Mars
/// (r:g:b of +27.5/+32.8/+40.3 and +22/+26/+27 once each body's own map offset
/// is removed — the same colour twice, from two different surfaces).
pub const HAZE_TINT: [f64; 3] = [0.75, 0.89, 1.0];

/// Daylight switch on the sun's incidence: closed at or below the first value,
/// open at or above the second.
///
/// The quarter-phase probe frames (`tools/atmosphere_probe_read.py`) read the
/// band at every sun angle a disk offers: at grazing view it is 0 levels for
/// incidence below 0.05, about three quarters of its full value by 0.17, and
/// unchanged between 0.36 and 0.68 — so the switch closes at the terminator and
/// saturates before mid-morning.
///
/// Where it closes matters beyond colour. Opening it at incidence -0.05 let the
/// glow lift a dark crescent just inside the terminator over the "drawn scene"
/// threshold, which grew scryer's apparent disk by a pixel and moved its centre
/// 2.7 px against Vizard's: a shading term that changes the silhouette is wrong
/// even where its brightness is right.
pub const HAZE_DAYLIGHT: [f64; 2] = [0.0, 0.25];

/// A lit surface: how much light a face gets by orientation, and whether
/// that light is combined in linear light or directly in the map's own
/// encoded space.
#[derive(Clone, Copy, PartialEq)]
pub struct Material {
    /// Linear-light floor for every face, whatever its orientation.
    pub ambient: f64,
    /// Gain on `max(dot(normal, sun), 0)`.
    pub intensity: f64,
    /// Combine in linear light and re-encode for display, as a Unity
    /// material does. `false` multiplies the map directly.
    pub linear_lighting: bool,
    /// Grazing glow, in `0..=1` map units, at a surface seen edge-on in full
    /// daylight: [`Material::haze`] gives the value at any orientation.
    ///
    /// Zero for a spacecraft and for a body with no atmosphere; the body
    /// dictionary decides, through [`Material::with_haze`].
    pub haze: f64,
}

impl fmt::Debug for Material {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Material(ambient {:.3}, intensity {:.2}, {}, haze {:.4})",
            self.ambient,
            self.intensity,
            if self.linear_lighting { "linear + sRGB" } else { "raw multiply" },
            self.haze,
        )
    }
}

impl Material {
    /// Vizard's planet surface: `albedo * (0.05 + dot)` with no transfer
    /// between, which is what both renderers' Earth disks measure, and no air
    /// until [`Material::with_haze`] says otherwise.
    pub const PLANET: Self =
        Self { ambient: AMBIENT, intensity: 1.0, linear_lighting: false, haze: 0.0 };

    /// Vizard's model material: Unity standard, ambient 0.097 and sun 1.35
    /// in linear light, sRGB out. Fit to the probe sphere's curve — see the
    /// module header — where the raw multiply leaves a craft near black.
    pub const CRAFT: Self =
        Self { ambient: 0.097, intensity: 1.35, linear_lighting: true, haze: 0.0 };

    /// [`Self::PLANET`] with a body's share of grazing glow.
    ///
    /// `strength` is the number Vizard's body dictionary carries for that
    /// body — 15 for Earth, 10 for Mars, and no entry at all for a body with
    /// no air, which is why the type takes an `Option` and an airless body
    /// keeps the bare [`Self::PLANET`].
    #[must_use]
    pub fn with_haze(self, strength: Option<f64>) -> Self {
        Self { haze: strength.map_or(0.0, |s| s * HAZE_GAIN / 255.0), ..self }
    }

    /// Grazing glow at a surface whose normal faces the camera with cosine
    /// `cos_view`, under a sun at cosine `cos_sun`, in `0..=1` map units.
    ///
    /// The two cosines are of the *unclamped* dot products: the daylight
    /// switch needs to know which side of the terminator a point is on, which
    /// `max(dot, 0)` would throw away.
    #[must_use]
    pub fn haze(&self, cos_view: f64, cos_sun: f64) -> f64 {
        if self.haze == 0.0 {
            return 0.0;
        }
        let width = HAZE_DAYLIGHT[1] - HAZE_DAYLIGHT[0];
        let day = ((cos_sun - HAZE_DAYLIGHT[0]) / width).clamp(0.0, 1.0);
        let path = (-cos_view.clamp(0.0, 1.0) / HAZE_WIDTH).exp();
        // Smoothstep on the daylight switch, as `planet.wgsl` writes it.
        let gate = day * day * day.mul_add(-2.0, 3.0);
        self.haze * path * gate
    }

    /// Shade factor at a surface with lambert `cos = max(dot(n, sun), 0)`.
    #[must_use]
    pub fn shade(&self, lambert: f64) -> f64 {
        self.intensity.mul_add(lambert.max(0.0), self.ambient)
    }

    /// The pixel a surface of `albedo` (bytes over 255) reads under a
    /// `shade` factor and a `haze` add — the CPU twin of the shader's last
    /// lines.
    ///
    /// The linear-light path decodes the map, lights it, and encodes the
    /// result, which is exactly the round trip a Unity material makes; the
    /// raw path multiplies bytes, which is what a planet's does. The glow is
    /// added afterwards in either path, in display space: only planets set
    /// one, and a planet's whole shading lives in display space already.
    #[must_use]
    pub fn pixel(&self, albedo: [f64; 3], shade: f64, haze: f64) -> [f64; 3] {
        core::array::from_fn(|k| {
            let surface = if self.linear_lighting {
                linear_to_srgb(srgb_to_linear(albedo[k]) * shade)
            } else {
                albedo[k] * shade
            };
            HAZE_TINT[k].mul_add(haze, surface)
        })
    }

    /// Uniform words: ambient, intensity, the linear-lighting flag, and the
    /// glow strength, matching `ObjParams::material` in `planet.wgsl`.
    #[must_use]
    pub fn param_words(&self) -> [f32; 4] {
        [
            self.ambient as f32,
            self.intensity as f32,
            f32::from(self.linear_lighting),
            self.haze as f32,
        ]
    }

    /// The shape of the glow, as `planet.wgsl` applies it: the fall-off width,
    /// then the sun cosines at which the daylight switch closes and opens.
    /// Emitted into the uniform so the shader cannot drift from
    /// [`Material::haze`].
    #[must_use]
    pub const fn haze_words() -> [f32; 4] {
        [HAZE_WIDTH as f32, HAZE_DAYLIGHT[0] as f32, HAZE_DAYLIGHT[1] as f32, 0.0]
    }

    /// [`HAZE_TINT`] as the uniform's fourth `vec4`, alpha unused.
    #[must_use]
    pub const fn haze_tint_words() -> [f32; 4] {
        [HAZE_TINT[0] as f32, HAZE_TINT[1] as f32, HAZE_TINT[2] as f32, 0.0]
    }
}

/// sRGB electro-agreement decode: a stored byte value to linear light.
#[must_use]
pub fn srgb_to_linear(value: f64) -> f64 {
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

/// Encode linear light for display, clamped like the framebuffer.
#[must_use]
pub fn linear_to_srgb(value: f64) -> f64 {
    let value = value.clamp(0.0, 1.0);
    if value <= 0.003_130_8 {
        value * 12.92
    } else {
        1.055f64.mul_add(value.powf(1.0 / 2.4), -0.055)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The measured band, annulus by annulus, for the bodies and phases quoted
    /// in the module header: `mu` against Vizard-minus-scryer luma at sun
    /// phases 0, 34 and 80 deg.
    const MEASURED_EARTH: [(f64, [f64; 3]); 4] = [
        (0.90, [2.9, 1.7, 1.6]),
        (0.52, [10.4, 10.4, 8.5]),
        (0.22, [22.2, 23.9, 19.7]),
        (0.11, [35.1, 36.4, 30.9]),
    ];

    /// Earth's grazing glow, as `Material::haze` predicts it, against what the
    /// probe frames measured — three sun phases at each grazing cosine, in
    /// display levels.
    ///
    /// The tolerances are the spread of the measurements themselves plus one
    /// level, so this fails if the exponent or the gain is retuned away from
    /// the data and passes on nothing weaker than what was actually seen.
    #[test]
    fn earths_glow_reproduces_the_measured_band() {
        let earth = Material::PLANET.with_haze(Some(15.0));
        for (cos_view, measured) in MEASURED_EARTH {
            let predicted = earth.haze(cos_view, 1.0) * 255.0;
            let low = measured.iter().copied().fold(f64::INFINITY, f64::min);
            let high = measured.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            assert!(
                predicted > low - 3.0 && predicted < high + 3.0,
                "mu {cos_view:.2}: predicted {predicted:.1} levels, \
                 measured {low:.1}..{high:.1}"
            );
        }
    }

    #[test]
    fn a_body_without_air_has_no_glow_and_strength_scales_it() {
        let no_air = Material::PLANET.with_haze(None).haze(0.0, 1.0);
        let default = Material::PLANET.haze(0.0, 1.0);
        assert!(no_air.abs() < 1e-15, "a body with no air: {no_air}");
        assert!(default.abs() < 1e-15, "the default planet has no air: {default}");
        // What separates bodies in one frame is the dictionary's number and
        // nothing else: Mars at 10 is two thirds of Earth at 15.
        let ratio = Material::PLANET.with_haze(Some(10.0)).haze(0.11, 1.0)
            / Material::PLANET.with_haze(Some(15.0)).haze(0.11, 1.0);
        assert!((ratio - 10.0 / 15.0).abs() < 1e-12, "{ratio}");
    }

    #[test]
    fn the_glow_needs_daylight_and_grows_toward_the_limb() {
        let earth = Material::PLANET.with_haze(Some(15.0));
        // The night limb reads the same in both renderers: the switch is shut.
        let night = earth.haze(0.0, -0.05);
        assert!(night.abs() < 1e-15, "just behind the terminator: {night}");
        assert!(earth.haze(0.0, 0.4) > 0.99 * earth.haze(0.0, 1.0));
        assert!(earth.haze(0.0, 0.0) < 0.4 * earth.haze(0.0, 0.4));
        // Twilight, measured at grazing view: 0 levels just past the terminator
        // and about three quarters of the band by incidence 0.17.
        let full = earth.haze(0.05, 1.0);
        assert!(earth.haze(0.05, 0.02) < 0.1 * full, "just past the terminator");
        let ratio = earth.haze(0.05, 0.17) / full;
        assert!(ratio > 0.6 && ratio < 0.95, "incidence 0.17 reads {ratio:.2} of the band");
        let face_on = earth.haze(1.0, 1.0);
        let grazing = earth.haze(0.05, 1.0);
        assert!(face_on < 0.15 * grazing, "{face_on} vs {grazing}");
        let mut previous = f64::INFINITY;
        for step in 0..=20 {
            let value = earth.haze(f64::from(step) / 20.0, 1.0);
            assert!(value <= previous + 1e-12, "glow must fall as the view turns away");
            previous = value;
        }
    }

    #[test]
    fn the_glow_is_added_in_display_space_and_the_tint_is_measured() {
        let earth = Material::PLANET.with_haze(Some(15.0));
        let glow = earth.haze(0.1, 1.0);
        let surface = [0.4, 0.5, 0.6];
        let plain = earth.pixel(surface, 1.0, 0.0);
        let lit = earth.pixel(surface, 1.0, glow);
        // An add, not a multiply: the same increment on every surface, scaled
        // per channel by the tint.
        for k in 0..3 {
            let added = lit[k] - plain[k];
            let want = HAZE_TINT[k].mul_add(glow, plain[k]) - plain[k];
            assert!((added - want).abs() < 1e-12, "channel {k}: {lit:?} vs {plain:?}");
        }
        // The tint is the mean of the two bodies' own readings: Earth's limb
        // band measured +27.5/+32.8/+40.3 and Mars's +22/+26/+27, each
        // normalized to its own blue channel.
        let readings = [[27.5, 32.8, 40.3], [22.0, 26.0, 27.0]];
        for k in 0..3 {
            let mean = readings.iter().map(|r| r[k] / r[2]).sum::<f64>() / 2.0;
            assert!(
                (HAZE_TINT[k] - mean).abs() < 0.01,
                "channel {k}: shipped {:.3} vs measured mean {mean:.3}",
                HAZE_TINT[k]
            );
        }
        let other = earth.pixel([0.05, 0.05, 0.05], 0.3, glow);
        let plain_other = earth.pixel([0.05, 0.05, 0.05], 0.3, 0.0);
        assert!(
            ((other[1] - plain_other[1]) - (lit[1] - plain[1])).abs() < 1e-12,
            "the glow must not depend on what it lands on"
        );
    }
}
