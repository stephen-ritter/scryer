//! How a lit mesh turns albedo and a sun direction into a pixel.
//!
//! One pipeline draws planets and spacecraft with two lighting models. A planet's
//! map is multiplied directly in its own encoded space,
//! `albedo * (AMBIENT + max(dot(n, sun), 0))`. A model is lit in linear light and
//! re-encoded for display, with an ambient floor of 0.097 and a sun gain of 1.35;
//! without that second model a white surface broadside to the sun reads 13/255
//! instead of 88, and a craft edge-on to the sun reads charcoal.
//!
//! Planets may add grazing glow at the limb. Three properties define it:
//! it depends on the view rather than the sun's phase, it needs daylight, and it
//! belongs only to bodies with air - an airless body adds nothing. It is
//! composited inside the silhouette, not around it, so a rim sprite would be
//! wrong however bright its edge. `crates/scryer/tests/frame_checks.rs` measures
//! the band annulus by annulus against the geometry.

use std::fmt;

/// Linear-light floor every face gets, whatever it points at: the ambient of
/// [`Material::PLANET`].
pub const AMBIENT: f64 = 0.05;

/// Display levels of grazing glow per unit of the body table's atmosphere
/// `strength`.
pub const HAZE_GAIN: f64 = 2.92;

/// Scale of the glow's fall-off in the grazing cosine: `exp(-dot(n, view) / HAZE_WIDTH)`.
pub const HAZE_WIDTH: f64 = 0.36;

/// Colour of the glow, in `0..=1` map units and relative to itself: a pale
/// blue, from the limb band's channel ratios on Earth and Mars, which agree once
/// each body's own map offset is removed.
pub const HAZE_TINT: [f64; 3] = [0.75, 0.89, 1.0];

/// Daylight switch on the sun's incidence: closed at or below the first value,
/// open at or above the second.
///
/// At grazing view the band is 0 levels below incidence 0.05, about three
/// quarters of full value by 0.17, and flat from 0.36 on.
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
    /// Planet surface: `albedo * (0.05 + dot)` in the map's own space, with no
    /// grazing glow until [`Material::with_haze`] adds one.
    pub const PLANET: Self =
        Self { ambient: AMBIENT, intensity: 1.0, linear_lighting: false, haze: 0.0 };

    /// Model material: ambient 0.097 and sun gain 1.35 in linear light, sRGB
    /// out. The raw multiply leaves a craft near black; see the module header.
    pub const CRAFT: Self =
        Self { ambient: 0.097, intensity: 1.35, linear_lighting: true, haze: 0.0 };

    /// [`Self::PLANET`] with a body's share of grazing glow.
    #[must_use]
    pub fn with_haze(self, strength: Option<f64>) -> Self {
        Self { haze: strength.map_or(0.0, |s| s * HAZE_GAIN / 255.0), ..self }
    }

    /// Grazing glow at a surface whose normal faces the camera with cosine
    /// `cos_view`, under a sun at cosine `cos_sun`, in `0..=1` map units.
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
    ///
    /// Emitted into the uniform so the shader cannot drift from these numbers.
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

    /// The measured band, annulus by annulus: `mu` against luma the reference
    /// holds above scryer's, at sun phases 0, 34 and 80 deg.
    const MEASURED_EARTH: [(f64, [f64; 3]); 4] = [
        (0.90, [2.9, 1.7, 1.6]),
        (0.52, [10.4, 10.4, 8.5]),
        (0.22, [22.2, 23.9, 19.7]),
        (0.11, [35.1, 36.4, 30.9]),
    ];

    /// Earth's grazing glow as `Material::haze` predicts it against the measured
    /// band, in display levels.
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
        // The dictionary's strength is the only difference between bodies:
        // Mars at 10 is two thirds of Earth at 15.
        let ratio = Material::PLANET.with_haze(Some(10.0)).haze(0.11, 1.0)
            / Material::PLANET.with_haze(Some(15.0)).haze(0.11, 1.0);
        assert!((ratio - 10.0 / 15.0).abs() < 1e-12, "{ratio}");
    }

    #[test]
    fn the_glow_needs_daylight_and_grows_toward_the_limb() {
        let earth = Material::PLANET.with_haze(Some(15.0));
        // The night limb reads the same as no glow at all: the switch is shut.
        let night = earth.haze(0.0, -0.05);
        assert!(night.abs() < 1e-15, "just behind the terminator: {night}");
        assert!(earth.haze(0.0, 0.4) > 0.99 * earth.haze(0.0, 1.0));
        assert!(earth.haze(0.0, 0.0) < 0.4 * earth.haze(0.0, 0.4));
        // Twilight at grazing view: 0 just past the terminator, three quarters
        // of the band by incidence 0.17.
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
        // The tint is the mean of Earth's and Mars's limb-band channel ratios,
        // each normalized to its own blue channel.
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
