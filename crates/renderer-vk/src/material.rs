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

use std::fmt;

/// Linear-light floor every face gets, whatever it points at.
///
/// Also the ambient of [`Material::PLANET`], which is where the value came
/// from before any of this was measured.
pub const AMBIENT: f64 = 0.05;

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
}

impl fmt::Debug for Material {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Material(ambient {:.3}, intensity {:.2}, {})",
            self.ambient,
            self.intensity,
            if self.linear_lighting { "linear + sRGB" } else { "raw multiply" }
        )
    }
}

impl Material {
    /// Vizard's planet surface: `albedo * (0.05 + dot)` with no transfer
    /// between, which is what both renderers' Earth disks measure.
    pub const PLANET: Self = Self { ambient: AMBIENT, intensity: 1.0, linear_lighting: false };

    /// Vizard's model material: Unity standard, ambient 0.097 and sun 1.35
    /// in linear light, sRGB out. Fit to the probe sphere's curve — see the
    /// module header — where the raw multiply leaves a craft near black.
    pub const CRAFT: Self = Self { ambient: 0.097, intensity: 1.35, linear_lighting: true };

    /// Shade factor at a surface with lambert `cos = max(dot(n, sun), 0)`.
    #[must_use]
    pub fn shade(&self, lambert: f64) -> f64 {
        self.intensity.mul_add(lambert.max(0.0), self.ambient)
    }

    /// The pixel a surface of `albedo` (bytes over 255) reads under a
    /// `shade` factor — the CPU twin of the shader's last two lines.
    ///
    /// The linear-light path decodes the map, lights it, and encodes the
    /// result, which is exactly the round trip a Unity material makes; the
    /// raw path multiplies bytes, which is what a planet's does.
    #[must_use]
    pub fn pixel(&self, albedo: [f64; 3], shade: f64) -> [f64; 3] {
        if self.linear_lighting {
            albedo.map(|byte| linear_to_srgb(srgb_to_linear(byte) * shade))
        } else {
            albedo.map(|byte| byte * shade)
        }
    }

    /// Uniform words: ambient, intensity, the linear-lighting flag, and a
    /// spare, matching `ObjParams::material` in `planet.wgsl`.
    #[must_use]
    pub fn param_words(&self) -> [f32; 4] {
        [self.ambient as f32, self.intensity as f32, f32::from(self.linear_lighting), 0.0]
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
