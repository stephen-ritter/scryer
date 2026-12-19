//! How much of the sun's disc a point sees past the planets: full sun, penumbra, or umbra.
//!
//! Discs are compared by angular radius as seen from the point, with the flat overlap of two
//! circles; that error is negligible at the sizes involved.

use std::f64::consts::PI;

use scene_core::math::Vec3;

/// Mean solar radius \[m\].
pub const SUN_RADIUS_M: f64 = 6.957e8;

/// Share of the sun's disc visible from `point`: `1` in full sun, `0` in umbra.
///
/// `occluders` are planet centers and radii in the same frame as `point` and `sun`.
#[must_use]
pub fn sunlit_fraction(point: Vec3, sun: Vec3, occluders: &[(Vec3, f64)]) -> f64 {
    let to_sun = sun - point;
    let sun_range = to_sun.norm();
    if sun_range <= SUN_RADIUS_M {
        return 1.0;
    }
    let sun_angle = (SUN_RADIUS_M / sun_range).asin();
    let mut lit = 1.0;
    for &(center, radius) in occluders {
        let to_body = center - point;
        let range = to_body.norm();
        if range <= radius {
            return 0.0;
        }
        if range >= sun_range {
            continue;
        }
        let body_angle = (radius / range).asin();
        let cos_apart = to_sun.dot(&to_body) / (sun_range * range);
        let apart = cos_apart.clamp(-1.0, 1.0).acos();
        lit *= 1.0 - covered_share(sun_angle, body_angle, apart);
    }
    lit
}

/// Share of a disc of radius `sun` covered by a disc of radius `body` whose center is `apart` away.
fn covered_share(sun: f64, body: f64, apart: f64) -> f64 {
    if apart >= sun + body {
        return 0.0;
    }
    if apart <= body - sun {
        return 1.0;
    }
    if apart <= sun - body {
        return (body * body) / (sun * sun);
    }
    let (sun2, body2, apart2) = (sun * sun, body * body, apart * apart);
    let sun_arc = ((apart2 + sun2 - body2) / (2.0 * apart * sun)).acos();
    let body_arc = ((apart2 + body2 - sun2) / (2.0 * apart * body)).acos();
    let kite = ((-apart + sun + body)
        * (apart + sun - body)
        * (apart - sun + body)
        * (apart + sun + body))
        .max(0.0)
        .sqrt();
    let lens = sun2.mul_add(sun_arc, body2.mul_add(body_arc, -0.5 * kite));
    (lens / (PI * sun2)).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    const AU: f64 = 1.495_978_707e11;
    const EARTH: f64 = 6_378_136.6;

    /// A point at `altitude` above Earth, `angle` radians from the anti-sun direction.
    fn orbit_point(altitude: f64, angle: f64) -> Vec3 {
        let r = EARTH + altitude;
        Vec3::new(-r * angle.cos(), r * angle.sin(), 0.0)
    }

    fn fraction_at(point: Vec3) -> f64 {
        sunlit_fraction(point, Vec3::new(AU, 0.0, 0.0), &[(Vec3::ZERO, EARTH)])
    }

    #[test]
    fn the_day_side_is_in_full_sun() {
        let lit = fraction_at(Vec3::new(EARTH + 400e3, 0.0, 0.0));
        assert!((lit - 1.0).abs() < 1e-12, "sunlit fraction on the day side: {lit}");
    }

    #[test]
    fn behind_the_earth_is_umbra() {
        let lit = fraction_at(orbit_point(400e3, 0.0));
        assert!(lit.abs() < 1e-12, "sunlit fraction straight behind Earth: {lit}");
    }

    #[test]
    fn the_shadow_edge_dims_smoothly_through_the_penumbra() {
        // At 400 km the shadow edge sits about 70 degrees off the anti-sun line.
        let samples: Vec<f64> = (0..=400)
            .map(|step| {
                fraction_at(orbit_point(400e3, 0.05f64.mul_add(f64::from(step), 60.0).to_radians()))
            })
            .collect();
        assert!(
            samples.first().is_some_and(|lit| *lit < 1e-12),
            "umbra at 60 degrees: {samples:?}"
        );
        assert!(samples.last().is_some_and(|lit| (*lit - 1.0).abs() < 1e-12), "sun at 80 degrees");
        assert!(
            samples.windows(2).all(|pair| pair[1] >= pair[0] - 1e-12),
            "fraction rises monotonically"
        );
        let partial = samples.iter().filter(|lit| **lit > 0.01 && **lit < 0.99).count();
        assert!(partial >= 3, "the penumbra spans several samples, got {partial}");
    }

    #[test]
    fn a_body_beyond_the_sun_casts_no_shadow() {
        let lit = sunlit_fraction(
            Vec3::ZERO,
            Vec3::new(AU, 0.0, 0.0),
            &[(Vec3::new(2.0 * AU, 0.0, 0.0), 7e7)],
        );
        assert!((lit - 1.0).abs() < 1e-12, "sunlit fraction: {lit}");
    }

    #[test]
    fn a_small_disc_inside_the_sun_takes_its_area_share() {
        let share = covered_share(1.0, 0.5, 0.1);
        assert!((share - 0.25).abs() < 1e-12, "annular share: {share}");
    }

    #[test]
    fn half_overlapping_equal_discs_cover_the_lens_share() {
        // Equal unit discs one radius apart overlap 2*pi/3 - sqrt(3)/2.
        let share = covered_share(1.0, 1.0, 1.0);
        let lens = 2.0 * PI / 3.0 - 3f64.sqrt() / 2.0;
        assert!((share - lens / PI).abs() < 1e-12, "lens share: {share}");
    }
}
