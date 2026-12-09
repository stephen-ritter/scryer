//! Low-precision sun ephemeris: where the sun is in J2000 at a given
//! sim instant, good enough to light planets (better than ~0.02 deg,
//! matching the accuracy lighting needs — no SPICE, no kernel files).
//!
//! The method is Meeus, *Astronomical Algorithms*, chapter 25 with the
//! truncated series, expressed against the J2000 mean equinox by
//! subtracting general precession in longitude from the sun's true
//! longitude of date. Sim time is seconds-accurate-relative: leap
//! seconds are ignored, which shifts nothing visible.

use crate::math::Vec3;

use crate::scene::Epoch;

/// Astronomical unit [m].
const AU_M: f64 = 149_597_870_700.0;

/// Convert a run epoch and elapsed sim time to Julian days (UT).
#[must_use]
pub fn julian_day(epoch: &Epoch, sim_time_ns: f64) -> f64 {
    // Meeus 7.1 (Gregorian calendar), integer civil date to JD noon
    // anchor; the run clock then advances it by the elapsed nanoseconds.
    let a = (14 - epoch.month) / 12;
    let y = epoch.year + 4800 - a;
    let m = epoch.month + 12 * a - 3;
    let jdn = epoch.day + (153 * m + 2) / 5 + 365 * y + y / 4 - y / 100 + y / 400 - 32045;
    let day_fraction =
        (f64::from(epoch.hours) + f64::from(epoch.minutes) / 60.0 + epoch.seconds / 3600.0) / 24.0;
    f64::from(jdn) - 0.5 + day_fraction + sim_time_ns / 86_400e9
}

/// Sun position in the inertial (J2000 mean equinox) frame [m].
#[must_use]
pub fn position_m(epoch: &Epoch, sim_time_ns: f64) -> Vec3 {
    let jd = julian_day(epoch, sim_time_ns);
    let t = (jd - 2_451_545.0) / 36_525.0;

    // Geometric mean longitude, mean anomaly, eccentricity (Meeus 25.2/3).
    let l0 = (0.000_303_2 * t).mul_add(t, 36_000.769_83f64.mul_add(t, 280.466_46)).to_radians();
    let mean_anom =
        (-0.000_153_7 * t).mul_add(t, 35_999.050_29f64.mul_add(t, 357.529_11)).to_radians();
    let ecc = (-4.203_7e-5f64).mul_add(t, 0.016_708_634);
    // Equation of center (Meeus 25.4, three terms).
    let c1 = (-0.000_014f64).mul_add(t, -0.004_817f64).mul_add(t, 1.914_602);
    let c2 = (-0.000_101f64).mul_add(t, 0.019_993);
    let center = 0.000_289f64.mul_add(
        (3.0 * mean_anom).sin(),
        c2.mul_add((2.0 * mean_anom).sin(), c1 * mean_anom.sin()),
    );
    let center = center.to_radians();
    let true_anom = mean_anom + center;

    // True longitude of date, reduced to J2000 by the general precession
    // in longitude (~1.397 deg/century); obliquity fixed at J2000.
    let lambda = l0 + center - (1.396_971 * t).to_radians();
    let eps = (23.439_291f64).to_radians();
    let radius_au = 1.000_001_018 * (-ecc).mul_add(ecc, 1.0) / ecc.mul_add(true_anom.cos(), 1.0);
    let radius = radius_au * AU_M;

    Vec3::new(
        radius * lambda.cos(),
        radius * eps.cos() * lambda.sin(),
        radius * eps.sin() * lambda.sin(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn epoch(y: i32, mo: i32, d: i32, h: i32) -> Epoch {
        Epoch { year: y, month: mo, day: d, hours: h, minutes: 0, seconds: 0.0 }
    }

    #[test]
    fn julian_day_anchors_are_exact() {
        // J2000.0: 2000-01-01 12:00 UT is JD 2451545.0 by definition.
        let jd = julian_day(&epoch(2000, 1, 1, 12), 0.0);
        assert!((jd - 2_451_545.0).abs() < 1e-9, "{jd}");
        // Modified Julian Day zero: 1858-11-17 00:00 is JD 2400000.5.
        let jd = julian_day(&epoch(1858, 11, 17, 0), 0.0);
        assert!((jd - 2_400_000.5).abs() < 1e-9, "{jd}");
        // A day of sim time advances a Julian day.
        let jd = julian_day(&epoch(2000, 1, 1, 12), 86_400e9);
        assert!((jd - 2_451_546.0).abs() < 1e-9, "{jd}");
    }

    fn unit(v: Vec3) -> Vec3 {
        v.normalized().expect("sun is never at the origin")
    }

    #[test]
    fn equinox_and_solstice_directions() {
        // 2000 vernal equinox (Mar 20, ~07:00 UT): sun at the J2000
        // +x axis: y and z small, x dominant.
        let u = unit(position_m(&epoch(2000, 3, 20, 7), 0.0));
        assert!(u.x > 0.9995 && u.y.abs() < 0.01 && u.z.abs() < 0.01, "{u:?}");
        // June solstice: sun at ecliptic longitude 90 deg: z = sin eps,
        // x near zero.
        let u = unit(position_m(&epoch(2000, 6, 21, 3), 0.0));
        assert!(u.x.abs() < 0.03 && (u.z - 0.3977).abs() < 0.01, "{u:?}");
        // December solstice mirrors it.
        let u = unit(position_m(&epoch(2000, 12, 21, 14), 0.0));
        assert!((u.z + 0.3977).abs() < 0.01, "{u:?}");
    }

    #[test]
    fn distance_stays_within_the_orbit_and_peaks_near_january() {
        let mut far_in_july = 0.0;
        let mut near_in_january = 0.0;
        for month in 1..=12 {
            let r_au = position_m(&epoch(2026, month, 10, 12), 0.0).norm() / AU_M;
            assert!((0.983..=1.017).contains(&r_au), "month {month}: {r_au} AU");
            if month == 7 {
                far_in_july = r_au;
            }
            if month == 1 {
                near_in_january = r_au;
            }
        }
        assert!(near_in_january < far_in_july, "perihelion should precede aphelion");
    }

    #[test]
    fn a_year_later_the_sun_returns_near_itself() {
        // Same calendar date, one year apart: the sun lands within a
        // fraction of a degree (the year is not an integer number of
        // days, hence a few tenth-degrees of drift, not zero).
        let a = unit(position_m(&epoch(2026, 5, 5, 12), 0.0));
        let b = unit(position_m(&epoch(2027, 5, 5, 12), 0.0));
        let cos = a.dot(&b);
        assert!(cos > 0.9999, "angle {}", cos.acos().to_degrees());
    }
}
