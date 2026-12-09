//! Geometry and attitude math in Basilisk's frame: right-handed, SI units,
//! inertial axes throughout. No Unity conversions; the renderer maps into
//! NDC on its own.
//!
//! Attitudes are Modified Rodrigues Parameters (`sigma`), matching Basilisk
//! message payloads. Quaternion order is `(x, y, z, w)`, and a quaternion
//! carries exactly the same meaning as the Basilisk DCM derived from it:
//! `sigma_BN` (frame B relative to frame N) yields `C_BN` with
//! `v_B = C_BN * v_N`. Components are transformed between frames; this is
//! the passive convention Basilisk and Vizard use throughout.

use std::ops::{Add, Mul, Neg, Sub};

/// A 3-dimensional vector in SI units (or dimensionless direction cosine
/// components), `f64` precision to match Basilisk message payloads.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    /// First component.
    pub x: f64,
    /// Second component.
    pub y: f64,
    /// Third component.
    pub z: f64,
}

impl Vec3 {
    /// Construct a vector.
    #[must_use]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    /// The zero vector.
    pub const ZERO: Self = Self::new(0.0, 0.0, 0.0);

    /// Euclidean norm.
    #[must_use]
    pub fn norm(&self) -> f64 {
        self.z.mul_add(self.z, self.y.mul_add(self.y, self.x * self.x)).sqrt()
    }

    /// Dot product.
    #[must_use]
    pub fn dot(&self, other: &Self) -> f64 {
        self.z.mul_add(other.z, self.y.mul_add(other.y, self.x * other.x))
    }

    /// Cross product (right-handed).
    #[must_use]
    pub fn cross(&self, other: &Self) -> Self {
        Self::new(
            self.z.mul_add(-other.y, self.y * other.z),
            self.x.mul_add(-other.z, self.z * other.x),
            self.y.mul_add(-other.x, self.x * other.y),
        )
    }

    /// A unit copy of this vector; returns `None` for near-zero vectors.
    #[must_use]
    pub fn normalized(&self) -> Option<Self> {
        let n = self.norm();
        if n < f64::EPSILON {
            None
        } else {
            Some(Self::new(self.x / n, self.y / n, self.z / n))
        }
    }

    /// Build from a slice of exactly three doubles (wire payloads). Returns
    /// `None` for any other length.
    #[must_use]
    pub fn from_slice(values: &[f64]) -> Option<Self> {
        if values.len() == 3 {
            Some(Self::new(values[0], values[1], values[2]))
        } else {
            None
        }
    }
}

impl Add for Vec3 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}

impl Sub for Vec3 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}

impl Neg for Vec3 {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

impl Mul<f64> for Vec3 {
    type Output = Self;
    fn mul(self, rhs: f64) -> Self {
        Self::new(self.x * rhs, self.y * rhs, self.z * rhs)
    }
}

/// A 3x3 matrix, row-major.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Mat3(pub [[f64; 3]; 3]);

impl Mat3 {
    /// The identity matrix.
    pub const IDENTITY: Self = Self([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);

    /// Matrix-vector product.
    #[must_use]
    pub fn mul_vec(&self, v: &Vec3) -> Vec3 {
        Vec3::new(
            self.0[0][2].mul_add(v.z, self.0[0][1].mul_add(v.y, self.0[0][0] * v.x)),
            self.0[1][2].mul_add(v.z, self.0[1][1].mul_add(v.y, self.0[1][0] * v.x)),
            self.0[2][2].mul_add(v.z, self.0[2][1].mul_add(v.y, self.0[2][0] * v.x)),
        )
    }

    /// Transpose.
    #[must_use]
    pub const fn transpose(&self) -> Self {
        let m = self.0;
        Self([
            [m[0][0], m[1][0], m[2][0]],
            [m[0][1], m[1][1], m[2][1]],
            [m[0][2], m[1][2], m[2][2]],
        ])
    }

    /// Build from a slice of nine doubles in row-major order (wire payloads
    /// carrying a DCM). Returns `None` for any other length.
    #[must_use]
    pub fn from_slice(values: &[f64]) -> Option<Self> {
        if values.len() != 9 {
            return None;
        }
        Some(Self([
            [values[0], values[1], values[2]],
            [values[3], values[4], values[5]],
            [values[6], values[7], values[8]],
        ]))
    }
}

/// A right-handed quaternion `(x, y, z, w)` (scalar last).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quat {
    /// Vector part.
    pub xyz: Vec3,
    /// Scalar part.
    pub w: f64,
}

impl Default for Quat {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Quat {
    /// The identity rotation.
    pub const IDENTITY: Self = Self { xyz: Vec3::ZERO, w: 1.0 };

    /// Hamilton product `self * other`.
    #[must_use]
    pub fn mul(&self, other: &Self) -> Self {
        let a = self.xyz;
        let b = other.xyz;
        Self { xyz: a.cross(&b) + b * self.w + a * other.w, w: self.w.mul_add(other.w, -a.dot(&b)) }
    }

    /// Transform vector components `v_N` into the frame this quaternion
    /// orients relative to `N` (the Basilisk `C_BN * v_N` product).
    #[must_use]
    pub fn rotate(&self, v: &Vec3) -> Vec3 {
        // q* v q in expanded form: the passive counterpart of `q v q*`.
        let c = self.xyz.cross(v);
        *v + self.xyz.cross(&c) * 2.0 - c * (2.0 * self.w)
    }

    /// The DCM this quaternion denotes, under the Basilisk passive
    /// convention: `to_dcm()` maps `N` components to `B` components.
    #[must_use]
    pub fn to_dcm(&self) -> Mat3 {
        let x = self.xyz.x;
        let y = self.xyz.y;
        let z = self.xyz.z;
        let w = self.w;
        // Transpose of the active rotation matrix; agrees with MRP2C for
        // the MRP that produced this quaternion.
        Mat3([
            [
                2.0f64.mul_add(-z.mul_add(z, y * y), 1.0),
                2.0 * w.mul_add(z, x * y),
                2.0 * w.mul_add(-y, x * z),
            ],
            [
                2.0 * w.mul_add(-z, x * y),
                2.0f64.mul_add(-z.mul_add(z, x * x), 1.0),
                2.0 * w.mul_add(x, y * z),
            ],
            [
                2.0 * w.mul_add(y, x * z),
                2.0 * w.mul_add(-x, y * z),
                2.0f64.mul_add(-y.mul_add(y, x * x), 1.0),
            ],
        ])
    }

    /// Build from nine row-major DCM entries by first converting through the
    /// closest orthonormal interpretation. Use [`quat_from_dcm`] for the
    /// guarded conversion.
    pub fn from_dcm(dcm: &Mat3) -> Self {
        quat_from_dcm(dcm)
    }
}

/// Modified Rodrigues Parameters to direction cosine matrix, matching
/// Basilisk's `MRP2C`.
///
/// A `sigma` of frame B relative to frame A yields the A-to-B DCM. At
/// `|sigma| > 1` the shadow set is used implicitly, so the full rotation
/// range is covered.
#[must_use]
pub fn mrp_to_dcm(sigma: &Vec3) -> Mat3 {
    let s2 = sigma.dot(sigma);
    // Shadow-side equivalence keeps the denominator well-behaved: at s2 = 1
    // either set describes the same rotation.
    let one_plus = 1.0 + s2;
    let m = Mat3::IDENTITY;
    // C = I + 4/(1+s2)^2 * ( [s]x^2 - (1-s2)[s]x ) with [s]x the skew matrix.
    let sx = Mat3([[0.0, -sigma.z, sigma.y], [sigma.z, 0.0, -sigma.x], [-sigma.y, sigma.x, 0.0]]);
    let sx2 = mat_mul(&sx, &sx);
    let factor = 4.0 / (one_plus * one_plus);
    // C = I + 4/(1+s2)^2 * ( 2*S^2 - (1 - s2)*S ), the Schaub-Junkins form
    // of MRP2C (S the skew matrix of sigma, S v = sigma x v).
    let skew_term = mat_scale(&sx, 1.0 - s2);
    let result = mat_add(&mat_scale(&sx2, 2.0), &mat_scale(&skew_term, -1.0));
    mat_add(&m, &mat_scale(&result, factor))
}

/// Modified Rodrigues Parameters to a unit quaternion representing the same
/// rotation as [`mrp_to_dcm`].
#[must_use]
pub fn mrp_to_quat(sigma: &Vec3) -> Quat {
    let s2 = sigma.dot(sigma);
    // Use the shorter equivalent set when |sigma| > 1 so the quaternion
    // stays in the w >= 0 hemisphere; the rotation is identical.
    let s = if s2 > 1.0 { *sigma * (-1.0 / s2) } else { *sigma };
    let s2 = s.dot(&s);
    let d = 1.0 + s2;
    Quat { xyz: s * (2.0 / d), w: (1.0 - s2) / d }
}

/// Direction cosine matrix to unit quaternion, robust for all rotations.
///
/// The matrix follows the Basilisk passive convention (`v_B = C * v_N`);
/// the returned quaternion denotes the same transform, so
/// `quat_from_dcm(m).to_dcm()` round-trips `m`.
#[must_use]
pub fn quat_from_dcm(m: &Mat3) -> Quat {
    // The extraction formulas solve for the active matrix; the passive
    // matrix is its transpose.
    let a = m.transpose().0;
    let trace = a[0][0] + a[1][1] + a[2][2];
    if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0; // s = 4*w
        Quat {
            xyz: Vec3::new(
                (a[2][1] - a[1][2]) / s,
                (a[0][2] - a[2][0]) / s,
                (a[1][0] - a[0][1]) / s,
            ),
            w: 0.25 * s,
        }
    } else if a[0][0] > a[1][1] && a[0][0] > a[2][2] {
        let s = (1.0 + a[0][0] - a[1][1] - a[2][2]).sqrt() * 2.0; // s = 4*x
        Quat {
            xyz: Vec3::new(0.25 * s, (a[0][1] + a[1][0]) / s, (a[0][2] + a[2][0]) / s),
            w: (a[2][1] - a[1][2]) / s,
        }
    } else if a[1][1] > a[2][2] {
        let s = (1.0 + a[1][1] - a[0][0] - a[2][2]).sqrt() * 2.0; // s = 4*y
        Quat {
            xyz: Vec3::new((a[0][1] + a[1][0]) / s, 0.25 * s, (a[1][2] + a[2][1]) / s),
            w: (a[0][2] - a[2][0]) / s,
        }
    } else {
        let s = (1.0 + a[2][2] - a[0][0] - a[1][1]).sqrt() * 2.0; // s = 4*z
        Quat {
            xyz: Vec3::new((a[0][2] + a[2][0]) / s, (a[1][2] + a[2][1]) / s, 0.25 * s),
            w: (a[1][0] - a[0][1]) / s,
        }
    }
}

/// Unit quaternion to Modified Rodrigues Parameters, returning the short
/// set (`|sigma| <= 1`) for the same rotation.
#[must_use]
pub fn quat_to_mrp(q: &Quat) -> Vec3 {
    // (q, -q) are the same rotation; pick the hemisphere with w >= 0 so the
    // plain projection lands in the short set.
    let (v, w) = if q.w < 0.0 { (q.xyz * -1.0, -q.w) } else { (q.xyz, q.w) };
    v * (1.0 / (1.0 + w))
}

/// Compose two MRPs the way Basilisk's `addMRP` does: the result describes
/// the same rotation as the DCM product `C(b) * C(a)` (verified against
/// Basilisk: `C(addMRP(a, b)) == C(b) @ C(a)`).
#[must_use]
pub fn mrp_compose(a: &Vec3, b: &Vec3) -> Vec3 {
    // Under the passive convention, C(a*b) = C(b)*C(a) corresponds to the
    // Hamilton product q_a (x) q_b.
    quat_to_mrp(&mrp_to_quat(a).mul(&mrp_to_quat(b)))
}

/// Matrix product `a * b`.
#[must_use]
pub fn mat_mul(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut out = [[0.0f64; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = (0..3).map(|k| a.0[i][k] * b.0[k][j]).sum();
        }
    }
    Mat3(out)
}

/// Matrix transpose. For a passive DCM `C_BN`, this is the inverse `C_NB`.
#[must_use]
pub fn mat_transpose(a: &Mat3) -> Mat3 {
    let mut out = [[0.0f64; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = a.0[j][i];
        }
    }
    Mat3(out)
}

/// Elementwise matrix sum.
#[must_use]
pub fn mat_add(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut out = [[0.0f64; 3]; 3];
    for ((orow, arow), brow) in out.iter_mut().zip(&a.0).zip(&b.0) {
        for ((oc, ac), bc) in orow.iter_mut().zip(arow).zip(brow) {
            *oc = ac + bc;
        }
    }
    Mat3(out)
}

/// Scalar multiple of a matrix.
#[must_use]
pub fn mat_scale(a: &Mat3, s: f64) -> Mat3 {
    let mut out = [[0.0f64; 3]; 3];
    for (orow, arow) in out.iter_mut().zip(&a.0) {
        for (oc, ac) in orow.iter_mut().zip(arow) {
            *oc = ac * s;
        }
    }
    Mat3(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(a: f64, b: f64, msg: &str) {
        assert!((a - b).abs() < 1e-12, "{msg}: {a} vs {b}");
    }

    fn assert_dcm(m: &Mat3, expected: [[f64; 3]; 3], msg: &str) {
        for (i, (mrow, erow)) in m.0.iter().zip(expected).enumerate() {
            for (j, (mc, ec)) in mrow.iter().zip(erow).enumerate() {
                assert_close(*mc, ec, &format!("{msg} [{i}][{j}]"));
            }
        }
    }

    // Golden C matrices produced by Basilisk's RigidBodyKinematics.MRP2C
    // (bsk 2.13.0b0), pinned here so the port can never drift.
    #[test]
    fn mrp_to_dcm_matches_basilisk() {
        let cases: [([f64; 3], [[f64; 3]; 3]); 4] = [
            (
                [0.1, 0.2, 0.3],
                [
                    [0.199_753_770_390_889_37, 0.917_205_293_936_595_8, -0.344_721_452_754_693_74],
                    [-0.670_975_684_826_100_1, 0.384_425_977_223_761_04, 0.634_041_243_459_526],
                    [0.714_065_866_420_436_9, 0.104_647_583_871_960_55, 0.692_212_988_611_880_3],
                ],
            ),
            ([1.0, 0.0, 0.0], [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]),
            (
                [-0.577_350_269_189_625_8, 0.577_350_269_189_625_8, -0.577_350_269_189_625_8],
                [
                    [-0.333_333_333_333_333_15, -0.666_666_666_666_666_9, 0.666_666_666_666_666_9],
                    [-0.666_666_666_666_666_9, -0.333_333_333_333_333_15, -0.666_666_666_666_666_9],
                    [0.666_666_666_666_666_9, -0.666_666_666_666_666_9, -0.333_333_333_333_333_15],
                ],
            ),
            (
                [2.0, -1.0, 0.5],
                [[0.744, -0.627_2, -0.230_4], [-0.192, 0.129_6, -0.972_8], [0.64, 0.768, -0.024]],
            ),
        ];
        for (sigma, expected) in cases {
            let m = mrp_to_dcm(&Vec3::new(sigma[0], sigma[1], sigma[2]));
            assert_dcm(&m, expected, &format!("sigma={sigma:?}"));
        }
    }

    #[test]
    fn mrp_quat_and_dcm_agree() {
        for sigma in [
            Vec3::ZERO,
            Vec3::new(0.1, 0.2, 0.3),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(2.0, -1.0, 0.5),
            Vec3::new(-0.3, 0.9, -0.7),
        ] {
            let from_quat = mrp_to_quat(&sigma).to_dcm();
            let direct = mrp_to_dcm(&sigma);
            for i in 0..3 {
                for j in 0..3 {
                    assert_close(
                        from_quat.0[i][j],
                        direct.0[i][j],
                        &format!("quat vs dcm at [{i}][{j}] for {sigma:?}"),
                    );
                }
            }
        }
    }

    #[test]
    fn dcm_quat_round_trip() {
        for sigma in [
            Vec3::ZERO,
            Vec3::new(0.1, 0.2, 0.3),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(2.0, -1.0, 0.5),
            Vec3::new(-0.577_350_269_189_625_8, 0.577_350_269_189_625_8, -0.577_350_269_189_625_8),
        ] {
            let dcm = mrp_to_dcm(&sigma);
            let back = quat_from_dcm(&dcm).to_dcm();
            for i in 0..3 {
                for j in 0..3 {
                    assert_close(
                        back.0[i][j],
                        dcm.0[i][j],
                        &format!("round trip [{i}][{j}] for {sigma:?}"),
                    );
                }
            }
        }
    }

    #[test]
    fn quat_rotate_matches_dcm() {
        let sigma = Vec3::new(0.1, 0.2, 0.3);
        let v = Vec3::new(1.0, 2.0, 3.0);
        let rotated = mrp_to_quat(&sigma).rotate(&v);
        let expected = mrp_to_dcm(&sigma).mul_vec(&v);
        assert_close(rotated.x, expected.x, "rotate x");
        assert_close(rotated.y, expected.y, "rotate y");
        assert_close(rotated.z, expected.z, "rotate z");
    }

    #[test]
    fn quat_product_matches_dcm_product() {
        let a = mrp_to_quat(&Vec3::new(0.4, -0.1, 0.2));
        let b = mrp_to_quat(&Vec3::new(-0.3, 0.6, 0.1));
        let composed = a.mul(&b);
        let expected = mat_mul(
            &mrp_to_dcm(&Vec3::new(-0.3, 0.6, 0.1)),
            &mrp_to_dcm(&Vec3::new(0.4, -0.1, 0.2)),
        );
        let got = composed.to_dcm();
        for i in 0..3 {
            for j in 0..3 {
                assert_close(got.0[i][j], expected.0[i][j], &format!("product [{i}][{j}]"));
            }
        }
    }

    #[test]
    fn payload_slices_validate_length() {
        assert!(Vec3::from_slice(&[1.0, 2.0]).is_none());
        assert!(Mat3::from_slice(&[0.0; 6]).is_none());
        assert!(Mat3::from_slice(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]).is_some());
    }

    // Golden value produced by Basilisk's RigidBodyKinematics.addMRP
    // (bsk 2.13.0b0): the same composition vizInterface.cpp performs to
    // place instrument cameras.
    #[test]
    fn mrp_compose_matches_basilisk_add_mrp() {
        let a = Vec3::new(0.1, 0.2, 0.3);
        let cuc = Vec3::new(1.0 / 3.0, 1.0 / 3.0, -1.0 / 3.0);
        let got = mrp_compose(&a, &cuc);
        assert_close(got.x, 0.019_108_280_254_777_05, "compose x");
        assert_close(got.y, 0.656_050_955_414_012_7, "compose y");
        assert_close(got.z, -0.146_496_815_286_624_12, "compose z");
    }

    #[test]
    fn mrp_compose_matches_dcm_product_order() {
        // addMRP(a, b) yields the rotation C(b) * C(a), verified against
        // Basilisk; scryer's mrp_compose must agree with both.
        let a = Vec3::new(0.1, -0.2, 0.05);
        let b = Vec3::new(0.0, 0.3, 0.1);
        let got = mrp_to_quat(&mrp_compose(&a, &b)).to_dcm();
        let expected = mat_mul(&mrp_to_dcm(&b), &mrp_to_dcm(&a));
        for i in 0..3 {
            for j in 0..3 {
                assert_close(got.0[i][j], expected.0[i][j], &format!("compose [{i}][{j}]"));
            }
        }
    }

    #[test]
    fn mrp_compose_recovers_inverse_leg() {
        // Composing then undoing the second leg returns the first rotation.
        let a = Vec3::new(0.1, 0.2, 0.3);
        let cuc = Vec3::new(1.0 / 3.0, 1.0 / 3.0, -1.0 / 3.0);
        let composed = mrp_compose(&a, &cuc);
        let back = mrp_compose(&composed, &Vec3::new(-cuc.x, -cuc.y, -cuc.z));
        let got = mrp_to_quat(&back).to_dcm();
        let expected = mrp_to_dcm(&a);
        for i in 0..3 {
            for j in 0..3 {
                assert_close(got.0[i][j], expected.0[i][j], &format!("recover [{i}][{j}]"));
            }
        }
    }
}
