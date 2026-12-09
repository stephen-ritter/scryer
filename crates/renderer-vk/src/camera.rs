//! View and projection matrices: from a Basilisk opnav camera placed in
//! the scene to Vulkan clip space.
//!
//! The Basilisk camera frame (opnav convention) looks along `+z` with `x`
//! right and `y` down. Vulkan view space is the usual right-handed frame
//! looking along `-z` with `y` up, so the view matrix carries a
//! `diag(1, -1, -1)` axis flip after the inertial-to-camera rotation.
//! Projection maps to Vulkan's `[0, 1]` depth range and lets `y_clip`
//! inherit the flip, placing world-up at NDC `y = -1`, the top scanline.

use scene_core::math::{Mat3, Vec3};

/// A 4x4 matrix in column-major order, ready for a shader `mat4`
/// (`m * vec4`): `m[column][row]`.
pub type Mat4 = [[f32; 4]; 4];

/// World-to-view transform for a Basilisk opnav camera: `c_cn` rotates
/// inertial coordinates into the camera frame (`v_C = C_CN v_N`), `r_cn`
/// is the camera origin in inertial coordinates.
#[must_use]
#[expect(
    clippy::similar_names,
    reason = "c_cn / r_cn are the Basilisk convention names for attitude and origin"
)]
pub fn view(c_cn: &Mat3, r_cn: &Vec3) -> Mat4 {
    // Rotation to Vulkan view space: x right, y up, z backward.
    let mut r = [[0.0f32; 3]; 3];
    for (i, row) in r.iter_mut().enumerate() {
        let flip = if i == 0 { 1.0 } else { -1.0 };
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = flip * c_cn.0[i][j] as f32;
        }
    }
    let rcn = [r_cn.x as f32, r_cn.y as f32, r_cn.z as f32];
    let t = r.each_ref().map(|row| -dot3(row, &rcn));
    [
        [r[0][0], r[1][0], r[2][0], 0.0],
        [r[0][1], r[1][1], r[2][1], 0.0],
        [r[0][2], r[1][2], r[2][2], 0.0],
        [t[0], t[1], t[2], 1.0],
    ]
}

/// View rotation for a scene drawn **rebased at the camera**: the same
/// axes as [`view`], with the camera at the origin.
///
/// Scryer draws rebased because shader coordinates are `f32`: at
/// 25,000 km a float resolves about 2 m, which a planet never notices
/// and a 3 m spacecraft cannot survive. Every position handed to the
/// renderer — [`crate::PlanetInstance::model`] translations, mesh
/// vertices — is therefore measured from the camera, not from the
/// inertial origin. Build them with
/// [`model_matrix_rebased`](crate::model_matrix_rebased).
#[must_use]
pub fn view_rebased(c_cn: &Mat3) -> Mat4 {
    view(c_cn, &Vec3::ZERO)
}

/// Three-dimensional dot product.
fn dot3(a: &[f32; 3], b: &[f32; 3]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Perspective projection for a vertical field of view `fov_y_rad`
/// (edge-to-edge), `aspect` ratio, and depth planes `near`/`far`, mapped
/// to Vulkan's `[0, 1]` window depth.
///
/// The negative `y` scale is deliberate: Vulkan NDC has `y` pointing
/// down, so with the view space's `y` up, world-up lands on the top
/// scanline without a separate flip anywhere else.
#[must_use]
pub fn perspective(fov_y_rad: f64, aspect: f64, near: f64, far: f64) -> Mat4 {
    let s = 1.0 / (fov_y_rad / 2.0).tan();
    let a = far / (near - far);
    let b = far * near / (near - far);
    [
        [(s / aspect) as f32, 0.0, 0.0, 0.0],
        [0.0, (-s) as f32, 0.0, 0.0],
        [0.0, 0.0, a as f32, -1.0],
        [0.0, 0.0, b as f32, 0.0],
    ]
}

/// Apply a column-major matrix to a column vector (test and CPU helper).
#[must_use]
pub fn apply(m: &Mat4, v: [f64; 4]) -> [f64; 4] {
    let mut out = [0.0f64; 4];
    for (o, row) in out.iter_mut().enumerate() {
        *row = (0..4).map(|c| f64::from(m[c][o]) * v[c]).sum();
    }
    out
}

/// Full camera transform of a point: view, then projection, then the
/// perspective divide. Returns NDC `(x, y, z)`.
#[must_use]
pub fn project(view: &Mat4, proj: &Mat4, p: [f64; 3]) -> [f64; 3] {
    let clip = apply(proj, apply(view, [p[0], p[1], p[2], 1.0]));
    [clip[0] / clip[3], clip[1] / clip[3], clip[2] / clip[3]]
}

#[cfg(test)]
mod tests {
    use super::*;
    use scene_core::camera::WorldPose;
    use scene_core::math::mrp_to_dcm;

    const NEAR: f64 = 0.1;
    const FAR: f64 = 100.0;

    fn rest_pose() -> WorldPose {
        WorldPose { c_cn: mrp_to_dcm(&Vec3::ZERO), r_cn: Vec3::ZERO }
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-4
    }

    #[test]
    fn view_flips_camera_axes_into_view_space() {
        let pose = rest_pose();
        let v = view(&pose.c_cn, &pose.r_cn);
        // Boresight (+z) becomes view-space -z.
        let p = apply(&v, [0.0, 0.0, 5.0, 1.0]);
        assert!(close(p[0], 0.0) && close(p[1], 0.0) && close(p[2], -5.0), "{p:?}");
        // Camera down (+y) becomes view-space -y (down stays down).
        let p = apply(&v, [0.0, 3.0, 0.0, 1.0]);
        assert!(close(p[1], -3.0), "{p:?}");
        // Right stays right.
        let p = apply(&v, [2.0, 0.0, 0.0, 1.0]);
        assert!(close(p[0], 2.0), "{p:?}");
    }

    #[test]
    fn view_translates_by_minus_camera_origin() {
        let pose = WorldPose { c_cn: mrp_to_dcm(&Vec3::ZERO), r_cn: Vec3::new(1.0, 2.0, 10.0) };
        let v = view(&pose.c_cn, &pose.r_cn);
        // The camera's own origin maps to the view-space origin.
        let p = apply(&v, [1.0, 2.0, 10.0, 1.0]);
        assert!(close(p[0], 0.0) && close(p[1], 0.0) && close(p[2], 0.0), "{p:?}");
    }

    #[test]
    fn boresight_project_to_ndc_center_inside_depth() {
        let pose = rest_pose();
        let (v, p) =
            (view(&pose.c_cn, &pose.r_cn), perspective(60f64.to_radians(), 16.0 / 9.0, NEAR, FAR));
        let ndc = project(&v, &p, [0.0, 0.0, 10.0]);
        assert!(close(ndc[0], 0.0) && close(ndc[1], 0.0), "off-center: {ndc:?}");
        // d = 10 between (0.1, 100): depth strictly inside (0, 1).
        assert!(ndc[2] > 0.0 && ndc[2] < 1.0, "{ndc:?}");
    }

    #[test]
    fn depth_planes_map_to_zero_and_one() {
        let pose = rest_pose();
        let (v, p) =
            (view(&pose.c_cn, &pose.r_cn), perspective(60f64.to_radians(), 1.0, NEAR, FAR));
        let ndc = project(&v, &p, [0.0, 0.0, NEAR]);
        assert!(close(ndc[2], 0.0), "near: {ndc:?}");
        let ndc = project(&v, &p, [0.0, 0.0, FAR]);
        assert!(close(ndc[2], 1.0), "far: {ndc:?}");
        // Monotonic in between.
        let mid1 = project(&v, &p, [0.0, 0.0, 1.0])[2];
        let mid2 = project(&v, &p, [0.0, 0.0, 10.0])[2];
        assert!(mid1 > 0.0 && mid1 < mid2 && mid2 < 1.0, "{mid1} {mid2}");
    }

    #[test]
    fn frustum_edges_land_on_ndc_bounds() {
        let fov = 60f64.to_radians();
        let aspect = 16.0 / 9.0;
        let pose = rest_pose();
        let (v, p) = (view(&pose.c_cn, &pose.r_cn), perspective(fov, aspect, NEAR, FAR));
        let d = 5.0;
        let half = d * (fov / 2.0).tan();
        // Top of the frame is camera -y (up), and must land at NDC y = -1,
        // which is the top scanline in Vulkan.
        let ndc = project(&v, &p, [0.0, -half, d]);
        assert!(close(ndc[1], -1.0), "top edge: {ndc:?}");
        // Bottom (+y) to +1.
        let ndc = project(&v, &p, [0.0, half, d]);
        assert!(close(ndc[1], 1.0), "bottom edge: {ndc:?}");
        // Right edge (+x, widened by the aspect).
        let ndc = project(&v, &p, [half * aspect, 0.0, d]);
        assert!(close(ndc[0], 1.0), "right edge: {ndc:?}");
    }

    #[test]
    fn rotated_camera_follows_its_boresight() {
        // 90 deg rotation about +y: sigma = (0, tan(45 deg), 0)... in MRP:
        // sigma = e * tan(theta/4) = (0, tan(22.5 deg), 0).
        let sigma = Vec3::new(0.0, std::f64::consts::FRAC_PI_8.tan(), 0.0);
        let pose = WorldPose { c_cn: mrp_to_dcm(&sigma), r_cn: Vec3::ZERO };
        let (v, p) =
            (view(&pose.c_cn, &pose.r_cn), perspective(60f64.to_radians(), 1.0, NEAR, FAR));
        // The camera looks along its own +z; in N that is C_NC * (0,0,1).
        // A far point on that ray projects to the NDC center.
        let c_nc = scene_core::math::mat_transpose(&pose.c_cn);
        let d = c_nc.mul_vec(&Vec3::new(0.0, 0.0, 10.0));
        let ndc = project(&v, &p, [d.x, d.y, d.z]);
        assert!(
            close(ndc[0], 0.0) && close(ndc[1], 0.0) && ndc[2] > 0.0 && ndc[2] < 1.0,
            "{ndc:?}"
        );
    }
}
