//! Instrument camera geometry: the decoded `CameraConfig` and the view
//! frustum it implies.
//!
//! The C++ producer (`vizInterface.cpp`, `updateSimMsgCameraConfig`) sends
//! per-camera settings pre-adapted for Unity: the field of view in degrees,
//! and instead of the module's `sigma_CB` a composed MRP
//! `addMRP(sigma_CB, sigma_CuC)` with `sigma_CuC = <1/3, 1/3, -1/3>` that
//! re-expresses the opnav camera frame in Unity's camera axes. scryer
//! undoes that composition at decode time and keeps the physical Basilisk
//! camera frame: `z` along the boresight, `x` horizontal, `y` vertical
//! (down).

use viz_wire::pb;

use crate::math::{mat_mul, mat_transpose, mrp_compose, mrp_to_dcm, Mat3, Vec3};

/// The correction `vizInterface.cpp` composes into every camera attitude.
pub const SIGMA_CUC: Vec3 = Vec3::new(1.0 / 3.0, 1.0 / 3.0, -1.0 / 3.0);

/// How a camera frame maps to view-space axes; the renderer consumes this.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Handedness {
    /// Basilisk opnav camera frame: look along `+z`, `x` right, `y` down.
    Opnav,
}

/// One instrument camera, as registered by the world.
#[derive(Clone, Debug, PartialEq)]
pub struct CameraConfig {
    /// Wire camera identifier, echoed in `REQUEST_IMAGE_<id>`.
    pub camera_id: i64,
    /// Model tag of the parent body the camera is rigidly attached to.
    pub parent_name: String,
    /// Attitude of the camera frame relative to the parent body frame
    /// (`sigma_CB`), recovered from the wire's Unity composition.
    pub sigma_cb: Vec3,
    /// Camera origin in parent body frame [m].
    pub position_b: Vec3,
    /// Vertical field of view, edge-to-edge [rad] (the wire's degrees).
    pub fov_y_rad: f64,
    /// Image size `(width, height)` [px], in wire order.
    pub resolution: [i64; 2],
    /// Sim time between renders [ns].
    pub render_rate_ns: u64,
    /// Skybox selector string. See [`CameraConfig::sky_visible`]: empty and
    /// `"black"` both mean a dark background, any other name asks for a sky.
    pub skybox: String,
    /// `0` default, `-1` off, `1` on.
    pub post_processing_on: i64,
    /// Depth-of-field focus distance [m]; `0` means unset.
    pub pp_focus_distance: f64,
    /// f-number; `0` means unset.
    pub pp_aperture: f64,
    /// Focal length [mm]; `0` unset, `-1` derive from field of view.
    pub pp_focal_length_mm: f64,
    /// Bokeh kernel size (`1`..=`4`); `0` means unset.
    pub pp_max_blur_size: i64,
    /// `0` visual image, `1` depth map.
    pub render_mode: i64,
    /// Depth-map clipping planes `(near, far)` [m]; wire default `(0.1, 100)`
    /// when the producer sent none.
    pub depth_clip_planes: (f64, f64),
    /// `0` default, `-1` off, `1` on.
    pub show_hud_in_image: i32,
}

impl CameraConfig {
    /// Decode one wire camera. Returns `None` when `cameraPos_B` or
    /// `cameraDir_B` do not carry three components each.
    #[must_use]
    pub fn from_pb(pb: &pb::viz_message::CameraConfig) -> Option<Self> {
        let position_b = Vec3::from_slice(&pb.camera_pos_b)?;
        let unity_mrp = Vec3::from_slice(&pb.camera_dir_b)?;
        // Undo the Unity correction: sigma_CB = addMRP(unity, -sigma_CuC)
        // (composition order verified against Basilisk's own addMRP).
        let neg_cuc = Vec3::new(-SIGMA_CUC.x, -SIGMA_CUC.y, -SIGMA_CUC.z);
        let sigma_cb = mrp_compose(&unity_mrp, &neg_cuc);
        // resolution is [width, height] (proto and camera.h agree).
        let resolution = if pb.resolution.len() == 2 {
            [pb.resolution[0], pb.resolution[1]]
        } else {
            return None;
        };
        let planes = if pb.depth_map_clipping_planes.len() == 2 {
            (pb.depth_map_clipping_planes[0], pb.depth_map_clipping_planes[1])
        } else {
            (0.1, 100.0)
        };
        Some(Self {
            camera_id: pb.camera_id,
            parent_name: pb.parent_name.clone(),
            sigma_cb,
            position_b,
            // The world multiplies its radians by 180/pi; recover radians.
            fov_y_rad: pb.field_of_view * (std::f64::consts::PI / 180.0),
            resolution,
            render_rate_ns: pb.render_rate,
            skybox: pb.skybox.clone(),
            post_processing_on: pb.post_processing_on,
            pp_focus_distance: pb.pp_focus_distance,
            pp_aperture: pb.pp_aperture,
            pp_focal_length_mm: pb.pp_focal_length,
            pp_max_blur_size: pb.pp_max_blur_size,
            render_mode: pb.render_mode,
            depth_clip_planes: planes,
            show_hud_in_image: pb.show_hud_elements_in_image,
        })
    }

    /// Aspect ratio `width / height`; `1` when the size is degenerate.
    #[must_use]
    pub fn aspect(&self) -> f64 {
        if self.resolution[1] > 0 {
            self.resolution[0] as f64 / self.resolution[1] as f64
        } else {
            1.0
        }
    }

    /// Whether this camera asked for a sky at all.
    ///
    /// An unset selector and `"black"` both mean a dark background. That is
    /// measured, not inferred: the reference renderer's frames are pure zero
    /// where scryer drew its star panorama, and a camera module reading those
    /// frames pointed 0.13 deg at a planet against 5.32 deg with the panorama
    /// in them — a star field is light, and an op-nav estimator fits to light.
    /// So a sky is a thing a camera has to ask for, by name, and the default
    /// is the dark one.
    #[must_use]
    pub fn sky_visible(&self) -> bool {
        let name = self.skybox.trim();
        !name.is_empty() && !name.eq_ignore_ascii_case("black")
    }

    /// Place this camera in the inertial frame given its parent body's
    /// state: attitude `sigma_BN` and origin `r_BN`.
    #[must_use]
    pub fn world_pose(&self, sigma_bn: &Vec3, r_bn: Vec3) -> WorldPose {
        self.world_pose_dcm(&mrp_to_dcm(sigma_bn), r_bn)
    }

    /// As [`world_pose`](Self::world_pose), but with the parent
    /// attitude already a DCM (`v_B = C_BN v_N`) — celestial bodies
    /// carry a DCM on the wire, spacecraft carry an MRP.
    #[must_use]
    pub fn world_pose_dcm(&self, c_bn: &Mat3, r_bn: Vec3) -> WorldPose {
        let rot_cam_body = mrp_to_dcm(&self.sigma_cb);
        let rot_cam_inertial = mat_mul(&rot_cam_body, c_bn);
        let origin_cn = r_bn + mat_transpose(c_bn).mul_vec(&self.position_b);
        WorldPose { c_cn: rot_cam_inertial, r_cn: origin_cn }
    }
}

/// A camera fully placed in the inertial frame, ready for view-matrix
/// construction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorldPose {
    /// Rotation from inertial to camera frame (`v_C = C_CN v_N`), Basilisk
    /// opnav camera axes: `z` boresight, `x` right, `y` down.
    pub c_cn: crate::math::Mat3,
    /// Camera origin in inertial coordinates [m].
    pub r_cn: Vec3,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::mrp_to_dcm;

    fn wire_from_sigma_cb(sigma_cb: &Vec3) -> pb::viz_message::CameraConfig {
        // Rebuild what vizInterface.cpp would send for a given sigma_CB.
        let unity = mrp_compose(sigma_cb, &SIGMA_CUC);
        pb::viz_message::CameraConfig {
            camera_id: 1,
            parent_name: "sc".into(),
            field_of_view: 30.0,
            resolution: vec![64, 48],
            update_camera_parameters: true,
            camera_pos_b: vec![1.0, 2.0, 3.0],
            camera_dir_b: vec![unity.x, unity.y, unity.z],
            render_rate: 2_000_000_000,
            ..Default::default()
        }
    }

    #[test]
    fn decode_recovers_sigma_cb_from_unity_composition() {
        let sigma = Vec3::new(0.1, 0.2, 0.3);
        let cfg = CameraConfig::from_pb(&wire_from_sigma_cb(&sigma)).expect("valid config");
        // The recovered MRP describes the same rotation as the original.
        let got = mrp_to_dcm(&cfg.sigma_cb);
        let want = mrp_to_dcm(&sigma);
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (got.0[i][j] - want.0[i][j]).abs() < 1e-12,
                    "dcm [{i}][{j}]: {} vs {}",
                    got.0[i][j],
                    want.0[i][j]
                );
            }
        }
    }

    #[test]
    // Exact float comparisons are deliberate here: table values and
    // identity round-trips, not accumulated arithmetic.
    #[allow(clippy::float_cmp)]
    fn decode_converts_wire_units() {
        let mut pb_cfg = wire_from_sigma_cb(&Vec3::ZERO);
        pb_cfg.depth_map_clipping_planes = vec![5.0, 500.0];
        let cfg = CameraConfig::from_pb(&pb_cfg).expect("valid config");
        assert!(
            (cfg.fov_y_rad - 30f64.to_radians()).abs() < 1e-15,
            "fov {} deg should decode to rad",
            pb_cfg.field_of_view
        );
        assert_eq!(cfg.resolution, [64, 48]);
        assert_eq!(cfg.aspect(), 64.0 / 48.0);
        assert_eq!(cfg.depth_clip_planes, (5.0, 500.0));
        assert_eq!(cfg.render_rate_ns, 2_000_000_000);
    }

    #[test]
    fn default_depth_planes_when_absent() {
        let cfg = CameraConfig::from_pb(&wire_from_sigma_cb(&Vec3::ZERO)).expect("valid config");
        assert_eq!(cfg.depth_clip_planes, (0.1, 100.0));
    }

    #[test]
    fn malformed_vectors_are_rejected() {
        let mut pb_cfg = wire_from_sigma_cb(&Vec3::ZERO);
        pb_cfg.camera_pos_b = vec![1.0];
        assert!(CameraConfig::from_pb(&pb_cfg).is_none());
        let mut pb_cfg = wire_from_sigma_cb(&Vec3::ZERO);
        pb_cfg.resolution = vec![64];
        assert!(CameraConfig::from_pb(&pb_cfg).is_none());
    }

    #[test]
    fn world_pose_with_resting_parent_is_the_body_state() {
        let cfg = CameraConfig::from_pb(&wire_from_sigma_cb(&Vec3::ZERO)).expect("valid config");
        let pose = cfg.world_pose(&Vec3::ZERO, Vec3::new(7.0, 8.0, 9.0));
        assert_eq!(pose.c_cn, mrp_to_dcm(&Vec3::ZERO));
        // r_CN = r_BN + r_CB, and the fixture places the camera at
        // (1, 2, 3) in the body frame.
        assert_eq!(pose.r_cn, Vec3::new(8.0, 10.0, 12.0));
    }

    #[test]
    fn world_pose_carries_parent_rotation_into_camera_offset() {
        // sigma_BN: 90 deg about +z, i.e. MRP (0, 0, tan(22.5 deg)).
        let sigma_bn = Vec3::new(0.0, 0.0, std::f64::consts::FRAC_PI_8.tan());
        let mut pb_cfg = wire_from_sigma_cb(&Vec3::ZERO);
        pb_cfg.camera_pos_b = vec![1.0, 0.0, 0.0];
        let cfg = CameraConfig::from_pb(&pb_cfg).expect("valid config");
        let pose = cfg.world_pose(&sigma_bn, Vec3::ZERO);
        // x_B points along +y_N after a +90 deg frame rotation, so the
        // camera sits at (0, 1, 0) in N.
        assert!(
            (pose.r_cn.x - 0.0).abs() < 1e-12
                && (pose.r_cn.y - 1.0).abs() < 1e-12
                && (pose.r_cn.z - 0.0).abs() < 1e-12,
            "r_cn = {:?}",
            pose.r_cn
        );
        // C_CN = C_CB · C_BN = I · C_BN.
        assert_eq!(pose.c_cn, mrp_to_dcm(&sigma_bn));
    }

    #[test]
    fn a_sky_is_asked_for_by_name_and_black_is_dark() {
        let mut pb_cfg = wire_from_sigma_cb(&Vec3::ZERO);
        for dark in ["", "black", "BLACK", "  "] {
            pb_cfg.skybox = dark.into();
            let cfg = CameraConfig::from_pb(&pb_cfg).expect("valid config");
            assert!(!cfg.sky_visible(), "{dark:?} must draw no sky");
        }
        for lit in ["milkyway", "Milky Way", "starfield.png"] {
            pb_cfg.skybox = lit.into();
            let cfg = CameraConfig::from_pb(&pb_cfg).expect("valid config");
            assert!(cfg.sky_visible(), "{lit:?} names a sky");
        }
    }
}
