//! The scan request: where given rays first meet the scene.
//!
//! An addition to Basilisk's protocol for ranging sensors. The request is the topic
//! [`FRAME_SCAN`] and a [`ScanRequest`]; the reply is the topic and a [`ScanReply`].
//! `vizInterface` sends a scene only when an image is due, so a request carries where
//! every spacecraft is at the instant of its rays.

use prost::Message;

/// Request and reply topic of a scan.
pub const FRAME_SCAN: &[u8] = b"SCAN";

/// Rays to cast at the scene.
#[derive(Clone, PartialEq, Message)]
pub struct ScanRequest {
    /// Spacecraft that carries the sensor.
    #[prost(string, tag = "1")]
    pub carrier: String,
    /// Rays grouped by the instant they leave.
    #[prost(message, repeated, tag = "2")]
    pub slices: Vec<ScanSlice>,
    /// Farthest return \[m\].
    #[prost(double, tag = "3")]
    pub max_range_m: f64,
}

/// The rays of one instant, and the scene at it.
#[derive(Clone, PartialEq, Message)]
pub struct ScanSlice {
    /// Every spacecraft of the scene at this instant.
    #[prost(message, repeated, tag = "1")]
    pub poses: Vec<CraftPose>,
    /// Inertial point the rays leave from \[m\], three values.
    #[prost(double, repeated, tag = "2")]
    pub origin: Vec<f64>,
    /// Inertial unit directions, three values per ray.
    #[prost(double, repeated, tag = "3")]
    pub directions: Vec<f64>,
}

/// Where one spacecraft is.
#[derive(Clone, PartialEq, Message)]
pub struct CraftPose {
    /// Its name in the scene.
    #[prost(string, tag = "1")]
    pub name: String,
    /// `r_BN_N` \[m\], three values.
    #[prost(double, repeated, tag = "2")]
    pub position: Vec<f64>,
    /// `sigma_BN`, three values.
    #[prost(double, repeated, tag = "3")]
    pub sigma: Vec<f64>,
}

/// What each ray met, in request order.
#[derive(Clone, PartialEq, Message)]
pub struct ScanReply {
    /// Distance to the first surface \[m\]; 0 for a ray that met none within range.
    #[prost(double, repeated, tag = "1")]
    pub range_m: Vec<f64>,
    /// Cosine between the ray and the surface normal, 0 to 1.
    #[prost(float, repeated, tag = "2")]
    pub incidence: Vec<f32>,
    /// Diffuse reflectance of the surface, 0 to 1.
    #[prost(float, repeated, tag = "3")]
    pub reflectance: Vec<f32>,
    /// Spacecraft met, as an index into `names`; -1 for none.
    #[prost(sint32, repeated, tag = "4")]
    pub craft: Vec<i32>,
    /// The scene's spacecraft.
    #[prost(string, repeated, tag = "5")]
    pub names: Vec<String>,
    /// Why there is no scan; empty for a scan.
    #[prost(string, tag = "6")]
    pub error: String,
}

impl ScanReply {
    /// A reply that refuses the scan.
    #[must_use]
    pub fn refused(why: impl Into<String>) -> Self {
        Self { error: why.into(), ..Self::default() }
    }
}
