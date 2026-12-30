//! Basilisk `vizInterface` protocol: `ZeroMQ` multipart frames with protobuf
//! payloads (schema vendored from Basilisk, see `proto/NOTICE.md`).
//!
//! - [`frames`]: request classification and reply encoding.
//! - [`scan`]: scryer's own request for ranging sensors.
//! - [`server`]: the REP loop that dispatches to a [`server::VizHandler`].
//! - [`recording`]: reader for scene files written by Basilisk's file mode.
//! - [`pb`]: generated protobuf types.

pub mod frames;
pub mod recording;
pub mod scan;
pub mod server;

/// Generated protobuf types for the `vizProtobufferMessage` package.
#[allow(missing_docs)]
pub mod pb {
    #![allow(clippy::all, clippy::pedantic, clippy::nursery)]
    include!("gen/viz_protobuffer_message.rs");
}

pub use frames::{parse_request, Reply, Request, WireError};
pub use server::{bind, serve, BoundServer, ServeError, VizHandler};
