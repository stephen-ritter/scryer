//! # viz-wire
//!
//! Wire protocol between a Basilisk world and its scene renderer, spoken on
//! `ZeroMQ` with protobuf payloads (package `vizProtobufferMessage`; schema
//! vendored verbatim from Basilisk under ISC — see `proto/NOTICE.md`).
//!
//! Two hand-written modules, no scene knowledge, no rendering:
//! - [`frames`]: multipart frame codec — classify requests, encode replies.
//! - [`server`]: the REP-side loop a renderer runs, dispatching to a
//!   [`server::VizHandler`].
//!
//! Plus [`pb`]: the generated protobuf types.

pub mod frames;
pub mod server;

/// Generated protobuf types for the `vizProtobufferMessage` package.
///
/// Vendored schema output: its doc comments come from `.proto` prose and
/// its derives come from prost, so style lints are silenced for it.
#[allow(missing_docs)]
pub mod pb {
    #![allow(clippy::all, clippy::pedantic, clippy::nursery)]
    include!(concat!(env!("OUT_DIR"), "/viz_protobuffer_message.rs"));
}

pub use frames::{parse_request, Reply, Request, WireError};
pub use server::{bind, serve, BoundServer, ServeError, VizHandler};
