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
//! One more, for the same messages arriving from disk instead of a socket:
//! - [`recording`]: reads a scene file written by Basilisk's file mode, one
//!   message at a time, tolerating the framing holes that writer leaves.
//!
//! Plus [`pb`]: the generated protobuf types.

pub mod frames;
pub mod recording;
pub mod server;

/// Generated protobuf types for the `vizProtobufferMessage` package.
///
/// Frozen source committed at `src/gen/`, produced by
/// `scripts/gen_proto.sh` from the vendored schema. Never edit it by hand:
/// change the `.proto`, regenerate, review, commit. Its doc comments come
/// from `.proto` prose and its derives from prost, so style lints are
/// silenced for it.
#[allow(missing_docs)]
pub mod pb {
    #![allow(clippy::all, clippy::pedantic, clippy::nursery)]
    include!("gen/viz_protobuffer_message.rs");
}

pub use frames::{parse_request, Reply, Request, WireError};
pub use server::{bind, serve, BoundServer, ServeError, VizHandler};
