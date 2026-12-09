//! # scene-io
//!
//! Reader for the Basilisk visualization recording format: a `.bin` file is
//! a stream of `VizMessage` records, each prefixed by its byte length as a
//! protobuf-style unsigned varint, written by `vizInterface` when
//! `saveFile` is set. The reader yields messages in stream order with
//! byte-level seek and corruption reporting.
