//! The wire frames of the Basilisk `vizInterface` two-way protocol.
//!
//! Every exchange is one `ZeroMQ` request followed by one reply on a `REP`
//! socket. The shapes below were verified against the Basilisk C++ source
//! (`src/simulation/vizard/vizInterface/vizInterface.cpp`):
//!
//! | request                            | reply                                   |
//! | ---------------------------------- | --------------------------------------- |
//! | `PING`                             | `PONG`                                  |
//! | `SIM_UPDATE`, ``, ``, `<proto>`    | `OK`                                    |
//! | `REQUEST_IMAGE_<cameraID>`         | `<u32 big-endian len>`, `<PNG bytes>`   |
//! | `REQUEST_INPUT`                    | `VIZARD_INPUT`, `<VizInput proto>`      |
//! | anything else                      | `ERROR`                                 |
//!
//! Notes fixed by reading the world side, not guessed:
//! - The `SIM_UPDATE` header is followed by two empty frames before the
//!   protobuf payload; the world parses `message[3]` (compatibility frames).
//! - The image length field is 4 bytes in big-endian (network) order; the
//!   world byteswaps it manually before use.
//! - At startup the world sends `PING` twice before its first `SIM_UPDATE`
//!   and expects a reply to each; on every tick that rendered images it ends
//!   with a trailing `PING` whose `PONG` is consumed at the start of the
//!   next rendered tick. A REP must therefore answer every request, always.
//! - When `liveSettings.terminate_vizard` is set, the world sends its last
//!   `SIM_UPDATE` and stops reading; the reply is still sent so the REP
//!   state machine stays clean.

use prost::Message as _;
use thiserror::Error;

use crate::pb::{VizInput, VizMessage};

/// Frame topic: world keep-alive / greeting; answered with [`FRAME_PONG`].
pub const FRAME_PING: &[u8] = b"PING";
/// Reply topic to [`FRAME_PING`].
pub const FRAME_PONG: &[u8] = b"PONG";
/// Frame topic: scene-state tick; payload in frame index 3, answered [`FRAME_OK`].
pub const FRAME_SIM_UPDATE: &[u8] = b"SIM_UPDATE";
/// Reply topic completing a [`FRAME_SIM_UPDATE`] exchange.
pub const FRAME_OK: &[u8] = b"OK";
/// Frame topic: user-input poll; answered `VIZARD_INPUT` + payload.
pub const FRAME_REQUEST_INPUT: &[u8] = b"REQUEST_INPUT";
/// Reply topic to [`FRAME_REQUEST_INPUT`].
pub const FRAME_VIZARD_INPUT: &[u8] = b"VIZARD_INPUT";
/// Reply topic for anything the renderer cannot classify.
pub const FRAME_ERROR: &[u8] = b"ERROR";
/// Frame topic prefix for image requests; `<id>` follows this prefix.
pub const PREFIX_REQUEST_IMAGE: &[u8] = b"REQUEST_IMAGE_";

/// Errors decoding an inbound request.
#[derive(Debug, Error)]
pub enum WireError {
    /// The request had no frames at all.
    #[error("received an empty multipart message")]
    Empty,
    /// An image request did not carry a parsable integer camera id.
    #[error("image request id {0:?} is not an integer")]
    BadCameraId(Vec<u8>),
    /// The protobuf payload failed to decode.
    #[error("failed to decode protobuf payload: {0}")]
    BadProtobuf(#[from] prost::DecodeError),
}

/// One decoded request from the Basilisk world.
#[derive(Debug)]
pub enum Request {
    /// `PING` keep-alive; answer [`Reply::Pong`].
    Ping,
    /// Scene state for one dynamics tick; answer [`Reply::Ok`].
    SimUpdate(Box<VizMessage>),
    /// Render the camera identified by `camera_id` now; answer
    /// [`Reply::Image`] synchronously.
    RequestImage {
        /// `cameraID` of the [`crate::pb::viz_message::CameraConfig`] to render.
        camera_id: i64,
    },
    /// User-input poll; answer [`Reply::Input`] (headless has none to give).
    RequestInput,
    /// Unknown topic; answer [`Reply::Error`].
    Unknown,
}

/// One reply frame set for the world.
#[derive(Debug)]
pub enum Reply {
    /// Answer to [`Request::Ping`].
    Pong,
    /// Answer to [`Request::SimUpdate`]: the tick is accepted.
    Ok,
    /// Answer to [`Request::RequestImage`]: the rendered image, PNG-encoded.
    /// The length prefix is written for you, in big-endian.
    Image {
        /// PNG bytes of the rendered view.
        png: Vec<u8>,
    },
    /// Answer to [`Request::RequestInput`]: serialized [`VizInput`].
    Input {
        /// Encoded [`VizInput`] bytes.
        payload: Vec<u8>,
    },
    /// Answer to anything unrecognized.
    Error,
}

impl Reply {
    /// Materialize the reply as `ZeroMQ` multipart frames.
    ///
    /// # Panics
    ///
    /// If a PNG payload exceeds 4 GiB (the wire's length field is a `u32`).
    #[must_use]
    pub fn into_frames(self) -> Vec<Vec<u8>> {
        match self {
            Self::Pong => vec![FRAME_PONG.to_vec()],
            Self::Ok => vec![FRAME_OK.to_vec()],
            Self::Image { png } => {
                // The world reads the length as a big-endian u32 (it applies
                // an explicit byteswap on little-endian hosts), then checks
                // the declared length against the delivered frame size.
                let len = u32::try_from(png.len())
                    .expect("image larger than 4 GiB")
                    .to_be_bytes()
                    .to_vec();
                vec![len, png]
            }
            Self::Input { payload } => vec![FRAME_VIZARD_INPUT.to_vec(), payload],
            Self::Error => vec![FRAME_ERROR.to_vec()],
        }
    }
}

/// Classify one inbound multipart request into a [`Request`].
///
/// A malformed protobuf payload or camera id is reported as
/// [`WireError`]; callers should log it and answer [`Reply::Error`] rather
/// than drop the exchange, so the world's REQ state machine never stalls.
///
/// # Errors
///
/// [`WireError::Empty`] when there are no frames, [`WireError::BadCameraId`]
/// for a non-numeric image id, [`WireError::BadProtobuf`] for an undecodable
/// scene payload.
pub fn parse_request(parts: &[Vec<u8>]) -> Result<Request, WireError> {
    let Some(header) = parts.first() else {
        return Err(WireError::Empty);
    };
    match header.as_slice() {
        FRAME_PING => Ok(Request::Ping),
        FRAME_SIM_UPDATE => {
            // The world sends [header, empty, empty, payload]; accept any
            // layout that carries a payload frame after the header so a
            // future world that drops the compatibility frames still works.
            let payload = parts.last().filter(|p| !p.is_empty() || parts.len() == 2);
            match payload {
                Some(bytes) if parts.len() >= 2 && !bytes.is_empty() => {
                    Ok(Request::SimUpdate(Box::new(VizMessage::decode(bytes.as_slice())?)))
                }
                // A SIM_UPDATE carrying no payload decodes to an empty
                // message; the world never sends one, treat it as unknown.
                _ => Ok(Request::Unknown),
            }
        }
        FRAME_REQUEST_INPUT => Ok(Request::RequestInput),
        topic if topic.starts_with(PREFIX_REQUEST_IMAGE) => {
            let raw = &topic[PREFIX_REQUEST_IMAGE.len()..];
            let text =
                std::str::from_utf8(raw).map_err(|_| WireError::BadCameraId(raw.to_vec()))?;
            let camera_id =
                text.parse::<i64>().map_err(|_| WireError::BadCameraId(raw.to_vec()))?;
            Ok(Request::RequestImage { camera_id })
        }
        _ => Ok(Request::Unknown),
    }
}

/// Encode a [`VizInput`] into the payload frame of [`Reply::Input`].
#[must_use]
pub fn encode_viz_input(input: &VizInput) -> Vec<u8> {
    use prost::Message as _;
    input.encode_to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sim_update(msg: &VizMessage) -> Vec<Vec<u8>> {
        use prost::Message as _;
        vec![FRAME_SIM_UPDATE.to_vec(), Vec::new(), Vec::new(), msg.encode_to_vec()]
    }

    #[test]
    fn ping_and_ok_round_trip() {
        assert!(matches!(parse_request(&[FRAME_PING.to_vec()]), Ok(Request::Ping)));
        assert_eq!(Reply::Pong.into_frames(), vec![FRAME_PONG.to_vec()]);
        assert_eq!(Reply::Ok.into_frames(), vec![FRAME_OK.to_vec()]);
    }

    #[test]
    #[allow(clippy::float_cmp)]
    fn sim_update_frame_layout_decodes() {
        let mut msg = VizMessage::default();
        msg.current_time.get_or_insert_with(Default::default).sim_time_elapsed = 1_000_000_000.0;
        msg.spacecraft.push(crate::pb::viz_message::Spacecraft {
            spacecraft_name: "chief".into(),
            position: vec![7_000_000.0, 0.0, 0.0],
            ..Default::default()
        });
        let parts = sim_update(&msg);
        let Ok(Request::SimUpdate(decoded)) = parse_request(&parts) else {
            panic!("expected a SIM_UPDATE request");
        };
        assert_eq!(decoded.spacecraft[0].spacecraft_name, "chief");
        assert_eq!(decoded.current_time.as_ref().unwrap().sim_time_elapsed, 1_000_000_000.0);
    }

    #[test]
    fn image_request_carries_camera_id() {
        let parts = vec![b"REQUEST_IMAGE_42".to_vec()];
        let Ok(Request::RequestImage { camera_id }) = parse_request(&parts) else {
            panic!("expected an image request");
        };
        assert_eq!(camera_id, 42);
    }

    #[test]
    fn image_reply_declares_big_endian_length() {
        let png = vec![9u8; 300];
        let frames = Reply::Image { png: png.clone() }.into_frames();
        assert_eq!(frames.len(), 2);
        let len = u32::from_be_bytes(frames[0].as_slice().try_into().unwrap());
        assert_eq!(usize::try_from(len).unwrap(), png.len());
        assert_eq!(frames[1], png);
    }

    #[test]
    fn garbage_and_unknown_topics_do_not_panic() {
        assert!(matches!(parse_request(&[]), Err(WireError::Empty)));
        assert!(matches!(
            parse_request(&[
                b"SIM_UPDATE".to_vec(),
                Vec::new(),
                Vec::new(),
                b"\xff\xff\xff\xff\xff\xff".to_vec()
            ]),
            Err(WireError::BadProtobuf(_))
        ));
        assert!(matches!(
            parse_request(&[b"REQUEST_IMAGE_notanumber".to_vec()]),
            Err(WireError::BadCameraId(_))
        ));
        assert!(matches!(parse_request(&[b"WAT".to_vec()]), Ok(Request::Unknown)));
    }
}
