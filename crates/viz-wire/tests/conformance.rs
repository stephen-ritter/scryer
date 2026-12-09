//! Protocol conformance: drive the server exactly the way a Basilisk world
//! drives a renderer, including the startup double-`PING` greeting, the
//! tick dance with a trailing `PING`, and the two-frame image reply. This
//! mirrors `vizInterface.cpp` (`Reset`, `WriteProtobuffer`, `requestImage`).

use omq_tokio::{Context, Message, Options, SocketType};
use prost::Message as _;
use viz_wire::pb::{viz_message::CameraConfig, VizMessage};

fn sim_update(msg: &VizMessage) -> Message {
    Message::multipart([
        "SIM_UPDATE".into(),
        Vec::<u8>::new(),
        Vec::<u8>::new(),
        msg.encode_to_vec(),
    ])
}

#[tokio::test]
async fn world_conversation_end_to_end() {
    // Bind on an ephemeral port and learn the resolved endpoint, so the
    // test never fights another tenant of this machine's port space.
    let (endpoint_tx, endpoint_rx) = tokio::sync::oneshot::channel();
    let server = tokio::spawn(async move {
        let bound = viz_wire::bind("tcp://127.0.0.1:0").await.expect("bind ephemeral port");
        let endpoint = bound.endpoint().to_owned();
        let _ = endpoint_tx.send(endpoint);
        viz_wire::BoundServer::run(bound, &viz_wire_test_handler::TestHandler).await
    });
    let endpoint = tokio::time::timeout(std::time::Duration::from_secs(10), endpoint_rx)
        .await
        .expect("server never reported its endpoint")
        .expect("endpoint channel dropped");

    // Dial as a REQ world.
    let context = Context::new();
    let world = context.socket(SocketType::Req, Options::default());
    world.connect(&endpoint).await.unwrap();

    // Reset(): PING, expect PONG … twice (vizInterface.cpp lines 167-174).
    for _ in 0..2 {
        world.send(Message::single("PING")).await.unwrap();
        let reply = world.recv().await.unwrap();
        assert_eq!(reply.get(0), Some(b"PONG".as_slice()));
    }

    // A rendered tick: SIM_UPDATE → OK, REQUEST_IMAGE → [len, png], PING → PONG.
    let mut msg = VizMessage::default();
    msg.current_time.get_or_insert_with(Default::default).sim_time_elapsed = 5_000_000_000.0;
    msg.cameras.push(CameraConfig {
        camera_id: 7,
        resolution: vec![640, 480],
        ..Default::default()
    });
    world.send(sim_update(&msg)).await.unwrap();
    let ok = world.recv().await.unwrap();
    assert_eq!(ok.get(0), Some(b"OK".as_slice()));

    world.send(Message::single("REQUEST_IMAGE_7")).await.unwrap();
    let image = world.recv().await.unwrap();
    assert_eq!(image.len(), 2, "image reply must be two frames");
    let declared = u32::from_be_bytes(image.get(0).unwrap().try_into().unwrap());
    let body = image.get(1).unwrap();
    assert_eq!(usize::try_from(declared).unwrap(), body.len());
    assert!(body.starts_with(b"\x89PNG"), "payload must be a PNG");

    world.send(Message::single("PING")).await.unwrap();
    let pong = world.recv().await.unwrap();
    assert_eq!(pong.get(0), Some(b"PONG".as_slice()));

    server.abort();
}

/// Minimal handler for the conversation test: accepts ticks, returns a
/// canned PNG on request. Lives in the test so the crate ships no test-only
/// public surface.
mod viz_wire_test_handler {
    use viz_wire::{Reply, Request, VizHandler};

    pub struct TestHandler;

    /// 1x1 transparent PNG, canned bytes for the conformance conversation.
    const PNG_1X1: &[u8] = &[
        0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, b'I', b'H', b'D',
        b'R', 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0x1f,
        0x15, 0xc4, 0x89, 0x00, 0x00, 0x00, 0x0a, b'I', b'D', b'A', b'T', 0x78, 0x9c, 0x62, 0x00,
        0x01, 0x00, 0x00, 0x05, 0x00, 0x01, 0x0d, 0x0a, 0x2d, 0xb4, 0x00, 0x00, 0x00, 0x00, b'I',
        b'E', b'N', b'D', 0xae, 0x42, 0x60, 0x82,
    ];

    impl VizHandler for TestHandler {
        fn handle(&self, request: Request) -> Reply {
            match request {
                Request::Ping => Reply::Pong,
                Request::SimUpdate(_) => Reply::Ok,
                Request::RequestImage { camera_id: _ } => Reply::Image { png: PNG_1X1.to_vec() },
                Request::RequestInput => Reply::Input {
                    payload: viz_wire::frames::encode_viz_input(&viz_wire::pb::VizInput::default()),
                },
                Request::Unknown => Reply::Error,
            }
        }
    }
}
