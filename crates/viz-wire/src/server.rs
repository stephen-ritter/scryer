//! The REP-side server loop.
//!
//! Binds a `ZeroMQ` `REP` socket and answers the Basilisk world's REQ requests.
//! One exchange at a time, in order, exactly as the world's lockstep loop
//! demands: it cannot make progress until each reply lands, and it reads
//! every reply it is owed. `terminateVizard` on the last `SIM_UPDATE` ends
//! the run; the loop also stops on socket teardown or shutdown signals
//! delivered by the caller.

use thiserror::Error;
use tracing::{debug, error, warn};

use crate::frames::{parse_request, Reply, Request};

/// Errors from serving the wire.
#[derive(Debug, Error)]
pub enum ServeError {
    /// Transport-level failure.
    #[error("zero mq failure: {0}")]
    Transport(#[from] omq_tokio::Error),
    /// The bind address could not be parsed or opened.
    #[error("invalid bind address {0:?}")]
    BadAddress(String),
}

/// Application-side reaction to one decoded request.
pub trait VizHandler: Send + Sync {
    /// Handle one request and produce its reply. Implementations own any
    /// work between request and reply (rendering happens here); the world
    /// waits, so keep it as fast as the hardware allows.
    fn handle(&self, request: Request) -> Reply;
}

/// A scene wire server whose REP socket is open and listening.
pub struct BoundServer {
    socket: omq_tokio::Socket,
    endpoint: String,
    _context: omq_tokio::Context,
}

impl std::fmt::Debug for BoundServer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BoundServer").field("endpoint", &self.endpoint).finish_non_exhaustive()
    }
}

impl BoundServer {
    /// The resolved endpoint (wildcard `:0` binds report the real port).
    #[must_use]
    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    /// Serve requests until the transport dies or this future is cancelled.
    /// The handler is called inline: the world is single-threaded lockstep,
    /// so replies are strictly one-at-a-time by contract.
    ///
    /// # Errors
    ///
    /// Returns [`ServeError::Transport`] when the transport fails or closes.
    pub async fn run(self, handler: &dyn VizHandler) -> Result<(), ServeError> {
        debug!(endpoint = %self.endpoint, "scene wire server listening");
        loop {
            let message = self.socket.recv().await?;
            let parts: Vec<Vec<u8>> = message.iter().map(|frame| frame.to_vec()).collect();
            let reply = match parse_request(&parts) {
                Ok(request) => {
                    if matches!(request, Request::Unknown) {
                        warn!(topic = ?parts.first(), "unknown request topic");
                        Reply::Error
                    } else {
                        handler.handle(request)
                    }
                }
                Err(err) => {
                    error!(%err, topic = ?parts.first(), "unparsable request; answering ERROR");
                    Reply::Error
                }
            };
            self.socket.send(omq_tokio::Message::multipart(reply.into_frames())).await?;
        }
    }
}

/// Open the REP socket on `bind` without serving yet. Waiting for the world
/// to wait is patient by design: either process may boot first.
///
/// # Errors
///
/// Returns [`ServeError::BadAddress`] when the endpoint is unparsable or the
/// port cannot be opened, [`ServeError::Transport`] on transport failures.
pub async fn bind(bind: &str) -> Result<BoundServer, ServeError> {
    let context = omq_tokio::Context::new();
    let socket = context.socket(omq_tokio::SocketType::Rep, omq_tokio::Options::default());
    let endpoint = socket.bind(bind).await.map_err(|_| ServeError::BadAddress(bind.to_string()))?;
    Ok(BoundServer { socket, endpoint: endpoint.to_string(), _context: context })
}

/// Bind and serve in one step; see [`bind`] and [`BoundServer::run`].
///
/// # Errors
///
/// Propagates [`ServeError`] from binding and serving.
pub async fn serve(endpoint: &str, handler: &dyn VizHandler) -> Result<(), ServeError> {
    bind(endpoint).await?.run(handler).await
}
