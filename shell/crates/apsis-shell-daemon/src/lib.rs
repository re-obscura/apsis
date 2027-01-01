//! Apsis Shell HTTP/1.1 + SSE daemon library (`apsis-shelld`).

pub mod routes;
pub mod server;

pub use routes::{DaemonState, SessionSlot};
pub use server::{HttpRequest, HttpResponse, HttpServer, SseWriter};

use anyhow::Result;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use apsis_shell_core::Config;

/// Running daemon instance bundling `DaemonState` and `HttpServer`.
pub struct DaemonServer {
    pub state: Arc<DaemonState>,
    pub http: HttpServer,
}

impl DaemonServer {
    pub fn local_addr(&self) -> std::net::SocketAddr {
        self.http.local_addr()
    }

    pub fn shutdown(&mut self) {
        self.http.shutdown();
    }
}

/// Initialize `DaemonState`, start the background `/v1/stats` poller, and bind the HTTP/1.1 + SSE server.
pub fn start_daemon(config: Config, workspace: PathBuf, bind_addr: &str) -> Result<DaemonServer> {
    let bind = bind_addr.trim();
    let loopback = bind.starts_with("127.")
        || bind.starts_with("localhost")
        || bind.starts_with("[::1]")
        || bind.starts_with("::1");
    if !loopback && config.remote_token().is_none() {
        anyhow::bail!(
            "refusing to bind non-loopback address '{bind_addr}' without a remote token; run `apsis-shell remote token` or set APSIS_REMOTE_TOKEN"
        );
    }
    let shutdown = Arc::new(AtomicBool::new(false));
    let state = DaemonState::new(config, workspace, Arc::clone(&shutdown))?;
    let poller = state.start_stats_poller();
    let scheduler = state.start_schedule_runner();

    let state_for_handler = Arc::clone(&state);
    let handler: server::RouteHandler = Arc::new(move |req| state_for_handler.handle_request(req));
    let http = HttpServer::bind_and_start(bind_addr, Arc::clone(&shutdown), handler)?;

    let state_for_shutdown = Arc::clone(&state);
    http.register_shutdown_hook(move || {
        state_for_shutdown.shutdown_all();
        let _ = poller.join();
        let _ = scheduler.join();
    });

    Ok(DaemonServer { state, http })
}
