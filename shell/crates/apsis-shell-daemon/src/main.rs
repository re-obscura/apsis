//! Standalone `apsis-shelld` binary.

use anyhow::Result;
use clap::Parser;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;
use apsis_shell_core::Config;
use apsis_shell_daemon::start_daemon;

#[derive(Debug, Parser)]
#[command(name = "apsis-shelld", version, about = "Apsis Shell HTTP/1.1 + SSE daemon")]
struct Args {
    /// Address to bind the HTTP/SSE server to (defaults to config.daemon_bind).
    #[arg(long)]
    bind: Option<String>,

    /// Bind the remote control-plane address (config.remote.bind; requires a remote token).
    #[arg(long)]
    remote: bool,

    /// Workspace root directory.
    #[arg(long, default_value = ".")]
    workspace: PathBuf,

    /// Override apsis-core base URL (e.g. http://127.0.0.1:8789).
    #[arg(long)]
    engine_url: Option<String>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let workspace = std::fs::canonicalize(&args.workspace).unwrap_or(args.workspace);
    let mut config = Config::load(&workspace)?;
    if let Some(url) = args.engine_url {
        config.engine_url = url;
    }
    let bind = if args.remote {
        config.remote.bind.clone()
    } else {
        args.bind.unwrap_or_else(|| config.daemon_bind.clone())
    };
    let mut server = start_daemon(config, workspace, &bind)?;
    println!("apsis-shelld listening on http://{}", server.local_addr());

    let stop = Arc::new(AtomicBool::new(false));
    while !stop.load(Ordering::Relaxed) && !server.http.shutdown_flag().load(Ordering::Relaxed) {
        thread::sleep(Duration::from_millis(200));
    }
    server.shutdown();
    Ok(())
}
