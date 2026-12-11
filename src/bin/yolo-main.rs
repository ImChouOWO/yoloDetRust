use anyhow::Result;
use clap::Parser;
use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};
use yolo_det_rust::{headless, main_config::MainConfig};

#[derive(Parser)]
#[command(about = "YOLO TCP 推論服務；使用 config.yaml，不渲染影像")]
struct Args {
    #[arg(long, default_value = "src/config.yaml")]
    config: PathBuf,
    #[arg(long)]
    check_config: bool,
}
fn main() -> Result<()> {
    let args = Args::parse();
    let (settings, config) = MainConfig::load(&args.config)?;
    if args.check_config {
        println!("main 設定檔檢查通過");
        return Ok(());
    }
    tracing_subscriber::fmt()
        .with_env_filter(&config.runtime.log_level)
        .with_writer(std::io::stderr)
        .init();
    let running = Arc::new(AtomicBool::new(true));
    let flag = running.clone();
    ctrlc::set_handler(move || flag.store(false, Ordering::Relaxed))?;
    headless::run(&config, &settings.tcp, running)
}
