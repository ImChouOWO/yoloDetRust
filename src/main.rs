use anyhow::Result;
use clap::Parser;
use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};
use yolo_det_rust::{config::Config, control, engine::Engine, pipeline};

#[derive(Parser)]
#[command(version, about = "YOLO26 Rust 推論引擎：ONNX、CUDA、Core ML")]
struct Args {
    #[arg(short, long, default_value = "src/preview_conf.yaml")]
    config: PathBuf,
    /// 只檢查 YAML 與設定值，不載入模型。
    #[arg(long)]
    check_config: bool,
    /// 載入模型並顯示 metadata，不執行輸入來源。
    #[arg(long)]
    inspect: bool,
    /// 從 stdin 接受 v / preview on / preview off / q 控制。
    #[arg(long)]
    interactive: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let config = Config::load(&args.config)?;
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_new(
            &config.runtime.log_level,
        )?)
        .with_writer(std::io::stderr)
        .init();
    if args.check_config {
        println!("設定檔檢查通過");
        return Ok(());
    }
    if args.inspect {
        let mut engine = Engine::new(&config)?;
        println!("{}", serde_json::to_string_pretty(&engine.info)?);
        if config.runtime.profiling_path.is_some() {
            engine.end_profiling()?;
        }
        return Ok(());
    }
    let running = Arc::new(AtomicBool::new(true));
    let flag = running.clone();
    ctrlc::set_handler(move || flag.store(false, Ordering::Relaxed))?;
    let commands = control::listen(
        args.interactive || config.runtime.interactive,
        running.clone(),
    );
    let directory = pipeline::run(&config, running, commands)?;
    println!("{}", directory.display());
    Ok(())
}
