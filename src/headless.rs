use crate::{
    config::Config,
    engine::Engine,
    main_config::TcpConfig,
    postprocess, preprocess,
    retry_source::RetryingSource,
    tcp::{Message, Sender},
};
use anyhow::Result;
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

pub fn run(config: &Config, tcp: &TcpConfig, running: Arc<AtomicBool>) -> Result<()> {
    let mut engine = Engine::new(config)?;
    let mut source = RetryingSource::open(config, running.clone());
    if !running.load(Ordering::Relaxed) {
        return Ok(());
    }
    let sender = Sender::start(tcp)?;
    let mut interval = source
        .fps()
        .or(config.input.fps)
        .map(|fps| Duration::from_secs_f64(1.0 / fps));
    let mut previous: Option<Instant> = None;
    let mut generation = source.generation();
    let mut processed = 0u64;
    let started = Instant::now();
    tracing::info!(provider = ?engine.info.selected_provider, source_fps = ?source.original_fps(), "main 已啟動；Ctrl+C 結束");
    while running.load(Ordering::Relaxed) {
        if let (Some(previous), Some(interval)) = (previous, interval) {
            while running.load(Ordering::Relaxed) {
                let Some(wait) = interval.checked_sub(previous.elapsed()) else {
                    break;
                };
                std::thread::sleep(wait.min(Duration::from_millis(50)));
            }
        }
        if !running.load(Ordering::Relaxed) {
            break;
        }
        let Some(frame) = source.next_frame() else {
            break;
        };
        if source.generation() != generation {
            generation = source.generation();
            interval = source
                .fps()
                .or(config.input.fps)
                .map(|fps| Duration::from_secs_f64(1.0 / fps));
        }
        previous = Some(Instant::now());
        let step = Instant::now();
        let (tensor, transform) = preprocess::prepare(&frame.image, engine.info.input_size);
        let raw = engine.infer(tensor)?;
        let detections = postprocess::decode(
            &raw,
            &engine.info,
            config.model.output_format,
            &config.postprocess,
            transform,
        )?;
        sender.publish(&Message::new(frame.index, frame.read_time, &detections))?;
        processed += 1;
        tracing::info!(
            frame_id = frame.index,
            detections = detections.len(),
            elapsed_ms = step.elapsed().as_secs_f64() * 1000.0,
            fps = processed as f64 / started.elapsed().as_secs_f64(),
            "YOLO 辨識結果"
        );
    }
    sender.finish();
    tracing::info!(processed, "main 結束");
    Ok(())
}
