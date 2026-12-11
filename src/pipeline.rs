use crate::{
    config::Config,
    control::Command,
    engine::Engine,
    media::VideoSink,
    postprocess, preprocess, render,
    result::{FrameResult, Timings},
    retry_source::RetryingSource,
};
use anyhow::{Context, Result, ensure};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::Receiver,
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

pub fn run(
    config: &Config,
    running: Arc<AtomicBool>,
    commands: Receiver<Command>,
) -> Result<PathBuf> {
    let mut engine = Engine::new(config)?;
    let mut source = RetryingSource::open(config, running.clone());
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    fs::create_dir_all(&config.output.directory)?;
    let run_dir = config
        .output
        .directory
        .join(format!("run_{stamp}_{}", std::process::id()));
    fs::create_dir(&run_dir)?;
    serde_json::to_writer_pretty(File::create(run_dir.join("model.json"))?, &engine.info)?;
    let mut json = if config.output.save_json {
        Some(BufWriter::new(File::create(run_dir.join("results.jsonl"))?))
    } else {
        None
    };
    if config.output.save_images {
        fs::create_dir(run_dir.join("images"))?;
    }
    let mut source_fps = source.original_fps();
    let mut generation = source.generation();
    let mut target_fps = source
        .fps()
        .or(config.input.fps)
        .map(|fps| fps / config.input.frame_stride as f64);
    let mut fps = target_fps.unwrap_or(30.0);
    let mut interval = target_fps.map(|fps| Duration::from_secs_f64(1.0 / fps));
    let mut previous_frame: Option<Instant> = None;
    let mut preview_enabled = config.output.preview;
    tracing::info!(
        ?source_fps,
        ?target_fps,
        preview = preview_enabled,
        "輸入速率"
    );
    let (mut video, mut preview): (Option<VideoSink>, Option<VideoSink>) = (None, None);
    let mut processed = 0u64;
    let started = Instant::now();
    while running.load(Ordering::Relaxed) {
        for command in commands.try_iter() {
            match command {
                Command::TogglePreview => preview_enabled = !preview_enabled,
                Command::PreviewOn => preview_enabled = true,
                Command::PreviewOff => preview_enabled = false,
                Command::Stop => running.store(false, Ordering::Relaxed),
            }
            tracing::info!(preview = preview_enabled, "即時預覽狀態");
        }
        if !preview_enabled && let Some(mut sink) = preview.take() {
            sink.finish()?;
        }
        if !running.load(Ordering::Relaxed) {
            break;
        }
        let read_started = Instant::now();
        let Some(mut frame) = source.next_frame() else {
            break;
        };
        let read_ms = read_started.elapsed().as_secs_f64() * 1000.0;
        if source.generation() != generation {
            generation = source.generation();
            source_fps = source.original_fps();
            target_fps = source
                .fps()
                .or(config.input.fps)
                .map(|fps| fps / config.input.frame_stride as f64);
            fps = target_fps.unwrap_or(30.0);
            interval = target_fps.map(|fps| Duration::from_secs_f64(1.0 / fps));
            previous_frame = None;
            // 重連後重新建立預覽以採用新的來源 FPS；錄影保持既有容器時間基準。
            if let Some(mut sink) = preview.take() {
                sink.finish()?;
            }
        }
        if frame.index % config.input.frame_stride != 0 {
            continue;
        }
        let wait_started = Instant::now();
        if let (Some(previous), Some(interval)) = (previous_frame, interval) {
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
        let wait_ms = wait_started.elapsed().as_secs_f64() * 1000.0;
        previous_frame = Some(Instant::now());
        let size = [frame.image.width(), frame.image.height()];
        ensure!(size.iter().all(|&v| v > 0), "影格尺寸不可為 0");
        let timer = Instant::now();
        let (tensor, transform) = preprocess::prepare(&frame.image, engine.info.input_size);
        let preprocess_ms = timer.elapsed().as_secs_f64() * 1000.0;
        let timer = Instant::now();
        let outputs = engine.infer(tensor)?;
        let inference_ms = timer.elapsed().as_secs_f64() * 1000.0;
        let timer = Instant::now();
        let detections = postprocess::decode(
            &outputs,
            &engine.info,
            config.model.output_format,
            &config.postprocess,
            transform,
        )?;
        let postprocess_ms = timer.elapsed().as_secs_f64() * 1000.0;
        let timer = Instant::now();
        if config.output.save_images || config.output.save_video || preview_enabled {
            render::annotate(&mut frame.image, &detections, config.output.mask_alpha);
        }
        let render_ms = timer.elapsed().as_secs_f64() * 1000.0;
        if config.output.save_images {
            frame.image.save(
                run_dir
                    .join("images")
                    .join(format!("frame_{:08}.png", frame.index)),
            )?;
        }
        if config.output.save_video {
            if video.is_none() {
                video = Some(VideoSink::open(
                    config,
                    &run_dir.join("result.mp4"),
                    size,
                    fps,
                    false,
                )?);
            }
            video
                .as_mut()
                .context("影片輸出未初始化")?
                .write(&frame.image)?;
        }
        let result = FrameResult {
            schema_version: 1,
            source: frame.source,
            frame_index: frame.index,
            nominal_timestamp_ms: frame.nominal_timestamp_ms,
            image_size: size,
            detections,
            timings: Timings {
                read_ms,
                wait_ms,
                preprocess_ms,
                inference_ms,
                postprocess_ms,
                render_ms,
            },
        };
        if let Some(writer) = &mut json {
            serde_json::to_writer(&mut *writer, &result)?;
            writer.write_all(b"\n")?;
            writer.flush()?;
        }
        processed += 1;
        tracing::info!(
            frame = result.frame_index,
            detections = result.detections.len(),
            inference_ms,
            fps = processed as f64 / started.elapsed().as_secs_f64(),
            preview = preview_enabled,
            "推論完成"
        );
        if preview_enabled {
            if preview.as_ref().is_some_and(|sink| sink.size() != size) {
                preview.as_mut().context("預覽未初始化")?.finish()?;
                preview = None;
            }
            if preview.is_none() {
                preview = Some(VideoSink::open(
                    config,
                    &run_dir.join("unused"),
                    size,
                    fps,
                    true,
                )?);
            }
            if !preview
                .as_mut()
                .context("預覽未初始化")?
                .write(&frame.image)?
            {
                preview_enabled = false;
                if let Some(mut sink) = preview.take() {
                    sink.finish()?;
                }
                tracing::info!("預覽視窗已關閉，推論持續；終端機 v + Enter 可重開");
            }
        }
        if config
            .input
            .max_frames
            .is_some_and(|limit| processed >= limit)
        {
            break;
        }
    }
    if let Some(writer) = &mut json {
        writer.flush()?;
    }
    if let Some(sink) = &mut video {
        sink.finish()?;
    }
    if let Some(sink) = &mut preview {
        sink.finish()?;
    }
    let profile = if config.runtime.profiling_path.is_some() {
        Some(engine.end_profiling()?)
    } else {
        None
    };
    ensure!(
        processed > 0 || !running.load(Ordering::Relaxed),
        "沒有可推論的影格"
    );
    serde_json::to_writer_pretty(
        File::create(run_dir.join("summary.json"))?,
        &serde_json::json!({
            "processed_frames": processed,
            "elapsed_seconds": started.elapsed().as_secs_f64(),
            "provider": engine.info.selected_provider,
            "profile": profile,
            "source_fps": source_fps,
            "target_fps": target_fps,
            "completed": true,
        }),
    )?;
    tracing::info!(processed, output = %run_dir.display(), "執行結束");
    Ok(run_dir)
}
