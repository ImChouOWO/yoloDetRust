use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub model: Model,
    pub runtime: Runtime,
    pub input: Input,
    pub postprocess: Postprocess,
    pub output: Output,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Task {
    Auto,
    Detect,
    Segment,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputFormat {
    End2end,
    Dense,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    pub path: PathBuf,
    pub task: Task,
    pub input_size: Option<[u32; 2]>,
    pub output_format: OutputFormat,
    pub names: Option<Vec<String>>,
    pub num_classes: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Device {
    Auto,
    Cpu,
    Cuda,
    Coreml,
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComputeUnits {
    CpuAndGpu,
    All,
    CpuAndNeuralEngine,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Runtime {
    pub device: Device,
    #[serde(default)]
    pub interactive: bool,
    #[serde(default = "default_log_level")]
    pub log_level: String,
    pub device_id: i32,
    pub allow_cpu_fallback: bool,
    pub intra_threads: usize,
    pub coreml_compute_units: ComputeUnits,
    pub library_path: Option<PathBuf>,
    pub coreml_cache_directory: Option<PathBuf>,
    pub profiling_path: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputKind {
    Image,
    Directory,
    Video,
    Camera,
    Stream,
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CameraFormat {
    Auto,
    Avfoundation,
    Dshow,
    V4l2,
}

#[derive(Debug, Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RtspTransport {
    #[default]
    Tcp,
    Udp,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Input {
    pub kind: InputKind,
    pub source: String,
    pub recursive: bool,
    pub frame_stride: u64,
    pub max_frames: Option<u64>,
    pub fps: Option<f64>,
    #[serde(default)]
    pub rtsp_transport: RtspTransport,
    pub timeout_seconds: u32,
    pub camera_format: CameraFormat,
    pub camera_size: [u32; 2],
    pub camera_fps: f64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Postprocess {
    pub confidence: f32,
    pub iou: f32,
    pub max_detections: usize,
    pub classes: Vec<usize>,
    pub agnostic_nms: bool,
    pub mask_threshold: f32,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Output {
    pub directory: PathBuf,
    pub save_json: bool,
    pub save_images: bool,
    pub save_video: bool,
    pub preview: bool,
    pub mask_alpha: f32,
    pub ffmpeg: PathBuf,
    pub ffprobe: PathBuf,
    pub ffplay: PathBuf,
}

impl Config {
    pub fn load(path: &Path) -> Result<Self> {
        let path = path
            .canonicalize()
            .with_context(|| format!("找不到設定檔：{}", path.display()))?;
        let mut config: Self = serde_yaml_ng::from_str(&fs::read_to_string(&path)?)
            .context("YAML 設定格式或欄位不正確")?;
        let base = path.parent().context("設定檔沒有父目錄")?;
        config.model.path = resolve(base, &config.model.path);
        config.output.directory = resolve(base, &config.output.directory);
        if let Some(lib) = &mut config.runtime.library_path {
            *lib = resolve(base, lib);
        }
        if matches!(
            config.input.kind,
            InputKind::Image | InputKind::Directory | InputKind::Video
        ) {
            config.input.source = resolve(base, Path::new(&config.input.source))
                .to_string_lossy()
                .into_owned();
        }
        if let Some(cache) = &mut config.runtime.coreml_cache_directory {
            *cache = resolve(base, cache);
        }
        if let Some(profile) = &mut config.runtime.profiling_path {
            *profile = resolve(base, profile);
        }
        config.validate()?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.input.source.trim().is_empty(),
            "input.source 不可為空"
        );
        ensure!(
            self.model
                .path
                .extension()
                .is_some_and(|s| s.eq_ignore_ascii_case("onnx")),
            "只接受 .onnx 模型；請先從 .pt 匯出"
        );
        ensure!(self.input.frame_stride > 0, "frame_stride 必須大於 0");
        ensure!(
            self.input.max_frames != Some(0),
            "max_frames 必須大於 0 或 null"
        );
        if let Some(fps) = self.input.fps {
            ensure!(
                fps.is_finite() && fps > 0.0 && fps <= 1000.0,
                "fps 必須大於 0 且不超過 1000，或設為 null 沿用來源"
            );
        }
        ensure!(self.input.timeout_seconds > 0, "timeout_seconds 必須大於 0");
        ensure!(
            self.input.camera_size.iter().all(|&v| v > 0),
            "camera_size 必須大於 0"
        );
        ensure!(
            self.input.camera_fps.is_finite() && self.input.camera_fps > 0.0,
            "camera_fps 必須大於 0"
        );
        ensure!(self.runtime.device_id >= 0, "device_id 不可小於 0");
        ensure!(
            self.postprocess.max_detections > 0,
            "max_detections 必須大於 0"
        );
        for (name, v) in [
            ("confidence", self.postprocess.confidence),
            ("iou", self.postprocess.iou),
            ("mask_alpha", self.output.mask_alpha),
        ] {
            ensure!(
                v.is_finite() && (0.0..=1.0).contains(&v),
                "{name} 必須介於 0 與 1"
            );
        }
        ensure!(
            self.postprocess.mask_threshold > 0.0 && self.postprocess.mask_threshold < 1.0,
            "mask_threshold 必須介於 0 與 1，不包含端點"
        );
        if let Some(size) = self.model.input_size {
            ensure!(
                size.iter().all(|&v| v > 0 && v <= 8192),
                "input_size 必須介於 1 與 8192"
            );
        }
        if let Some(n) = self.model.num_classes {
            ensure!(n > 0, "num_classes 必須大於 0");
        }
        if let Some(names) = &self.model.names {
            ensure!(!names.is_empty(), "names 不可為空");
            if let Some(n) = self.model.num_classes {
                ensure!(n == names.len(), "num_classes 與 names 數量不一致");
            }
        }
        ensure!(
            !self.output.save_video
                || matches!(
                    self.input.kind,
                    InputKind::Video | InputKind::Camera | InputKind::Stream
                ),
            "save_video 只支援影片、攝影機或串流輸入"
        );
        Ok(())
    }
}

pub(crate) fn resolve(base: &Path, path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_owned()
    } else {
        base.join(path)
    }
}

fn default_log_level() -> String {
    "info".into()
}
