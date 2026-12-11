use crate::config::{
    CameraFormat, Config, Input, InputKind, Model, Output, Postprocess, RtspTransport, Runtime,
    resolve,
};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MainConfig {
    pub model: Model,
    pub runtime: Runtime,
    pub input: MainInput,
    pub tcp: TcpConfig,
    pub log_enabled: bool,
    #[serde(default = "default_postprocess")]
    pub postprocess: Postprocess,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TcpConfig {
    pub host: String,
    pub port: u16,
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    File,
    Rtsp,
    Usb,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MainInput {
    pub mode: Mode,
    #[serde(default)]
    pub source: String,
    pub usb: Option<UsbDevices>,
    #[serde(default = "default_size")]
    pub camera_size: [u32; 2],
    #[serde(default = "default_camera_fps")]
    pub camera_fps: f64,
    pub fps: Option<f64>,
    #[serde(default)]
    pub rtsp_transport: RtspTransport,
    #[serde(default = "default_timeout")]
    pub timeout_seconds: u32,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UsbDevices {
    pub macos: Option<String>,
    pub windows: Option<String>,
    pub linux: Option<String>,
}

impl MainConfig {
    pub fn load(path: &Path) -> Result<(Self, Config)> {
        let path = path.canonicalize().context("找不到 main 的 config.yaml")?;
        let mut settings: Self = serde_yaml_ng::from_str(&fs::read_to_string(&path)?)
            .context("main config.yaml 欄位或格式不正確")?;
        let base = path.parent().context("設定檔沒有父目錄")?;
        ensure!(!settings.tcp.host.trim().is_empty(), "tcp.host 不可為空");
        ensure!(settings.tcp.port > 0, "tcp.port 必須介於 1 與 65535");
        settings.model.path = resolve(base, &settings.model.path);
        for value in [
            &mut settings.runtime.library_path,
            &mut settings.runtime.coreml_cache_directory,
        ] {
            if let Some(value) = value.as_mut() {
                *value = resolve(base, value);
            }
        }
        ensure!(
            !settings.runtime.interactive,
            "main 不支援互動預覽，請使用 preview"
        );
        ensure!(
            settings.runtime.profiling_path.is_none(),
            "main 不產生 profiling 檔，請使用 preview"
        );
        settings.runtime.log_level = if settings.log_enabled { "info" } else { "off" }.into();
        let (kind, source) = match settings.input.mode {
            Mode::Rtsp => {
                ensure!(
                    settings.input.source.starts_with("rtsp://")
                        || settings.input.source.starts_with("rtsps://"),
                    "rtsp 模式的 source 必須是 rtsp:// 或 rtsps:// URL"
                );
                (InputKind::Stream, settings.input.source.clone())
            }
            Mode::File => {
                let source = resolve(base, Path::new(&settings.input.source));
                ensure!(
                    !settings.input.source.trim().is_empty(),
                    "file 模式的 source 不可為空"
                );
                let image = source.extension().is_some_and(|ext| {
                    ["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff"]
                        .iter()
                        .any(|name| ext.eq_ignore_ascii_case(name))
                });
                (
                    if image {
                        InputKind::Image
                    } else {
                        InputKind::Video
                    },
                    source.to_string_lossy().into_owned(),
                )
            }
            Mode::Usb => {
                let devices = settings
                    .input
                    .usb
                    .as_ref()
                    .context("usb 模式需要 input.usb 裝置設定")?;
                let source = devices.for_platform(std::env::consts::OS)?;
                (InputKind::Camera, source)
            }
        };
        let config = Config {
            model: settings.model.clone(),
            runtime: settings.runtime.clone(),
            input: Input {
                kind,
                source,
                recursive: false,
                frame_stride: 1,
                max_frames: None,
                fps: settings.input.fps,
                rtsp_transport: settings.input.rtsp_transport,
                timeout_seconds: settings.input.timeout_seconds,
                camera_format: CameraFormat::Auto,
                camera_size: settings.input.camera_size,
                camera_fps: settings.input.camera_fps,
            },
            postprocess: settings.postprocess.clone(),
            output: Output {
                directory: PathBuf::new(),
                save_json: false,
                save_images: false,
                save_video: false,
                preview: false,
                mask_alpha: 0.4,
                ffmpeg: "ffmpeg".into(),
                ffprobe: "ffprobe".into(),
                ffplay: "ffplay".into(),
            },
        };
        config.validate()?;
        Ok((settings, config))
    }
}

impl UsbDevices {
    pub fn for_platform(&self, platform: &str) -> Result<String> {
        let value = match platform {
            "macos" => &self.macos,
            "windows" => &self.windows,
            "linux" => &self.linux,
            _ => anyhow::bail!("不支援的攝影機平台：{platform}"),
        }
        .as_deref()
        .context("請設定目前作業系統的 input.usb 裝置")?
        .trim();
        ensure!(!value.is_empty(), "USB 影像裝置不可為空");
        let upper = value.to_ascii_uppercase();
        ensure!(
            !(upper.starts_with("COM") && upper[3..].parse::<u32>().is_ok()),
            "{value} 是序列埠，請指定 USB 影像裝置，而非 COM 埠"
        );
        Ok(match platform {
            "windows" if !value.starts_with("video=") => format!("video={value}"),
            "macos" if !value.contains(':') => format!("{value}:none"),
            _ => value.into(),
        })
    }
}

fn default_size() -> [u32; 2] {
    [1280, 720]
}
fn default_camera_fps() -> f64 {
    30.0
}
fn default_timeout() -> u32 {
    10
}
fn default_postprocess() -> Postprocess {
    Postprocess {
        confidence: 0.25,
        iou: 0.7,
        max_detections: 300,
        classes: vec![],
        agnostic_nms: false,
        mask_threshold: 0.5,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn usb_devices_match_each_platform_and_reject_serial_ports() {
        let devices = UsbDevices {
            macos: Some("0".into()),
            windows: Some("USB Video".into()),
            linux: Some("/dev/video2".into()),
        };
        assert_eq!(devices.for_platform("macos").unwrap(), "0:none");
        assert_eq!(devices.for_platform("windows").unwrap(), "video=USB Video");
        assert_eq!(devices.for_platform("linux").unwrap(), "/dev/video2");
        let invalid = UsbDevices {
            macos: None,
            linux: None,
            windows: Some("COM1".into()),
        };
        assert!(invalid.for_platform("windows").is_err());
        assert!(invalid.for_platform("macos").is_err());
    }
}
