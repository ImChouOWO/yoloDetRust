use crate::config::{CameraFormat, Config, Input, InputKind, RtspTransport};
use anyhow::{Context, Result, ensure};
use image::RgbImage;
use serde::Deserialize;
use std::{
    fs,
    io::{self, Read, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
};

pub struct Frame {
    pub read_time: std::time::SystemTime,
    pub image: RgbImage,
    pub source: String,
    pub index: u64,
    pub nominal_timestamp_ms: Option<f64>,
}

pub enum Source {
    Images { paths: Vec<PathBuf>, cursor: usize },
    Media(Decoder),
}

impl Source {
    pub fn open(config: &Config) -> Result<Self> {
        let input = &config.input;
        match input.kind {
            InputKind::Image => {
                ensure!(
                    Path::new(&input.source).is_file(),
                    "圖片不存在：{}",
                    input.source
                );
                Ok(Self::Images {
                    paths: vec![PathBuf::from(&input.source)],
                    cursor: 0,
                })
            }
            InputKind::Directory => {
                let mut paths = vec![];
                collect_images(Path::new(&input.source), input.recursive, &mut paths)?;
                paths.sort();
                ensure!(!paths.is_empty(), "資料夾內沒有可讀取的圖片");
                Ok(Self::Images { paths, cursor: 0 })
            }
            _ => Ok(Self::Media(Decoder::open(config)?)),
        }
    }

    pub fn fps(&self) -> Option<f64> {
        match self {
            Self::Images { .. } => None,
            Self::Media(decoder) => decoder.fps,
        }
    }

    pub fn original_fps(&self) -> Option<f64> {
        match self {
            Self::Images { .. } => None,
            Self::Media(decoder) => decoder.original_fps,
        }
    }

    pub fn next_frame(&mut self) -> Result<Option<Frame>> {
        match self {
            Self::Images { paths, cursor } => {
                let Some(path) = paths.get(*cursor) else {
                    return Ok(None);
                };
                let image = image::open(path)
                    .with_context(|| format!("無法讀取圖片：{}", path.display()))?
                    .to_rgb8();
                let frame = Frame {
                    read_time: std::time::SystemTime::now(),
                    image,
                    source: path.display().to_string(),
                    index: *cursor as u64,
                    nominal_timestamp_ms: None,
                };
                *cursor += 1;
                Ok(Some(frame))
            }
            Self::Media(decoder) => decoder.next_frame(),
        }
    }
}

fn collect_images(path: &Path, recursive: bool, paths: &mut Vec<PathBuf>) -> Result<()> {
    for entry in
        fs::read_dir(path).with_context(|| format!("無法開啟資料夾：{}", path.display()))?
    {
        let entry = entry?;
        let kind = entry.file_type()?;
        if kind.is_dir() && recursive {
            collect_images(&entry.path(), true, paths)?;
        }
        if kind.is_file()
            && entry.path().extension().is_some_and(|ext| {
                ["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff"]
                    .iter()
                    .any(|s| ext.eq_ignore_ascii_case(s))
            })
        {
            paths.push(entry.path());
        }
    }
    Ok(())
}

pub struct Decoder {
    child: Child,
    stdout: ChildStdout,
    size: [u32; 2],
    fps: Option<f64>,
    original_fps: Option<f64>,
    source: String,
    index: u64,
    ended: bool,
}

#[derive(Deserialize)]
struct Probe {
    streams: Vec<VideoStream>,
}
#[derive(Deserialize)]
struct VideoStream {
    width: u32,
    height: u32,
    #[serde(default)]
    avg_frame_rate: String,
    #[serde(default)]
    r_frame_rate: String,
}

impl Decoder {
    fn open(config: &Config) -> Result<Self> {
        let input = &config.input;
        let (size, fps) = if input.kind == InputKind::Camera {
            (input.camera_size, Some(input.camera_fps))
        } else {
            let mut command = Command::new(&config.output.ffprobe);
            command.args(["-v", "error"]);
            stream_options(&mut command, input);
            let probe = command
                .args([
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=width,height,avg_frame_rate,r_frame_rate",
                    "-of",
                    "json",
                    &input.source,
                ])
                .output()
                .context("無法執行 ffprobe；請安裝 FFmpeg 或設定 output.ffprobe")?;
            ensure!(
                probe.status.success(),
                "ffprobe 失敗：{}",
                String::from_utf8_lossy(&probe.stderr)
            );
            let parsed: Probe = serde_json::from_slice(&probe.stdout)?;
            let stream = parsed.streams.first().context("輸入沒有影像軌")?;
            let fps = parse_fps(&stream.avg_frame_rate).or_else(|| parse_fps(&stream.r_frame_rate));
            ([stream.width, stream.height], fps)
        };
        ensure!(
            size.iter().all(|&n| n > 0 && n <= 32768),
            "無效或過大的影像尺寸：{size:?}"
        );
        let mut command = Command::new(&config.output.ffmpeg);
        command.args(["-nostdin", "-v", "error"]);
        if input.kind == InputKind::Camera {
            let format = match input.camera_format {
                CameraFormat::Auto if cfg!(target_os = "macos") => "avfoundation",
                CameraFormat::Auto if cfg!(target_os = "windows") => "dshow",
                CameraFormat::Auto | CameraFormat::V4l2 => "v4l2",
                CameraFormat::Avfoundation => "avfoundation",
                CameraFormat::Dshow => "dshow",
            };
            command.args([
                "-f",
                format,
                "-video_size",
                &format!("{}x{}", size[0], size[1]),
                "-framerate",
                &input.camera_fps.to_string(),
            ]);
        }
        stream_options(&mut command, input);
        detach_signal_group(&mut command);
        command.args([
            "-noautorotate",
            "-i",
            &input.source,
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-dn",
        ]);
        if let Some(fps) = input.fps {
            command.args(["-vf", &format!("fps={fps}")]);
        }
        let original_fps = fps;
        let fps = input.fps.or(fps);
        let mut child = command
            .args([
                "-fps_mode",
                "passthrough",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .context("無法啟動 FFmpeg")?;
        let stdout = child.stdout.take().context("無法開啟 FFmpeg stdout")?;
        Ok(Self {
            child,
            stdout,
            size,
            fps,
            original_fps,
            source: input.source.clone(),
            index: 0,
            ended: false,
        })
    }

    fn next_frame(&mut self) -> Result<Option<Frame>> {
        if self.ended {
            return Ok(None);
        }
        let mut data = vec![0; self.size[0] as usize * self.size[1] as usize * 3];
        let mut filled = 0;
        while filled < data.len() {
            match self.stdout.read(&mut data[filled..]) {
                Ok(0) => {
                    self.ended = true;
                    let status = self.child.wait()?;
                    ensure!(status.success(), "FFmpeg 解碼失敗：{status}");
                    ensure!(filled == 0, "FFmpeg 輸出不完整的影格");
                    return Ok(None);
                }
                Ok(n) => filled += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e).context("FFmpeg 影格讀取失敗"),
            }
        }
        let frame = Frame {
            read_time: std::time::SystemTime::now(),
            image: RgbImage::from_raw(self.size[0], self.size[1], data)
                .context("RGB 影格尺寸不正確")?,
            source: self.source.clone(),
            index: self.index,
            nominal_timestamp_ms: self.fps.map(|fps| self.index as f64 * 1000.0 / fps),
        };
        self.index += 1;
        Ok(Some(frame))
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        if !self.ended {
            let _ = self.child.kill();
        }
        let _ = self.child.wait();
    }
}

fn parse_fps(raw: &str) -> Option<f64> {
    let (n, d) = raw.split_once('/')?;
    let rate = n.parse::<f64>().ok()? / d.parse::<f64>().ok()?;
    (rate.is_finite() && rate > 0.0).then_some(rate)
}

pub struct VideoSink {
    child: Child,
    stdin: Option<ChildStdin>,
    preview: bool,
    finished: bool,
    size: [u32; 2],
}

impl VideoSink {
    pub fn open(
        config: &Config,
        path: &Path,
        size: [u32; 2],
        fps: f64,
        preview: bool,
    ) -> Result<Self> {
        let mut command = Command::new(if preview {
            &config.output.ffplay
        } else {
            &config.output.ffmpeg
        });
        command.args(["-v", "error"]);
        if !preview {
            command.args(["-nostdin", "-n"]);
        }
        command.args([
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            &format!("{}x{}", size[0], size[1]),
            "-framerate",
            &fps.to_string(),
            "-i",
            "pipe:0",
        ]);
        if preview {
            command.args(["-autoexit", "-window_title", "YOLO"]);
        } else {
            command
                .args([
                    "-an",
                    "-vf",
                    "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                ])
                .arg(path);
        }
        detach_signal_group(&mut command);
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
            .spawn()
            .with_context(|| {
                if preview {
                    "無法啟動 FFplay"
                } else {
                    "無法啟動 FFmpeg 編碼器"
                }
            })?;
        let stdin = child.stdin.take().context("無法開啟影格輸出 pipe")?;
        Ok(Self {
            child,
            stdin: Some(stdin),
            preview,
            finished: false,
            size,
        })
    }

    pub fn size(&self) -> [u32; 2] {
        self.size
    }

    pub fn write(&mut self, image: &RgbImage) -> Result<bool> {
        ensure!(
            self.size == [image.width(), image.height()],
            "影片或預覽輸入尺寸在執行中改變"
        );
        if self.preview && self.child.try_wait()?.is_some() {
            return Ok(false);
        }
        if let Err(error) = self
            .stdin
            .as_mut()
            .context("輸出已關閉")?
            .write_all(image.as_raw())
        {
            if self.preview && error.kind() == io::ErrorKind::BrokenPipe {
                return Ok(false);
            }
            return Err(error).context("影格輸出失敗");
        }
        Ok(true)
    }

    pub fn finish(&mut self) -> Result<()> {
        self.stdin.take();
        if self.preview {
            let _ = self.child.kill();
        }
        let status = self.child.wait()?;
        self.finished = true;
        if !self.preview {
            ensure!(status.success(), "FFmpeg 編碼失敗：{status}");
        }
        Ok(())
    }
}

impl Drop for VideoSink {
    fn drop(&mut self) {
        if !self.finished {
            self.stdin.take();
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

fn detach_signal_group(command: &mut Command) {
    // 子程序獨立接收訊號，讓主程序在 Ctrl+C 後關閉 pipe，完成影片編碼收尾。
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0000_0200);
    }
}

fn stream_options(command: &mut Command, input: &Input) {
    if input.kind != InputKind::Stream {
        return;
    }
    command.args(["-analyzeduration", "1000000", "-probesize", "1000000"]);
    let timeout = (input.timeout_seconds as u64 * 1_000_000).to_string();
    if input.source.to_ascii_lowercase().starts_with("rtsp://")
        || input.source.to_ascii_lowercase().starts_with("rtsps://")
    {
        let transport = match input.rtsp_transport {
            RtspTransport::Tcp => "tcp",
            RtspTransport::Udp => "udp",
        };
        command.args(["-rtsp_transport", transport, "-timeout", &timeout]);
    } else {
        command.args(["-rw_timeout", &timeout]);
    }
}
