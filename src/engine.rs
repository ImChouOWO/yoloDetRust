use crate::config::{Config, Device, Model, Runtime, Task};
use anyhow::{Context, Result, bail, ensure};
use ort::{
    environment::Environment,
    session::Session,
    value::{Tensor, TensorElementType, ValueType},
};
use serde::Serialize;
use std::{collections::BTreeMap, path::Path};

#[derive(Debug)]
pub struct RawTensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

#[derive(Debug, Serialize)]
pub struct ModelInfo {
    pub model: String,
    pub task: Task,
    pub input_size: [u32; 2],
    pub names: Vec<String>,
    pub num_classes: usize,
    pub requested_device: Device,
    pub selected_provider: Device,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
}

pub struct Engine {
    session: Session,
    pub info: ModelInfo,
    _environment: Environment,
}

impl Engine {
    pub fn new(config: &Config) -> Result<Self> {
        ensure!(
            config.model.path.is_file(),
            "找不到模型：{}。請先將 YOLO26 匯出成 ONNX 並放入 src/weights",
            config.model.path.display()
        );
        let runtime = &config.runtime;
        let environment = if let Some(path) = &runtime.library_path {
            ort::init_from(path)
                .with_context(|| format!("無法載入 ONNX Runtime：{}", path.display()))?
        } else if let Some(path) = std::env::var_os("ORT_DYLIB_PATH") {
            ort::init_from(path).context("無法載入 ORT_DYLIB_PATH 指定的 ONNX Runtime")?
        } else {
            bail!("請在 runtime.library_path 或 ORT_DYLIB_PATH 指定 ONNX Runtime 1.22+ 動態函式庫");
        }
        .with_name("yolo-det-rust")
        .build()?;
        let requested = match runtime.device {
            Device::Auto if cfg!(target_os = "macos") => Device::Coreml,
            Device::Auto if cfg!(any(target_os = "linux", target_os = "windows")) => Device::Cuda,
            Device::Auto => Device::Cpu,
            device => device,
        };
        let (session, selected) =
            match create_session(&environment, runtime, &config.model.path, requested) {
                Ok(session) => (session, requested),
                Err(error) if runtime.allow_cpu_fallback && requested != Device::Cpu => {
                    tracing::warn!("{requested:?} 無法使用，改用 CPU：{error:#}");
                    (
                        create_session(&environment, runtime, &config.model.path, Device::Cpu)?,
                        Device::Cpu,
                    )
                }
                Err(error) => return Err(error).context("推論後端建立失敗；未允許自動改用 CPU"),
            };
        let info = inspect(&session, &config.model, runtime.device, selected)?;
        ensure!(
            config
                .postprocess
                .classes
                .iter()
                .all(|&id| id < info.num_classes),
            "postprocess.classes 包含超出模型類別數的 ID"
        );
        tracing::info!(provider = ?selected, task = ?info.task, size = ?info.input_size, "模型載入完成；部分算子仍可能由 CPU 執行");
        Ok(Self {
            session,
            info,
            _environment: environment,
        })
    }

    pub fn end_profiling(&mut self) -> Result<String> {
        Ok(self.session.end_profiling()?)
    }

    pub fn infer(&mut self, data: Vec<f32>) -> Result<Vec<RawTensor>> {
        let [width, height] = self.info.input_size;
        let tensor = Tensor::from_array((
            [1usize, 3, height as usize, width as usize],
            data.into_boxed_slice(),
        ))?;
        let outputs = self.session.run(ort::inputs![tensor])?;
        outputs
            .iter()
            .map(|(name, value)| {
                let (shape, data) = value
                    .try_extract_tensor::<f32>()
                    .with_context(|| format!("輸出 {name} 必須為 float32"))?;
                Ok(RawTensor {
                    name: name.to_string(),
                    shape: shape.iter().map(|&v| v as usize).collect(),
                    data: data.to_vec(),
                })
            })
            .collect()
    }
}

fn create_session(
    environment: &Environment,
    runtime: &Runtime,
    path: &Path,
    device: Device,
) -> Result<Session> {
    let mut builder = Session::builder(environment)?;
    if runtime.intra_threads > 0 {
        builder = builder
            .with_intra_threads(runtime.intra_threads)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
    }
    if let Some(path) = &runtime.profiling_path {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        builder = builder
            .with_profiling(path)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
    }
    match device {
        Device::Cuda => {
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            {
                builder = builder
                    .with_execution_providers([ort::ep::CUDA::default()
                        .with_device_id(runtime.device_id)
                        .build()
                        .error_on_failure()])
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
            }
            #[cfg(not(any(target_os = "linux", target_os = "windows")))]
            bail!("CUDA 僅提供於 Linux／Windows，macOS 請選 coreml");
        }
        Device::Coreml => {
            #[cfg(target_os = "macos")]
            {
                use ort::ep::coreml::{ComputeUnits, ModelFormat};
                let units = match runtime.coreml_compute_units {
                    crate::config::ComputeUnits::CpuAndGpu => ComputeUnits::CPUAndGPU,
                    crate::config::ComputeUnits::All => ComputeUnits::All,
                    crate::config::ComputeUnits::CpuAndNeuralEngine => {
                        ComputeUnits::CPUAndNeuralEngine
                    }
                };
                let mut provider = ort::ep::CoreML::default()
                    .with_compute_units(units)
                    .with_model_format(ModelFormat::MLProgram);
                if let Some(directory) = &runtime.coreml_cache_directory {
                    std::fs::create_dir_all(directory)?;
                    provider = provider.with_model_cache_dir(directory.display());
                }
                builder = builder
                    .with_execution_providers([provider.build().error_on_failure()])
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
            }
            #[cfg(not(target_os = "macos"))]
            bail!("Core ML 僅提供於 macOS");
        }
        Device::Cpu => {}
        Device::Auto => bail!("內部錯誤：未解析 auto 裝置"),
    }
    builder
        .commit_from_file(path)
        .context("載入模型失敗，請檢查 ONNX 算子及後端相容性")
}

fn inspect(
    session: &Session,
    config: &Model,
    requested: Device,
    selected: Device,
) -> Result<ModelInfo> {
    ensure!(session.inputs().len() == 1, "僅接受單一 NCHW 影像輸入");
    let ValueType::Tensor { ty, shape, .. } = session.inputs()[0].dtype() else {
        bail!("模型輸入必須為 Tensor")
    };
    ensure!(
        *ty == TensorElementType::Float32,
        "目前支援 float32 輸入；可用內部 FP16／INT8 且 I/O 為 FP32 的模型"
    );
    ensure!(
        shape.len() == 4 && (shape[0] == 1 || shape[0] == -1) && (shape[1] == 3 || shape[1] == -1),
        "輸入必須為 [1,3,H,W] 或對應動態尺寸，實際：{shape:?}"
    );
    let metadata = session.metadata()?;
    let task = match (config.task, metadata.custom("task").as_deref()) {
        (Task::Auto, Some("detect")) => Task::Detect,
        (Task::Auto, Some("segment")) => Task::Segment,
        (Task::Auto, task) => {
            bail!("目前支援 detect／segment；metadata task={task:?}，必要時指定 model.task")
        }
        (task, Some(name)) => {
            ensure!(
                matches!(
                    (task, name),
                    (Task::Detect, "detect") | (Task::Segment, "segment")
                ),
                "設定任務與模型 metadata 不一致：{task:?} / {name}"
            );
            task
        }
        (task, None) => task,
    };
    let names = if let Some(names) = &config.names {
        names.clone()
    } else if let Some(raw) = metadata.custom("names") {
        parse_names(&raw).context("無法解析 names metadata，請設定 model.names")?
    } else {
        vec![]
    };
    let num_classes = config.num_classes.unwrap_or(names.len());
    ensure!(
        num_classes > 0,
        "找不到類別資訊，請指定 model.names 或 model.num_classes"
    );
    ensure!(
        names.is_empty() || names.len() == num_classes,
        "names 與 num_classes 不一致"
    );
    let metadata_size = metadata
        .custom("imgsz")
        .and_then(|raw| serde_yaml_ng::from_str::<[u32; 2]>(&raw).ok())
        .map(|[h, w]| [w, h]);
    let size = config
        .input_size
        .or_else(|| {
            if shape[2] > 0 && shape[3] > 0 {
                Some([shape[3] as u32, shape[2] as u32])
            } else {
                metadata_size
            }
        })
        .context("動態模型需要設定 model.input_size 或 imgsz metadata")?;
    ensure!(
        size.iter().all(|&v| v > 0 && v <= 8192),
        "模型輸入尺寸必須介於 1 與 8192"
    );
    ensure!(
        (shape[2] < 0 || shape[2] == size[1] as i64)
            && (shape[3] < 0 || shape[3] == size[0] as i64),
        "設定 input_size={size:?} 與固定模型輸入 {shape:?} 不一致"
    );
    Ok(ModelInfo {
        model: config.path.display().to_string(),
        task,
        input_size: size,
        names,
        num_classes,
        requested_device: requested,
        selected_provider: selected,
        inputs: session
            .inputs()
            .iter()
            .map(|v| format!("{}: {:?}", v.name(), v.dtype()))
            .collect(),
        outputs: session
            .outputs()
            .iter()
            .map(|v| format!("{}: {:?}", v.name(), v.dtype()))
            .collect(),
    })
}

fn parse_names(raw: &str) -> Result<Vec<String>> {
    if let Ok(names) = serde_yaml_ng::from_str::<Vec<String>>(raw) {
        return Ok(names);
    }
    let names: BTreeMap<usize, String> = serde_yaml_ng::from_str(raw)?;
    ensure!(
        names.keys().copied().eq(0..names.len()),
        "類別 ID 必須從 0 連續編號"
    );
    Ok(names.into_values().collect())
}
