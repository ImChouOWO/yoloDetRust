use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct Mask {
    pub origin: [u32; 2],
    pub size: [u32; 2],
    // 裁切遮罩採 row-major、從背景開始計數；避免把整張遮罩寫成 JSON 像素矩陣。
    pub counts: Vec<u32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Detection {
    pub class_id: usize,
    pub class_name: String,
    pub confidence: f32,
    pub bbox: [f32; 4],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mask: Option<Mask>,
}

#[derive(Debug, Default, Serialize)]
pub struct Timings {
    pub read_ms: f64,
    pub wait_ms: f64,
    pub preprocess_ms: f64,
    pub inference_ms: f64,
    pub postprocess_ms: f64,
    pub render_ms: f64,
}

#[derive(Debug, Serialize)]
pub struct FrameResult {
    pub schema_version: u32,
    pub source: String,
    pub frame_index: u64,
    pub nominal_timestamp_ms: Option<f64>,
    pub image_size: [u32; 2],
    pub detections: Vec<Detection>,
    pub timings: Timings,
}
