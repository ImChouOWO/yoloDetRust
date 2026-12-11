use crate::{
    config::{OutputFormat, Postprocess, Task},
    engine::{ModelInfo, RawTensor},
    preprocess::Transform,
    result::{Detection, Mask},
};
use anyhow::{Result, ensure};

struct Candidate {
    bbox: [f32; 4],
    score: f32,
    class_id: usize,
    coefficients: Vec<f32>,
}

pub fn decode(
    outputs: &[RawTensor],
    info: &ModelInfo,
    format: OutputFormat,
    settings: &Postprocess,
    transform: Transform,
) -> Result<Vec<Detection>> {
    let predictions: Vec<_> = outputs.iter().filter(|t| t.shape.len() == 3).collect();
    ensure!(
        predictions.len() == 1,
        "預期單一三維預測輸出，實際：{:?}",
        outputs
            .iter()
            .map(|t| (&t.name, &t.shape))
            .collect::<Vec<_>>()
    );
    let prediction = predictions[0];
    let proto = if info.task == Task::Segment {
        let protos: Vec<_> = outputs.iter().filter(|t| t.shape.len() == 4).collect();
        ensure!(
            protos.len() == 1 && outputs.len() == 2,
            "segment 需要 predictions 與 [1,M,H,W] prototypes 兩個輸出"
        );
        ensure!(
            protos[0].shape[0] == 1 && protos[0].shape[1..].iter().all(|&n| n > 0),
            "無效的 prototypes shape"
        );
        Some(protos[0])
    } else {
        ensure!(outputs.len() == 1, "detect 預期只有一個輸出");
        None
    };
    let masks = proto.map_or(0, |p| p.shape[1]);
    let expected = match format {
        OutputFormat::End2end => 6 + masks,
        OutputFormat::Dense => 4 + info.num_classes + masks,
    };
    let shape = &prediction.shape;
    ensure!(shape[0] == 1, "只支援 batch=1");
    let (rows, columns) = match format {
        OutputFormat::End2end => (shape[1], shape[2]),
        OutputFormat::Dense => (shape[2], shape[1]),
    };
    ensure!(
        columns == expected,
        "output_format={format:?} 預期 {expected} 通道，實際 {shape:?}；請檢查匯出 head、類別數與設定"
    );
    ensure!(
        prediction.data.len() == rows * columns,
        "預測輸出長度不一致"
    );
    let at = |row: usize, column: usize| match format {
        OutputFormat::End2end => prediction.data[row * columns + column],
        OutputFormat::Dense => prediction.data[column * rows + row],
    };
    let mut candidates = Vec::new();
    for row in 0..rows {
        let (score, class_id, extra) = match format {
            OutputFormat::End2end => {
                let id = at(row, 5);
                if !id.is_finite() || id < 0.0 || id.fract() != 0.0 {
                    continue;
                }
                (at(row, 4), id as usize, 6)
            }
            OutputFormat::Dense => {
                let (id, score) = (0..info.num_classes)
                    .map(|id| (id, at(row, 4 + id)))
                    .filter(|(_, score)| score.is_finite())
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .unwrap_or((0, 0.0));
                (score, id, 4 + info.num_classes)
            }
        };
        if !score.is_finite() || score < settings.confidence || class_id >= info.num_classes {
            continue;
        }
        if !settings.classes.is_empty() && !settings.classes.contains(&class_id) {
            continue;
        }
        let mut bbox = [at(row, 0), at(row, 1), at(row, 2), at(row, 3)];
        if !bbox.iter().all(|v| v.is_finite()) {
            continue;
        }
        if format == OutputFormat::Dense {
            let [cx, cy, w, h] = bbox;
            bbox = [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0];
        }
        if bbox[2] <= bbox[0] || bbox[3] <= bbox[1] {
            continue;
        }
        let coefficients: Vec<_> = (extra..columns).map(|c| at(row, c)).collect();
        ensure!(
            coefficients.iter().all(|v| v.is_finite()),
            "遮罩係數包含非有限數值"
        );
        candidates.push(Candidate {
            bbox,
            score,
            class_id,
            coefficients,
        });
    }
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<Candidate> = Vec::new();
    for candidate in candidates {
        if format == OutputFormat::Dense
            && kept.iter().any(|k| {
                (settings.agnostic_nms || candidate.class_id == k.class_id)
                    && iou(candidate.bbox, k.bbox) > settings.iou
            })
        {
            continue;
        }
        kept.push(candidate);
        if kept.len() == settings.max_detections {
            break;
        }
    }
    kept.into_iter()
        .filter_map(|candidate| {
            let bbox = transform.restore_box(candidate.bbox);
            if bbox[2] <= bbox[0] || bbox[3] <= bbox[1] {
                return None;
            }
            Some((|| {
                Ok(Detection {
                    class_id: candidate.class_id,
                    class_name: info
                        .names
                        .get(candidate.class_id)
                        .cloned()
                        .unwrap_or_else(|| candidate.class_id.to_string()),
                    confidence: candidate.score,
                    bbox,
                    mask: proto
                        .map(|p| {
                            reconstruct_mask(
                                p,
                                &candidate.coefficients,
                                bbox,
                                transform,
                                settings.mask_threshold,
                            )
                        })
                        .transpose()?,
                })
            })())
        })
        .collect()
}

fn iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let overlap =
        (a[2].min(b[2]) - a[0].max(b[0])).max(0.0) * (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let area = |r: [f32; 4]| (r[2] - r[0]).max(0.0) * (r[3] - r[1]).max(0.0);
    overlap / (area(a) + area(b) - overlap).max(f32::EPSILON)
}

fn reconstruct_mask(
    proto: &RawTensor,
    coefficients: &[f32],
    bbox: [f32; 4],
    transform: Transform,
    threshold: f32,
) -> Result<Mask> {
    let [_, channels, height, width]: [usize; 4] = proto.shape.as_slice().try_into()?;
    ensure!(
        coefficients.len() == channels && proto.data.len() == channels * height * width,
        "遮罩 prototype 與係數不一致"
    );
    let mut logits = vec![0.0_f32; width * height];
    for (channel, &coefficient) in coefficients.iter().enumerate() {
        for (out, &value) in logits
            .iter_mut()
            .zip(&proto.data[channel * width * height..(channel + 1) * width * height])
        {
            *out += coefficient * value;
        }
    }
    ensure!(
        logits.iter().all(|v| v.is_finite()),
        "遮罩 prototype 包含非有限數值"
    );
    let [x1, y1, x2, y2] = bbox;
    let origin = [x1.floor() as u32, y1.floor() as u32];
    let size = [x2.ceil() as u32 - origin[0], y2.ceil() as u32 - origin[1]];
    let logit_threshold = (threshold / (1.0 - threshold)).ln();
    let mut counts = vec![];
    let (mut previous, mut run) = (false, 0u32);
    // 在原圖像素中心取樣 logits；先去除 Letterbox 的座標影響，再套用信心門檻。
    for y in origin[1]..origin[1] + size[1] {
        for x in origin[0]..origin[0] + size[0] {
            let px = ((x as f32 + 0.5) * transform.resized[0] as f32
                / transform.original[0] as f32
                + transform.padding[0] as f32)
                * width as f32
                / transform.input[0] as f32
                - 0.5;
            let py = ((y as f32 + 0.5) * transform.resized[1] as f32
                / transform.original[1] as f32
                + transform.padding[1] as f32)
                * height as f32
                / transform.input[1] as f32
                - 0.5;
            let foreground = x as f32 >= x1
                && (x as f32) < x2
                && y as f32 >= y1
                && (y as f32) < y2
                && bilinear(&logits, width, height, px, py) > logit_threshold;
            if foreground == previous {
                run = run
                    .checked_add(1)
                    .ok_or_else(|| anyhow::anyhow!("遮罩過大"))?;
            } else {
                counts.push(run);
                run = 1;
                previous = foreground;
            }
        }
    }
    counts.push(run);
    Ok(Mask {
        origin,
        size,
        counts,
    })
}

fn bilinear(values: &[f32], width: usize, height: usize, x: f32, y: f32) -> f32 {
    let x = x.clamp(0.0, (width - 1) as f32);
    let y = y.clamp(0.0, (height - 1) as f32);
    let (x0, y0) = (x.floor() as usize, y.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(width - 1), (y0 + 1).min(height - 1));
    let (dx, dy) = (x - x0 as f32, y - y0 as f32);
    (values[y0 * width + x0] * (1.0 - dx) + values[y0 * width + x1] * dx) * (1.0 - dy)
        + (values[y1 * width + x0] * (1.0 - dx) + values[y1 * width + x1] * dx) * dy
}
