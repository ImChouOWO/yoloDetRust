use crate::{
    config::{Config, Device, OutputFormat, Postprocess, Task},
    engine::{ModelInfo, RawTensor},
    postprocess::decode,
    preprocess::{Transform, prepare},
};
use image::{Rgb, RgbImage};

fn info(task: Task) -> ModelInfo {
    ModelInfo {
        model: "fixture.onnx".into(),
        task,
        input_size: [100, 100],
        names: vec!["a".into(), "b".into()],
        num_classes: 2,
        requested_device: Device::Cpu,
        selected_provider: Device::Cpu,
        inputs: vec![],
        outputs: vec![],
    }
}

fn settings() -> Postprocess {
    Postprocess {
        confidence: 0.25,
        iou: 0.5,
        max_detections: 300,
        classes: vec![],
        agnostic_nms: false,
        mask_threshold: 0.5,
    }
}

fn tensor(shape: &[usize], data: Vec<f32>) -> RawTensor {
    RawTensor {
        name: "output".into(),
        shape: shape.to_vec(),
        data,
    }
}

#[test]
fn letterbox_preserves_color_layout_and_restores_original_coordinates() {
    let image = RgbImage::from_pixel(4, 2, Rgb([255, 0, 128]));
    let (data, transform) = prepare(&image, [4, 4]);
    assert_eq!(transform.padding, [0, 1]);
    assert_eq!(
        transform.restore_box([0.0, 1.0, 4.0, 3.0]),
        [0.0, 0.0, 4.0, 2.0]
    );
    assert!((data[0] - 114.0 / 255.0).abs() < 1e-6);
    assert_eq!(data[4], 1.0);
    assert_eq!(data[16 + 4], 0.0);
    assert!((data[32 + 4] - 128.0 / 255.0).abs() < 1e-6);
}

#[test]
fn odd_letterbox_padding_restores_box() {
    let transform = Transform::new([300, 200], [640, 640]);
    assert_eq!(transform.padding, [0, 106]);
    let restored = transform.restore_box([0.0, 106.0, 640.0, 532.6667]);
    assert!((restored[3] - 200.0).abs() < 0.001);
}

#[test]
fn dense_nms_is_class_aware_and_uses_xywh() {
    // 三個重疊框：同類別第二個被抑制，不同類別第三個保留。
    let prediction = tensor(
        &[1, 6, 3],
        vec![
            50., 50., 50., 50., 50., 50., 40., 40., 40., 40., 40., 40., 0.9, 0.8, 0.1, 0.1, 0.1,
            0.95,
        ],
    );
    let transform = Transform::new([100, 100], [100, 100]);
    let result = decode(
        &[prediction],
        &info(Task::Detect),
        OutputFormat::Dense,
        &settings(),
        transform,
    )
    .unwrap();
    assert_eq!(result.len(), 2);
    assert_eq!(result[0].class_id, 1);
    assert_eq!(result[1].bbox, [30., 30., 70., 70.]);
}

#[test]
fn nms_free_keeps_overlaps_and_applies_class_filter_and_limit() {
    let make = || {
        tensor(
            &[1, 3, 6],
            vec![
                10., 10., 50., 50., 0.8, 0., 10., 10., 50., 50., 0.9, 0., 10., 10., 50., 50., 0.95,
                1.,
            ],
        )
    };
    let transform = Transform::new([100, 100], [100, 100]);
    let result = decode(
        &[make()],
        &info(Task::Detect),
        OutputFormat::End2end,
        &settings(),
        transform,
    )
    .unwrap();
    assert_eq!(result.len(), 3);
    let mut filtered = settings();
    filtered.classes = vec![0];
    filtered.max_detections = 1;
    let result = decode(
        &[make()],
        &info(Task::Detect),
        OutputFormat::End2end,
        &filtered,
        transform,
    )
    .unwrap();
    assert_eq!(result.len(), 1);
    assert_eq!(result[0].confidence, 0.9);
}

#[test]
fn segmentation_restores_cropped_mask_and_encodes_zero_first_rle() {
    let outputs = [
        tensor(&[1, 1, 7], vec![0., 25., 100., 75., 0.9, 0., 1.]),
        tensor(&[1, 1, 2, 2], vec![2.; 4]),
    ];
    let transform = Transform::new([100, 50], [100, 100]);
    let result = decode(
        &outputs,
        &info(Task::Segment),
        OutputFormat::End2end,
        &settings(),
        transform,
    )
    .unwrap();
    let mask = result[0].mask.as_ref().unwrap();
    assert_eq!(result[0].bbox, [0., 0., 100., 50.]);
    assert_eq!(mask.origin, [0, 0]);
    assert_eq!(mask.size, [100, 50]);
    assert_eq!(mask.counts, vec![0, 5000]);
}

#[test]
fn segmentation_negative_logits_are_background() {
    let outputs = [
        tensor(&[1, 1, 7], vec![10., 10., 20., 20., 0.9, 0., 1.]),
        tensor(&[1, 1, 2, 2], vec![-2.; 4]),
    ];
    let result = decode(
        &outputs,
        &info(Task::Segment),
        OutputFormat::End2end,
        &settings(),
        Transform::new([100, 100], [100, 100]),
    )
    .unwrap();
    assert_eq!(result[0].mask.as_ref().unwrap().counts, vec![100]);
}

#[test]
fn wrong_export_layout_returns_error() {
    let output = tensor(&[1, 5, 10], vec![0.; 50]);
    assert!(
        decode(
            &[output],
            &info(Task::Detect),
            OutputFormat::End2end,
            &settings(),
            Transform::new([100, 100], [100, 100])
        )
        .is_err()
    );
}

#[test]
fn config_rejects_misspelled_fields_and_invalid_stride() {
    let sample = include_str!("preview_conf.example.yaml");
    let config: Config = serde_yaml_ng::from_str(sample).unwrap();
    config.validate().unwrap();
    assert!(
        serde_yaml_ng::from_str::<Config>(&sample.replace("confidence:", "confidance:")).is_err()
    );
    let mut invalid = config;
    invalid.input.frame_stride = 0;
    assert!(invalid.validate().is_err());
}

#[test]
fn resize_uses_half_pixel_bilinear_without_downsampling_blur() {
    let image = RgbImage::from_fn(4, 4, |x, _| {
        if x == 0 {
            Rgb([255, 255, 255])
        } else {
            Rgb([0, 0, 0])
        }
    });
    let (data, _) = prepare(&image, [1, 1]);
    assert_eq!(data, vec![0., 0., 0.]);
}

#[test]
fn playback_controls_accept_explicit_on_off_and_toggle() {
    use crate::control::{Command, parse};
    assert_eq!(parse(" v "), Some(Command::TogglePreview));
    assert_eq!(parse("PREVIEW ON"), Some(Command::PreviewOn));
    assert_eq!(parse("preview off"), Some(Command::PreviewOff));
    assert_eq!(parse("q"), Some(Command::Stop));
    assert_eq!(parse(""), None);
}

#[test]
fn frame_rate_defaults_to_source_and_rejects_invalid_values() {
    let mut config: Config =
        serde_yaml_ng::from_str(include_str!("preview_conf.example.yaml")).unwrap();
    assert!(config.input.fps.is_none());
    assert!(config.input.max_frames.is_none());
    for fps in [0.0, -1.0, f64::NAN, f64::INFINITY, 1001.0] {
        config.input.fps = Some(fps);
        assert!(config.validate().is_err());
    }
    config.input.fps = Some(29.97);
    config.validate().unwrap();
}
