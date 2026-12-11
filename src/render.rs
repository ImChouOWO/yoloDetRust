use crate::result::Detection;
use font8x8::{BASIC_FONTS, UnicodeFonts};
use image::{Rgb, RgbImage};

pub fn annotate(image: &mut RgbImage, detections: &[Detection], alpha: f32) {
    for detection in detections {
        let color = color(detection.class_id);
        if let Some(mask) = &detection.mask {
            let (mut offset, mut foreground) = (0u64, false);
            for &run in &mask.counts {
                if foreground {
                    for index in offset..offset + run as u64 {
                        let x = mask.origin[0] + (index % mask.size[0] as u64) as u32;
                        let y = mask.origin[1] + (index / mask.size[0] as u64) as u32;
                        if x < image.width() && y < image.height() {
                            let pixel = image.get_pixel_mut(x, y);
                            for c in 0..3 {
                                pixel[c] = (pixel[c] as f32 * (1.0 - alpha)
                                    + color[c] as f32 * alpha)
                                    .round() as u8;
                            }
                        }
                    }
                }
                offset += run as u64;
                foreground = !foreground;
            }
        }
    }
    for detection in detections {
        let color = color(detection.class_id);
        let [x1, y1, x2, y2] = detection.bbox.map(|v| v as u32);
        for thickness in 0..2 {
            for x in x1..x2 {
                put(image, x, y1 + thickness, color);
                put(image, x, y2.saturating_sub(1 + thickness), color);
            }
            for y in y1..y2 {
                put(image, x1 + thickness, y, color);
                put(image, x2.saturating_sub(1 + thickness), y, color);
            }
        }
        let label = format!("{} {:.2}", detection.class_name, detection.confidence);
        text(image, x1, y1.saturating_sub(10), &label, color);
    }
}

fn color(id: usize) -> Rgb<u8> {
    const COLORS: [[u8; 3]; 8] = [
        [0, 210, 255],
        [255, 110, 70],
        [80, 220, 120],
        [230, 180, 30],
        [190, 120, 255],
        [255, 90, 180],
        [80, 140, 255],
        [170, 220, 70],
    ];
    Rgb(COLORS[id % COLORS.len()])
}

fn put(image: &mut RgbImage, x: u32, y: u32, color: Rgb<u8>) {
    if x < image.width() && y < image.height() {
        image.put_pixel(x, y, color);
    }
}

fn text(image: &mut RgbImage, x: u32, y: u32, label: &str, color: Rgb<u8>) {
    for (index, character) in label.chars().enumerate() {
        let Some(glyph) = BASIC_FONTS.get(character).or_else(|| BASIC_FONTS.get('?')) else {
            continue;
        };
        let left = x as u64 + index as u64 * 8;
        if left + 8 > image.width() as u64 {
            break;
        }
        for (row, bits) in glyph.iter().enumerate() {
            for column in 0..8 {
                put(
                    image,
                    left as u32 + column,
                    y + row as u32,
                    if bits & (1 << column) != 0 {
                        Rgb([0, 0, 0])
                    } else {
                        color
                    },
                );
            }
        }
    }
}
