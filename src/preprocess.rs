use image::RgbImage;

#[derive(Debug, Clone, Copy)]
pub struct Transform {
    pub original: [u32; 2],
    pub input: [u32; 2],
    pub resized: [u32; 2],
    pub padding: [u32; 2],
    pub gain: f32,
}

impl Transform {
    pub fn new(original: [u32; 2], input: [u32; 2]) -> Self {
        let gain = (input[0] as f32 / original[0] as f32).min(input[1] as f32 / original[1] as f32);
        let resized = [
            (original[0] as f32 * gain).round_ties_even() as u32,
            (original[1] as f32 * gain).round_ties_even() as u32,
        ]
        .map(|v| v.max(1));
        let padding = [(input[0] - resized[0]) / 2, (input[1] - resized[1]) / 2];
        Self {
            original,
            input,
            resized,
            padding,
            gain,
        }
    }

    pub fn restore_box(&self, b: [f32; 4]) -> [f32; 4] {
        [
            ((b[0] - self.padding[0] as f32) / self.gain).clamp(0.0, self.original[0] as f32),
            ((b[1] - self.padding[1] as f32) / self.gain).clamp(0.0, self.original[1] as f32),
            ((b[2] - self.padding[0] as f32) / self.gain).clamp(0.0, self.original[0] as f32),
            ((b[3] - self.padding[1] as f32) / self.gain).clamp(0.0, self.original[1] as f32),
        ]
    }
}

pub fn prepare(image: &RgbImage, size: [u32; 2]) -> (Vec<f32>, Transform) {
    let transform = Transform::new([image.width(), image.height()], size);
    let plane = size[0] as usize * size[1] as usize;
    let mut tensor = vec![114.0 / 255.0; plane * 3];
    // 採用無抗鋸齒的半像素雙線性取樣，對齊 OpenCV INTER_LINEAR 的縮放幾何。
    for y in 0..transform.resized[1] {
        let sy = ((y as f32 + 0.5) * image.height() as f32 / transform.resized[1] as f32 - 0.5)
            .clamp(0.0, (image.height() - 1) as f32);
        let y0 = sy.floor() as u32;
        let y1 = (y0 + 1).min(image.height() - 1);
        let dy = sy - y0 as f32;
        for x in 0..transform.resized[0] {
            let sx = ((x as f32 + 0.5) * image.width() as f32 / transform.resized[0] as f32 - 0.5)
                .clamp(0.0, (image.width() - 1) as f32);
            let x0 = sx.floor() as u32;
            let x1 = (x0 + 1).min(image.width() - 1);
            let dx = sx - x0 as f32;
            let offset = (y + transform.padding[1]) as usize * size[0] as usize
                + (x + transform.padding[0]) as usize;
            for channel in 0..3 {
                let top = image.get_pixel(x0, y0)[channel] as f32 * (1.0 - dx)
                    + image.get_pixel(x1, y0)[channel] as f32 * dx;
                let bottom = image.get_pixel(x0, y1)[channel] as f32 * (1.0 - dx)
                    + image.get_pixel(x1, y1)[channel] as f32 * dx;
                tensor[channel * plane + offset] = (top * (1.0 - dy) + bottom * dy).round() / 255.0;
            }
        }
    }
    (tensor, transform)
}
