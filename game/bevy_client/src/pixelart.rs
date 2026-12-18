//! Procedural 16-bit pixel-art texture generation (runs once at startup / on world rebuild).
//!
//! Every texture here is created a single time and stored in `Assets<Image>`: there are zero
//! per-frame GPU texture allocations. Ground pixels map 1:1 to world pixels
//! (`PX_PER_M_X = 64`, `PX_PER_M_Y = 48`).

use bevy::asset::RenderAssetUsages;
use bevy::image::ImageSampler;
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};

pub const PX_PER_M_X: f32 = 64.0;
pub const PX_PER_M_Y: f32 = 48.0;

pub type Rgba = [u8; 4];

pub const fn rgb(r: u8, g: u8, b: u8) -> Rgba {
    [r, g, b, 255]
}

pub fn hash3(x: i32, y: i32, seed: u32) -> u32 {
    let mut h = (x as u32).wrapping_mul(0x8DA6_B343)
        ^ (y as u32).wrapping_mul(0xD816_3841)
        ^ seed.wrapping_mul(0xCB1A_B31F);
    h ^= h >> 13;
    h = h.wrapping_mul(0x5BD1_E995);
    h ^= h >> 15;
    h
}

pub fn rnd(x: i32, y: i32, seed: u32) -> f32 {
    (hash3(x, y, seed) & 0xFFFF) as f32 / 65_535.0
}

pub fn shade(c: Rgba, d: i32) -> Rgba {
    let f = |v: u8| (v as i32 + d).clamp(0, 255) as u8;
    [f(c[0]), f(c[1]), f(c[2]), c[3]]
}

pub fn mix(a: Rgba, b: Rgba, t: f32) -> Rgba {
    let t = t.clamp(0.0, 1.0);
    let f = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t).round() as u8;
    [f(a[0], b[0]), f(a[1], b[1]), f(a[2], b[2]), f(a[3], b[3])]
}

/// CPU-side RGBA canvas (row 0 = top).
pub struct Canvas {
    pub w: u32,
    pub h: u32,
    pub data: Vec<u8>,
}

impl Canvas {
    pub fn new(w: u32, h: u32, fill: Rgba) -> Self {
        let mut data = Vec::with_capacity((w * h * 4) as usize);
        for _ in 0..w * h {
            data.extend_from_slice(&fill);
        }
        Self { w, h, data }
    }

    #[inline]
    pub fn set(&mut self, x: i32, y: i32, c: Rgba) {
        if x < 0 || y < 0 || x >= self.w as i32 || y >= self.h as i32 {
            return;
        }
        let i = ((y as u32 * self.w + x as u32) * 4) as usize;
        self.data[i..i + 4].copy_from_slice(&c);
    }

    #[inline]
    pub fn get(&self, x: i32, y: i32) -> Rgba {
        if x < 0 || y < 0 || x >= self.w as i32 || y >= self.h as i32 {
            return [0, 0, 0, 0];
        }
        let i = ((y as u32 * self.w + x as u32) * 4) as usize;
        [
            self.data[i],
            self.data[i + 1],
            self.data[i + 2],
            self.data[i + 3],
        ]
    }

    pub fn blend(&mut self, x: i32, y: i32, c: Rgba, a: f32) {
        let base = self.get(x, y);
        if base[3] == 0 {
            return;
        }
        let m = mix(base, [c[0], c[1], c[2], base[3]], a);
        self.set(x, y, m);
    }

    pub fn rect(&mut self, x0: i32, y0: i32, w: i32, h: i32, c: Rgba) {
        for y in y0..y0 + h {
            for x in x0..x0 + w {
                self.set(x, y, c);
            }
        }
    }

    pub fn ellipse(&mut self, cx: f32, cy: f32, rx: f32, ry: f32, c: Rgba, a: f32) {
        let (x0, x1) = ((cx - rx).floor() as i32, (cx + rx).ceil() as i32);
        let (y0, y1) = ((cy - ry).floor() as i32, (cy + ry).ceil() as i32);
        for y in y0..=y1 {
            for x in x0..=x1 {
                let dx = (x as f32 + 0.5 - cx) / rx;
                let dy = (y as f32 + 0.5 - cy) / ry;
                if dx * dx + dy * dy <= 1.0 {
                    self.blend(x, y, c, a);
                }
            }
        }
    }

    pub fn into_image(self, linear: bool) -> Image {
        let mut img = Image::new(
            Extent3d {
                width: self.w,
                height: self.h,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            self.data,
            TextureFormat::Rgba8UnormSrgb,
            RenderAssetUsages::RENDER_WORLD,
        );
        if linear {
            img.sampler = ImageSampler::linear();
        }
        img
    }
}

/// Smooth radial glow (linear filtered) for lantern / window halos.
pub fn gen_glow(size: u32) -> Image {
    let mut c = Canvas::new(size, size, [255, 255, 255, 0]);
    let r = size as f32 / 2.0;
    for y in 0..size as i32 {
        for x in 0..size as i32 {
            let dx = (x as f32 + 0.5 - r) / r;
            let dy = (y as f32 + 0.5 - r) / r;
            let d = (dx * dx + dy * dy).sqrt();
            let a = (1.0 - d).clamp(0.0, 1.0);
            let a = a * a * (3.0 - 2.0 * a);
            c.data[((y as u32 * size + x as u32) * 4 + 3) as usize] = (a * 255.0) as u8;
        }
    }
    c.into_image(true)
}

/// Soft white ellipse (shadows, dust puffs).
pub fn gen_soft_ellipse(w: u32, h: u32) -> Image {
    let mut c = Canvas::new(w, h, [255, 255, 255, 0]);
    for y in 0..h as i32 {
        for x in 0..w as i32 {
            let dx = (x as f32 + 0.5 - w as f32 / 2.0) / (w as f32 / 2.0);
            let dy = (y as f32 + 0.5 - h as f32 / 2.0) / (h as f32 / 2.0);
            let d = (dx * dx + dy * dy).sqrt();
            let a = (1.0 - d).clamp(0.0, 1.0).powf(0.8);
            c.data[((y as u32 * w + x as u32) * 4 + 3) as usize] = (a * 255.0) as u8;
        }
    }
    c.into_image(true)
}

/// 9x14 pixel lightning bolt for the crimson interrupt banner.
pub fn gen_bolt() -> Image {
    const ROWS: [&str; 14] = [
        "....#####",
        "...####..",
        "...###...",
        "..####...",
        "..###....",
        ".#######.",
        "########.",
        "...####..",
        "...###...",
        "..###....",
        "..##.....",
        ".##......",
        ".#.......",
        "#........",
    ];
    let mut c = Canvas::new(9, 14, [0, 0, 0, 0]);
    for (y, row) in ROWS.iter().enumerate() {
        for (x, ch) in row.chars().enumerate() {
            if ch == '#' {
                c.set(x as i32, y as i32, rgb(0xFF, 0xD9, 0x7D));
            }
        }
    }
    c.into_image(false)
}

pub fn gen_white() -> Image {
    Canvas::new(1, 1, [255, 255, 255, 255]).into_image(false)
}
