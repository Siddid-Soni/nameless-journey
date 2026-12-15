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
pub const WORLD_W_M: f32 = 20.0;
pub const WORLD_H_M: f32 = 20.0;
pub const GROUND_W: u32 = (WORLD_W_M * PX_PER_M_X) as u32; // 1280
pub const GROUND_H: u32 = (WORLD_H_M * PX_PER_M_Y) as u32; // 960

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

// ---------------------------------------------------------------------------------------------
// Palette (twilight harbor, from game/assets/processed/manifest.json)
// ---------------------------------------------------------------------------------------------

const OUTLINE: Rgba = rgb(0x14, 0x19, 0x26);
const COBBLE_A: Rgba = rgb(0x3D, 0x46, 0x54);
const COBBLE_B: Rgba = rgb(0x5B, 0x66, 0x75);
const MORTAR: Rgba = rgb(0x26, 0x2C, 0x37);
const FLAG_A: Rgba = rgb(0x5E, 0x5F, 0x63);
const FLAG_B: Rgba = rgb(0x74, 0x70, 0x6A);
const MOSS: Rgba = rgb(0x4F, 0x63, 0x46);
const GRANITE_A: Rgba = rgb(0x4A, 0x52, 0x60);
const GRANITE_B: Rgba = rgb(0x63, 0x6C, 0x7A);
const WOOD_A: Rgba = rgb(0x5C, 0x3E, 0x2E);
const WOOD_B: Rgba = rgb(0x8A, 0x60, 0x43);
const WOOD_GAP: Rgba = rgb(0x2A, 0x1E, 0x17);
const NAIL: Rgba = rgb(0xB8, 0xB0, 0xA0);
const WATER_MID: Rgba = rgb(0x2B, 0x4F, 0x6E);

/// The 1280x960 ground plate: cobblestone, ration-line flagstone courtyard, granite seawall,
/// timber eastern pier with nails & pilings, bonded-shed plank floor. Water is transparent.
pub fn gen_ground(water_y: f32, pier: (f32, f32, f32, f32)) -> Image {
    let mut c = Canvas::new(GROUND_W, GROUND_H, [0, 0, 0, 0]);
    let (pier_x0, pier_y0, pier_x1, pier_y1) = pier;
    let to_m = |px: i32, py: i32| -> (f32, f32) {
        (
            (px as f32 + 0.5) / PX_PER_M_X,
            (GROUND_H as f32 - py as f32 - 0.5) / PX_PER_M_Y,
        )
    };
    let to_px = |x: f32, y: f32| -> (i32, i32) {
        (
            (x * PX_PER_M_X) as i32,
            (GROUND_H as f32 - y * PX_PER_M_Y) as i32,
        )
    };
    let plaza = (5.8f32, 5.4f32, 13.8f32, 13.4f32);
    let shed_floor = (15.2f32, 14.4f32, 17.7f32, 17.3f32);
    let seawall_top = water_y + 0.6;

    for py in 0..GROUND_H as i32 {
        for px in 0..GROUND_W as i32 {
            let (x, y) = to_m(px, py);
            let on_pier = x >= pier_x0 && x <= pier_x1 && y >= pier_y0 && y <= pier_y1;
            let col: Rgba = if on_pier {
                // Timber planks running north-south.
                let lx = px - (pier_x0 * PX_PER_M_X) as i32;
                let plank = lx.div_euclid(12);
                let in_x = lx.rem_euclid(12);
                let joint_off = (hash3(plank, 7, 3) % 60) as i32;
                let in_y = (py + joint_off).rem_euclid(60);
                let base = mix(WOOD_A, WOOD_B, 0.25 + rnd(plank, 1, 11) * 0.6);
                let grain = ((rnd(plank, (py + plank * 37) / 3, 5) - 0.5) * 14.0) as i32;
                let edge = lx < 4 || lx >= ((pier_x1 - pier_x0) * PX_PER_M_X) as i32 - 4;
                if in_x == 0 || in_y == 0 {
                    WOOD_GAP
                } else if (in_y == 3 || in_y == 56) && (in_x == 3 || in_x == 9) {
                    NAIL
                } else if edge {
                    shade(WOOD_A, -18 + grain / 2)
                } else {
                    shade(
                        base,
                        grain
                            + if in_x == 1 {
                                10
                            } else if in_x == 11 {
                                -10
                            } else {
                                0
                            },
                    )
                }
            } else if y < water_y {
                [0, 0, 0, 0]
            } else if y < seawall_top {
                // Granite seawall blocks.
                let row = py.div_euclid(14);
                let off = if row % 2 == 0 { 0 } else { 16 };
                let bx = (px + off).div_euclid(32);
                let lx = (px + off).rem_euclid(32);
                let ly = py.rem_euclid(14);
                let base = mix(GRANITE_A, GRANITE_B, rnd(bx, row, 21));
                let wet = ((seawall_top - y) / (seawall_top - water_y)).clamp(0.0, 1.0);
                let mut cc = if lx == 0 || ly == 0 {
                    MORTAR
                } else {
                    shade(base, ((rnd(px, py, 9) - 0.5) * 10.0) as i32)
                };
                if ly == 1 && lx != 0 {
                    cc = shade(cc, 14);
                }
                cc = mix(cc, rgb(0x2C, 0x3B, 0x3A), wet * 0.45);
                if wet > 0.8 && rnd(px, py, 77) > 0.6 {
                    cc = mix(cc, MOSS, 0.5);
                }
                cc
            } else if x >= shed_floor.0
                && x <= shed_floor.2
                && y >= shed_floor.1
                && y <= shed_floor.3
            {
                // Bonded shed plank floor (horizontal planks).
                let row = py.div_euclid(9);
                let in_y = py.rem_euclid(9);
                let base = mix(
                    rgb(0x4A, 0x36, 0x2A),
                    rgb(0x6A, 0x4C, 0x36),
                    rnd(row, 3, 41),
                );
                if in_y == 0 {
                    WOOD_GAP
                } else {
                    shade(base, ((rnd(px / 4, row, 8) - 0.5) * 12.0) as i32)
                }
            } else if x >= plaza.0 && x <= plaza.2 && y >= plaza.1 && y <= plaza.3 {
                // Ration-line flagstone courtyard with a pale curb.
                let curb = x - plaza.0 < 0.08
                    || plaza.2 - x < 0.08
                    || y - plaza.1 < 0.1
                    || plaza.3 - y < 0.1;
                if curb {
                    shade(
                        rgb(0x8A, 0x86, 0x7C),
                        ((rnd(px, py, 2) - 0.5) * 10.0) as i32,
                    )
                } else {
                    let row = py.div_euclid(28);
                    let off = if row % 2 == 0 { 0 } else { 20 };
                    let bx = (px + off).div_euclid(40);
                    let lx = (px + off).rem_euclid(40);
                    let ly = py.rem_euclid(28);
                    let base = mix(FLAG_A, FLAG_B, rnd(bx, row, 31));
                    if lx == 0 || ly == 0 {
                        shade(MORTAR, 8)
                    } else {
                        let mut cc = shade(base, ((rnd(px, py, 4) - 0.5) * 9.0) as i32);
                        if ly == 1 || lx == 1 {
                            cc = shade(cc, 10);
                        }
                        if ly == 27 || lx == 39 {
                            cc = shade(cc, -10);
                        }
                        if (lx < 3 || ly < 3) && rnd(px, py, 55) > 0.72 {
                            cc = mix(cc, MOSS, 0.55);
                        }
                        cc
                    }
                }
            } else {
                // Weathered cobblestones.
                let row = py.div_euclid(10);
                let off = if row % 2 == 0 { 0 } else { 7 };
                let cx = (px + off).div_euclid(14);
                let lx = (px + off).rem_euclid(14);
                let ly = py.rem_euclid(10);
                let r = rnd(cx, row, 17);
                let corner = (lx <= 1 || lx >= 13) && (ly <= 1 || ly >= 9);
                if lx == 0 || ly == 0 || corner {
                    MORTAR
                } else {
                    let mut cc = mix(COBBLE_A, COBBLE_B, r);
                    cc = shade(cc, ((rnd(px, py, 6) - 0.5) * 8.0) as i32);
                    if ly == 1 || lx == 1 {
                        cc = shade(cc, 12);
                    }
                    if ly == 9 || lx == 13 {
                        cc = shade(cc, -12);
                    }
                    if y < seawall_top + 1.2 {
                        // Damp near the harbor edge.
                        cc = mix(
                            cc,
                            rgb(0x33, 0x40, 0x4E),
                            (1.0 - (y - seawall_top) / 1.2) * 0.35,
                        );
                    }
                    cc
                }
            };
            c.set(px, py, col);
        }
    }

    // Puddles reflecting the twilight sky.
    for (i, &(x, y, rx, ry)) in [
        (4.6f32, 12.2f32, 0.55f32, 0.25f32),
        (11.0, 3.6, 0.7, 0.22),
        (17.0, 9.4, 0.5, 0.2),
        (2.6, 3.4, 0.45, 0.18),
        (14.4, 15.4, 0.3, 0.14),
    ]
    .iter()
    .enumerate()
    {
        let (cx, cy) = to_px(x, y);
        c.ellipse(
            cx as f32,
            cy as f32,
            rx * PX_PER_M_X,
            ry * PX_PER_M_Y,
            WATER_MID,
            0.55,
        );
        c.ellipse(
            cx as f32 - rx * 18.0,
            cy as f32 - ry * 12.0,
            rx * 14.0,
            ry * 6.0,
            rgb(0x7A, 0xA3, 0xB8),
            0.35 + i as f32 * 0.02,
        );
    }

    // Grain sacks inside the bonded shed.
    for (sx, sy) in [
        (15.7f32, 16.6f32),
        (16.2, 16.7),
        (15.9, 16.2),
        (17.1, 16.5),
        (16.8, 15.2),
    ] {
        let (cx, cy) = to_px(sx, sy);
        c.ellipse(cx as f32, cy as f32 + 3.0, 15.0, 6.0, OUTLINE, 0.5);
        c.ellipse(cx as f32, cy as f32, 13.0, 10.0, rgb(0xC9, 0xB0, 0x82), 1.0);
        c.ellipse(
            cx as f32 - 3.0,
            cy as f32 - 3.0,
            6.0,
            4.0,
            rgb(0xE0, 0xCC, 0xA0),
            0.8,
        );
        c.rect(cx - 2, cy - 11, 4, 3, rgb(0x8A, 0x70, 0x48));
    }

    // Pier pilings poking out of the water + mooring posts along the seawall.
    let pilings = [
        (pier_x0 + 0.08, pier_y0 - 0.05),
        (pier_x1 - 0.12, pier_y0 - 0.05),
        (pier_x0 + 0.08, 1.3),
        (pier_x1 - 0.12, 1.3),
    ];
    for (x, y) in pilings {
        let (cx, cy) = to_px(x, y);
        c.rect(cx - 5, cy - 2, 10, 14, rgb(0x2E, 0x22, 0x1A));
        c.rect(cx - 4, cy - 2, 8, 3, rgb(0x6E, 0x50, 0x3A));
    }
    for x in [3.0f32, 7.2, 10.4, 13.6, 19.2] {
        let (cx, cy) = to_px(x, water_y + 0.15);
        c.rect(cx - 4, cy - 12, 8, 12, rgb(0x2E, 0x22, 0x1A));
        c.rect(cx - 3, cy - 12, 6, 3, rgb(0x7A, 0x5A, 0x40));
    }
    c.into_image(false)
}

/// Vertical water gradient (stretched, linear filtered).
pub fn gen_water_gradient() -> Image {
    let mut c = Canvas::new(2, 64, [0, 0, 0, 255]);
    for y in 0..64 {
        let t = y as f32 / 63.0;
        let col = mix(rgb(0x2B, 0x4F, 0x6E), rgb(0x10, 0x1E, 0x30), t);
        c.set(0, y, col);
        c.set(1, y, col);
    }
    c.into_image(true)
}

/// Tileable wave highlight layer (128x48), mostly transparent.
pub fn gen_waves(seed: u32) -> Image {
    let mut c = Canvas::new(128, 48, [0, 0, 0, 0]);
    for i in 0..26 {
        let x = (hash3(i, 1, seed) % 128) as i32;
        let y = (hash3(i, 2, seed) % 48) as i32;
        let len = 4 + (hash3(i, 3, seed) % 9) as i32;
        let light = hash3(i, 4, seed).is_multiple_of(3);
        let col = if light {
            [0x7A, 0xA3, 0xB8, 170]
        } else {
            [0x3E, 0x6A, 0x8C, 150]
        };
        for k in 0..len {
            let xx = (x + k).rem_euclid(128);
            c.data[((y as u32 * 128 + xx as u32) * 4) as usize..][..4].copy_from_slice(&col);
        }
    }
    c.into_image(false)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockStyle {
    Tavern,
    Stone,
    NetShed,
}

/// A 3/4-view architectural block: `d_px` rows of roof/cap on top of a `face_h` facade.
pub fn gen_block(style: BlockStyle, w: u32, d_px: u32, face_h: u32, seed: u32) -> Image {
    let h = d_px + face_h;
    let mut c = Canvas::new(w, h, OUTLINE);
    let wi = w as i32;
    let di = d_px as i32;
    let fh = face_h as i32;
    match style {
        BlockStyle::Tavern => {
            // Shingle roof.
            for y in 1..di - 1 {
                for x in 1..wi - 1 {
                    let row = y / 6;
                    let off = if row % 2 == 0 { 0 } else { 5 };
                    let lx = (x + off).rem_euclid(10);
                    let ly = y.rem_euclid(6);
                    let base = mix(
                        rgb(0x5E, 0x31, 0x29),
                        rgb(0x8C, 0x4A, 0x3A),
                        rnd((x + off) / 10, row, seed),
                    );
                    let mut cc = if ly == 5 || lx == 0 {
                        shade(base, -30)
                    } else {
                        shade(base, ((rnd(x, y, seed + 1) - 0.5) * 10.0) as i32)
                    };
                    if ly == 0 {
                        cc = shade(cc, 14);
                    }
                    if (y - di / 2).abs() <= 1 {
                        cc = rgb(0x3A, 0x1E, 0x18);
                    }
                    if y >= di - 4 {
                        cc = shade(cc, -40);
                    }
                    c.set(x, y, cc);
                }
            }
            // Chimney.
            let cx = wi * 3 / 4;
            for y in 2..22 {
                for x in cx..cx + 18 {
                    let base = mix(GRANITE_A, GRANITE_B, rnd(x / 6, y / 4, seed + 4));
                    c.set(
                        x,
                        y,
                        if (y % 4 == 0) || ((x - cx) % 6 == 0) {
                            MORTAR
                        } else {
                            base
                        },
                    );
                }
            }
            c.rect(cx - 1, 1, 20, 3, rgb(0x2E, 0x34, 0x3E));
            // Facade: timber frame + plaster.
            for y in di..di + fh {
                for x in 1..wi - 1 {
                    let ly = y - di;
                    let plaster = shade(
                        rgb(0xB9, 0xAE, 0x98),
                        ((rnd(x, y, seed + 2) - 0.5) * 8.0) as i32,
                    );
                    let beam = rgb(0x4A, 0x32, 0x26);
                    let cc = if ly < 3 || x % 46 <= 3 || ly == fh / 2 || ly == fh / 2 + 1 {
                        beam
                    } else if ly >= fh - 6 {
                        mix(GRANITE_A, GRANITE_B, rnd(x / 8, ly / 3, seed))
                    } else {
                        plaster
                    };
                    c.set(x, y, cc);
                }
            }
            // Windows with warm hearth glow.
            let mut wx = 14;
            while wx + 20 < wi - 10 {
                if (wx - wi / 2).abs() > 30 {
                    let wy = di + 8;
                    c.rect(wx - 1, wy - 1, 22, 20, rgb(0x2A, 0x1E, 0x17));
                    c.rect(wx, wy, 20, 18, rgb(0xFF, 0xD9, 0x7D));
                    c.rect(wx, wy + 12, 20, 6, rgb(0xF4, 0xA2, 0x36));
                    c.rect(wx + 9, wy, 2, 18, rgb(0x2A, 0x1E, 0x17));
                    c.rect(wx, wy + 8, 20, 2, rgb(0x2A, 0x1E, 0x17));
                }
                wx += 46;
            }
            // Door + lit transom + hanging sign.
            let dx = wi / 2 - 12;
            c.rect(dx - 2, di + fh - 40, 28, 40, rgb(0x2A, 0x1E, 0x17));
            c.rect(dx, di + fh - 38, 24, 38, rgb(0x5A, 0x34, 0x22));
            for k in 0..4 {
                c.rect(dx + 2 + k * 6, di + fh - 36, 1, 36, rgb(0x3A, 0x24, 0x18));
            }
            c.rect(dx, di + fh - 44, 24, 5, rgb(0xFF, 0xD9, 0x7D));
            c.rect(dx + 19, di + fh - 20, 3, 3, rgb(0xD8, 0xA8, 0x4E));
            c.rect(dx + 34, di + 6, 26, 16, rgb(0x2A, 0x1E, 0x17));
            c.rect(dx + 35, di + 7, 24, 14, rgb(0xC9, 0x8B, 0x3E));
            c.ellipse(
                (dx + 47) as f32,
                (di + 14) as f32,
                5.0,
                4.0,
                rgb(0xFF, 0xD9, 0x7D),
                1.0,
            );
        }
        BlockStyle::Stone => {
            for y in 1..di - 1 {
                for x in 1..wi - 1 {
                    let lx = x.rem_euclid(16);
                    let ly = y.rem_euclid(12);
                    let base = mix(
                        rgb(0x34, 0x3B, 0x48),
                        rgb(0x46, 0x4E, 0x5C),
                        rnd(x / 16, y / 12, seed),
                    );
                    let mut cc = if lx == 0 || ly == 0 {
                        rgb(0x26, 0x2B, 0x35)
                    } else {
                        base
                    };
                    if ly == 1 {
                        cc = shade(cc, 10);
                    }
                    c.set(x, y, cc);
                }
            }
            for y in di..di + fh {
                for x in 1..wi - 1 {
                    let ly = y - di;
                    let row = ly / 10;
                    let off = if row % 2 == 0 { 0 } else { 10 };
                    let lx = (x + off).rem_euclid(20);
                    let base = mix(GRANITE_A, GRANITE_B, rnd((x + off) / 20, row, seed + 7));
                    let mut cc = if lx == 0 || ly % 10 == 0 {
                        MORTAR
                    } else {
                        shade(base, ((rnd(x, y, seed) - 0.5) * 10.0) as i32)
                    };
                    if ly < 3 {
                        cc = shade(rgb(0x2E, 0x34, 0x3E), 0);
                    }
                    if ly >= fh - 4 {
                        cc = shade(cc, -18);
                    }
                    c.set(x, y, cc);
                }
            }
            // Iron bands / bonded-warehouse rivets.
            let mut x = 8;
            while x < wi - 8 {
                c.rect(x, di + 6, 2, fh - 10, rgb(0x2B, 0x2F, 0x36));
                c.set(x, di + 9, NAIL);
                c.set(x, di + fh - 8, NAIL);
                x += 38;
            }
        }
        BlockStyle::NetShed => {
            for y in 1..di - 1 {
                for x in 1..wi - 1 {
                    let lx = x.rem_euclid(10);
                    let base = mix(
                        rgb(0x6E, 0x62, 0x44),
                        rgb(0x8A, 0x7A, 0x55),
                        rnd(x / 10, 0, seed),
                    );
                    let mut cc = if lx == 0 {
                        rgb(0x4A, 0x40, 0x2C)
                    } else {
                        shade(base, ((rnd(x, y / 2, seed) - 0.5) * 16.0) as i32)
                    };
                    if y >= di - 4 {
                        cc = shade(cc, -36);
                    }
                    c.set(x, y, cc);
                }
            }
            for y in di..di + fh {
                for x in 1..wi - 1 {
                    let lx = x.rem_euclid(9);
                    let base = mix(
                        rgb(0x5A, 0x3E, 0x2E),
                        rgb(0x7A, 0x56, 0x3E),
                        rnd(x / 9, 1, seed + 3),
                    );
                    let mut cc = if lx == 0 {
                        WOOD_GAP
                    } else {
                        shade(base, ((rnd(x, y, seed) - 0.5) * 10.0) as i32)
                    };
                    // Draped fishing net lattice.
                    let ly = y - di;
                    if ly > 4
                        && ly < fh - 6
                        && ((x + ly).rem_euclid(8) == 0 || (x - ly).rem_euclid(8) == 0)
                    {
                        cc = mix(cc, rgb(0xC9, 0xB9, 0x8F), 0.75);
                    }
                    c.set(x, y, cc);
                }
            }
            // Cork floats.
            let mut x = 10;
            while x < wi - 6 {
                c.ellipse(
                    x as f32,
                    (di + fh - 10) as f32,
                    3.0,
                    2.5,
                    rgb(0xD9, 0x6B, 0x27),
                    1.0,
                );
                x += 17;
            }
        }
    }
    c.into_image(false)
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

/// Tiny brass curfew bell (12x12).
pub fn gen_bell() -> Image {
    const ROWS: [&str; 12] = [
        ".....##.....",
        "....#oo#....",
        "...#oooo#...",
        "..#oo*ooo#..",
        "..#o*oooo#..",
        "..#o*oooo#..",
        ".#oo*ooooo#.",
        ".#oooooooo#.",
        "#oooooooooo#",
        "############",
        ".....##.....",
        "....####....",
    ];
    let mut c = Canvas::new(12, 12, [0, 0, 0, 0]);
    for (y, row) in ROWS.iter().enumerate() {
        for (x, ch) in row.chars().enumerate() {
            let col = match ch {
                '#' => Some(rgb(0x5A, 0x40, 0x18)),
                'o' => Some(rgb(0xD8, 0xA8, 0x4E)),
                '*' => Some(rgb(0xFF, 0xE8, 0xA8)),
                _ => None,
            };
            if let Some(col) = col {
                c.set(x as i32, y as i32, col);
            }
        }
    }
    c.into_image(false)
}

pub fn gen_white() -> Image {
    Canvas::new(1, 1, [255, 255, 255, 255]).into_image(false)
}

/// 32x40 wooden ration / notice board on two posts with pinned paper slips.
pub fn gen_notice_board() -> Image {
    let (w, h) = (32u32, 40u32);
    let mut c = Canvas::new(w, h, [0, 0, 0, 0]);
    let outline = rgb(0x14, 0x19, 0x26);
    let wood = rgb(0x8A, 0x60, 0x43);
    let wood_dk = rgb(0x5C, 0x3E, 0x2E);
    let paper = rgb(0xED, 0xE2, 0xCC);
    let ink = rgb(0x3D, 0x46, 0x54);
    let wax = rgb(0xA6, 0x34, 0x34);
    // Posts (image y grows downward: row 0 is the top).
    for &px in &[5, 25] {
        c.rect(px - 1, 14, 4, 26, outline);
        c.rect(px, 14, 2, 26, wood_dk);
    }
    // Board with outline, plank seams and a little roof lip.
    c.rect(1, 3, 30, 20, outline);
    c.rect(2, 4, 28, 18, wood);
    for y in [9, 15] {
        c.rect(2, y, 28, 1, wood_dk);
    }
    c.rect(0, 1, 32, 3, outline);
    c.rect(1, 2, 30, 1, wood_dk);
    // Paper slips with ink lines and a wax seal.
    for (x0, y0, pw, ph) in [(4, 6, 9, 11), (15, 5, 7, 8), (23, 7, 6, 12), (15, 14, 7, 6)] {
        c.rect(x0, y0, pw, ph, paper);
        let mut yy = y0 + 2;
        while yy < y0 + ph - 1 {
            c.rect(x0 + 1, yy, pw - 2, 1, ink);
            yy += 2;
        }
    }
    c.rect(8, 15, 2, 2, wax);
    c.rect(25, 17, 2, 2, wax);
    c.into_image(false)
}
