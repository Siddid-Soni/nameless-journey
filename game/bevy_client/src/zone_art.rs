//! Manifest-driven art: every sprite sheet, portrait, tile, prop, item icon and VFX comes from
//! `game/content/assets.json`. A key whose PNG is missing (or was deleted later) renders a
//! generated fallback shape in its manifest colour, so swapping or removing art never crashes the
//! client. `alias_of` reuses another entry with an optional tint (e.g. town guards reuse the
//! village guard sheet in steel blue).

use crate::pixelart::{Canvas, Rgba, rnd, shade};
use bevy::image::Image;
use bevy::prelude::*;
use bevy::sprite::Anchor;
use nameless_engine::content::{AssetEntry, AssetManifest, parse_hex_color};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

pub const SECTIONS: [&str; 6] = ["sprites", "portraits", "tiles", "props", "items", "vfx"];

/// What the client knows about the manifest before Bevy starts (read straight from disk).
#[derive(Resource, Clone)]
pub struct ArtSource {
    pub manifest: AssetManifest,
    pub root: PathBuf,
    pub title: String,
    /// The protagonist's sheet key (`world.json` `player.sprite_key`).
    pub player_sprite: String,
    present: HashSet<String>,
}

impl ArtSource {
    pub fn load(repo_root: &Path, content_dir: &Path, root_override: Option<PathBuf>) -> Result<Self, String> {
        let read = |name: &str| std::fs::read_to_string(content_dir.join(name)).map_err(|e| format!("{}: {e}", content_dir.join(name).display()));
        let manifest: AssetManifest = serde_json::from_str(&read("assets.json")?).map_err(|e| format!("assets.json: {e}"))?;
        let world: serde_json::Value = serde_json::from_str(&read("world.json")?).map_err(|e| format!("world.json: {e}"))?;
        let title = world["title"].as_str().unwrap_or("The Nameless Journey").to_string();
        let player_sprite = world["player"]["sprite_key"].as_str().unwrap_or("knight").to_string();
        let root = root_override.unwrap_or_else(|| {
            let r = Path::new(&manifest.root);
            if r.is_absolute() { r.to_path_buf() } else { repo_root.join(r) }
        });
        let mut src = Self::with_manifest(manifest, root, title);
        src.player_sprite = player_sprite;
        Ok(src)
    }

    pub fn with_manifest(manifest: AssetManifest, root: PathBuf, title: String) -> Self {
        let mut present = HashSet::new();
        for sec in SECTIONS {
            for (k, e) in manifest.section(sec).into_iter().flatten() {
                if e.path.as_deref().is_some_and(|p| root.join(p).is_file()) {
                    present.insert(format!("{sec}.{k}"));
                }
            }
        }
        Self { manifest, root, title, player_sprite: "knight".into(), present }
    }

    pub fn player_sheet(&self) -> String {
        self.player_sprite.clone()
    }

    pub fn present_count(&self) -> usize {
        self.present.len()
    }

    pub fn total_count(&self) -> usize {
        SECTIONS.iter().map(|s| self.manifest.section(s).map(|m| m.values().filter(|e| e.path.is_some()).count()).unwrap_or(0)).sum()
    }

    /// Follow `alias_of` (max 4 hops): `(resolved key, entry, tint)`.
    pub fn resolve<'a>(&'a self, section: &str, key: &'a str) -> Option<(&'a str, &'a AssetEntry, Color)> {
        let sec = self.manifest.section(section)?;
        let mut k = key;
        let mut tint = Color::WHITE;
        for _ in 0..5 {
            let e = sec.get(k)?;
            if let Some(t) = e.tint.as_deref().and_then(parse_color) {
                tint = t;
            }
            match (&e.path, &e.alias_of) {
                (None, Some(a)) => k = a,
                _ => return Some((k, e, tint)),
            }
        }
        None
    }

    fn has_file(&self, section: &str, key: &str) -> bool {
        self.present.contains(&format!("{section}.{key}"))
    }
}

pub fn parse_color(s: &str) -> Option<Color> {
    parse_hex_color(s).map(|(r, g, b)| Color::srgb_u8(r, g, b))
}

fn rgba_of(s: &str) -> Rgba {
    parse_hex_color(s).map(|(r, g, b)| [r, g, b, 255]).unwrap_or([200, 0, 200, 255])
}

/// One character / creature sheet (rows = down, left, right, up; cols = idle, walk, walk, action).
#[derive(Clone)]
pub struct SheetArt {
    pub image: Handle<Image>,
    pub atlas: Handle<TextureAtlasLayout>,
    pub cell: Vec2,
    pub scale: f32,
    pub tint: Color,
    pub anchor: Anchor,
}

/// A single image (portrait / tile / prop / icon / vfx) with draw metadata.
#[derive(Clone)]
pub struct ImgArt {
    pub image: Handle<Image>,
    pub size: Vec2,
    pub anchor: Anchor,
    pub tint: Color,
    pub draw_scale: f32,
    pub glow: Option<Color>,
}

#[derive(Resource, Clone)]
pub struct ZoneArt {
    pub sheets: HashMap<String, SheetArt>,
    pub portraits: HashMap<String, ImgArt>,
    pub tiles: HashMap<String, ImgArt>,
    pub props: HashMap<String, ImgArt>,
    pub items: HashMap<String, ImgArt>,
    pub vfx: HashMap<String, ImgArt>,
    pub default_sheet: SheetArt,
    pub default_img: ImgArt,
}

fn anchor_of(a: Option<[f32; 2]>, default: Vec2) -> Anchor {
    // Manifest anchors are (x, y-from-top) in 0..1; Bevy anchors are centred, y-up.
    let v = a.map(|[x, y]| Vec2::new(x - 0.5, 0.5 - y)).unwrap_or(default);
    Anchor(v)
}

impl ZoneArt {
    pub fn build(src: &ArtSource, assets: &AssetServer, images: &mut Assets<Image>, layouts: &mut Assets<TextureAtlasLayout>) -> Self {
        let mut sheets = HashMap::new();
        for key in src.manifest.sprites.keys() {
            let Some((rk, e, tint)) = src.resolve("sprites", key) else { continue };
            let cell = e.cell.unwrap_or([32, 48]);
            let grid = e.grid.unwrap_or([4, 4]);
            let image = match e.path.as_deref() {
                Some(p) if src.has_file("sprites", rk) => assets.load(p.to_string()),
                _ => images.add(gen_fallback_sheet(cell, grid, &e.fallback.color, &e.fallback.shape)),
            };
            let atlas = layouts.add(TextureAtlasLayout::from_grid(UVec2::new(cell[0], cell[1]), grid[0], grid[1], None, None));
            let scale = src.manifest.sprites.get(key).and_then(|x| x.scale).or(e.scale).unwrap_or(1.0);
            sheets.insert(key.clone(), SheetArt { image, atlas, cell: Vec2::new(cell[0] as f32, cell[1] as f32), scale, tint, anchor: anchor_of(e.anchor, Vec2::new(0.0, -0.46)) });
        }
        let mut single = |section: &str, default_size: [u32; 2], default_anchor: Vec2| -> HashMap<String, ImgArt> {
            let mut out = HashMap::new();
            let Some(map) = src.manifest.section(section) else { return out };
            for key in map.keys() {
                let Some((rk, e, tint)) = src.resolve(section, key) else { continue };
                let size = e.size.unwrap_or(default_size);
                let image = match e.path.as_deref() {
                    Some(p) if src.has_file(section, rk) => assets.load(p.to_string()),
                    _ => images.add(gen_fallback_img(size, &e.fallback.color, &e.fallback.shape, section == "tiles")),
                };
                out.insert(
                    key.clone(),
                    ImgArt {
                        image,
                        size: Vec2::new(size[0] as f32, size[1] as f32),
                        anchor: anchor_of(e.anchor, default_anchor),
                        tint,
                        draw_scale: e.draw_scale.unwrap_or(1.0),
                        glow: e.glow.as_deref().and_then(parse_color),
                    },
                );
            }
            out
        };
        let portraits = single("portraits", [64, 64], Vec2::ZERO);
        let tiles = single("tiles", [16, 16], Vec2::ZERO);
        let props = single("props", [32, 32], Vec2::new(0.0, -0.4));
        let items = single("items", [32, 32], Vec2::ZERO);
        let vfx = single("vfx", [48, 48], Vec2::ZERO);
        let default_sheet = SheetArt {
            image: images.add(gen_fallback_sheet([48, 72], [4, 4], "#9a8f7a", "capsule")),
            atlas: layouts.add(TextureAtlasLayout::from_grid(UVec2::new(48, 72), 4, 4, None, None)),
            cell: Vec2::new(48.0, 72.0),
            scale: 1.0,
            tint: Color::WHITE,
            anchor: Anchor(Vec2::new(0.0, -0.46)),
        };
        let default_img = ImgArt {
            image: images.add(gen_fallback_img([16, 16], "#b04aa0", "rect", false)),
            size: Vec2::splat(16.0),
            anchor: Anchor(Vec2::ZERO),
            tint: Color::WHITE,
            draw_scale: 1.0,
            glow: None,
        };
        Self { sheets, portraits, tiles, props, items, vfx, default_sheet, default_img }
    }

    pub fn sheet(&self, key: &str) -> &SheetArt {
        self.sheets.get(key).unwrap_or(&self.default_sheet)
    }

    pub fn tile(&self, key: &str) -> &ImgArt {
        self.tiles.get(key).unwrap_or(&self.default_img)
    }

    pub fn prop(&self, key: &str) -> &ImgArt {
        self.props.get(key).unwrap_or(&self.default_img)
    }

    pub fn portrait(&self, key: &str) -> Handle<Image> {
        let k = key.trim();
        let k2 = if k.starts_with("portrait_") { k.to_string() } else { format!("portrait_{k}") };
        self.portraits.get(&k2).or_else(|| self.portraits.get(k)).map(|i| i.image.clone()).unwrap_or_else(|| self.default_img.image.clone())
    }

    pub fn item(&self, key: &str) -> Handle<Image> {
        self.items.get(key).map(|i| i.image.clone()).unwrap_or_else(|| self.default_img.image.clone())
    }

    pub fn vfx(&self, key: &str) -> Handle<Image> {
        self.vfx.get(key).map(|i| i.image.clone()).unwrap_or_else(|| self.default_img.image.clone())
    }
}

/// A readable stand-in sheet: a body silhouette per frame with a walk bob and an action lean.
pub fn gen_fallback_sheet(cell: [u32; 2], grid: [u32; 2], color: &str, shape: &str) -> Image {
    let (cw, ch) = (cell[0] as i32, cell[1] as i32);
    let base = rgba_of(color);
    let dark = shade(base, -60);
    let light = shade(base, 45);
    let mut c = Canvas::new(cell[0] * grid[0], cell[1] * grid[1], [0, 0, 0, 0]);
    for row in 0..grid[1] as i32 {
        for col in 0..grid[0] as i32 {
            let ox = col * cw;
            let oy = row * ch;
            let bob = if col == 1 || col == 2 { 1 } else { 0 };
            let lean = if col == 3 { cw / 8 } else { 0 };
            if shape == "quad" {
                // Four-legged creature: long body, head toward facing.
                let cx = (ox + cw / 2) as f32;
                let cy = (oy + ch - ch / 3 - bob) as f32;
                c.ellipse(cx, cy, cw as f32 * 0.36, ch as f32 * 0.18, dark, 1.0);
                c.ellipse(cx, cy - 1.0, cw as f32 * 0.32, ch as f32 * 0.14, base, 1.0);
                let hx = match row {
                    1 => cx - cw as f32 * 0.3,
                    2 => cx + cw as f32 * 0.3,
                    _ => cx,
                };
                c.ellipse(hx + lean as f32, cy - ch as f32 * 0.14, cw as f32 * 0.12, ch as f32 * 0.11, light, 1.0);
                for leg in 0..4 {
                    let lx = ox + cw / 4 + leg * cw / 6 + if leg % 2 == bob { 1 } else { 0 };
                    c.rect(lx, oy + ch - ch / 5, 2, ch / 6, dark);
                }
            } else {
                let cx = (ox + cw / 2 + lean) as f32;
                let feet = (oy + ch - 3 - bob) as f32;
                let body_h = ch as f32 * 0.5;
                c.ellipse(cx, feet - body_h * 0.45, cw as f32 * 0.22, body_h * 0.48, dark, 1.0);
                c.ellipse(cx, feet - body_h * 0.47, cw as f32 * 0.18, body_h * 0.42, base, 1.0);
                c.ellipse(cx, feet - body_h - ch as f32 * 0.08, cw as f32 * 0.15, ch as f32 * 0.1, light, 1.0);
                if row == 0 {
                    c.set(cx as i32 - 2, (feet - body_h - ch as f32 * 0.08) as i32, dark);
                    c.set(cx as i32 + 2, (feet - body_h - ch as f32 * 0.08) as i32, dark);
                }
            }
        }
    }
    c.into_image(false)
}

/// A stand-in image: textured tile, or an outlined shape for props / icons / portraits.
pub fn gen_fallback_img(size: [u32; 2], color: &str, shape: &str, tile: bool) -> Image {
    let (w, h) = (size[0] as i32, size[1] as i32);
    let base = rgba_of(color);
    if tile {
        let mut c = Canvas::new(size[0], size[1], base);
        for y in 0..h {
            for x in 0..w {
                let n = rnd(x, y, color.len() as u32 * 31 + 7);
                if n > 0.82 {
                    c.set(x, y, shade(base, 18));
                } else if n < 0.14 {
                    c.set(x, y, shade(base, -16));
                }
            }
        }
        return c.into_image(false);
    }
    let mut c = Canvas::new(size[0], size[1], [0, 0, 0, 0]);
    let dark = shade(base, -70);
    let (fw, fh) = (w as f32, h as f32);
    match shape {
        "circle" => {
            c.ellipse(fw / 2.0, fh / 2.0, fw * 0.46, fh * 0.46, dark, 1.0);
            c.ellipse(fw / 2.0, fh / 2.0 - 1.0, fw * 0.4, fh * 0.4, base, 1.0);
        }
        "triangle" => {
            for y in 0..h {
                let t = y as f32 / fh;
                let half = (t * fw * 0.48) as i32;
                for x in (w / 2 - half)..=(w / 2 + half) {
                    let edge = x == w / 2 - half || x == w / 2 + half || y == h - 1;
                    c.set(x, y, if edge { dark } else { base });
                }
            }
        }
        _ => {
            c.rect(1, 1, w - 2, h - 2, dark);
            c.rect(2, 2, w - 4, h - 4, base);
            c.rect(2, 2, w - 4, 1, shade(base, 30));
        }
    }
    c.into_image(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn src() -> ArtSource {
        let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        ArtSource::load(&repo, &repo.join("game/content"), None).expect("manifest")
    }

    #[test]
    fn manifest_aliases_resolve_with_tint_and_counts_are_sane() {
        let s = src();
        let (k, e, tint) = s.resolve("sprites", "town_guard").expect("alias");
        assert_eq!(k, "village_guard");
        assert!(e.path.is_some());
        assert_ne!(tint, Color::WHITE);
        assert!(s.total_count() > 100);
        assert_eq!(s.present_count(), s.total_count(), "every manifest PNG must be present on disk");
        // Every prop anchor must be centred (y=0.5) or bottom-anchored (y>=0.8) in y-from-top coords,
        // never top-anchored (y<0.5), which would hang props upside-down below their hitboxes.
        for (k, e) in &s.manifest.props {
            if let Some([_, ay]) = e.anchor {
                assert!(ay >= 0.5, "prop {k} has top-hanging anchor y={ay} (expected >= 0.5 y-from-top)");
            }
        }
        // Every combat VFX key used by world_render must resolve to a real manifest entry.
        for k in ["slash_arc_1", "slash_arc_2", "heavy_cleave", "parry_spark", "hit_spark", "dodge_dust"] {
            assert!(s.resolve("vfx", k).is_some(), "missing vfx.{k} in assets.json");
        }
    }

    #[test]
    fn missing_pngs_fall_back_to_generated_shapes() {
        let s = ArtSource::with_manifest(src().manifest, PathBuf::from("/definitely/not/here"), "t".into());
        assert_eq!(s.present_count(), 0, "every PNG missing -> everything renders as fallback");
        let sheet = gen_fallback_sheet([48, 72], [4, 4], "#7c5334", "capsule");
        assert_eq!((sheet.width(), sheet.height()), (192, 288));
        let quad = gen_fallback_sheet([64, 64], [4, 4], "#7b7872", "quad");
        assert_eq!((quad.width(), quad.height()), (256, 256));
        for shape in ["rect", "circle", "triangle"] {
            let i = gen_fallback_img([32, 24], "#4a6b3e", shape, false);
            assert_eq!((i.width(), i.height()), (32, 24));
        }
        assert_eq!(gen_fallback_img([16, 16], "#4a6b3e", "", true).width(), 16);
    }
}
