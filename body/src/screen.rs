//! Frame representation, tile hashing (for change detection & approval screen-state binding),
//! fast downscaling, and JPEG encoding.

use anyhow::{Result, anyhow};
use fast_image_resize::{PixelType, Resizer, images::Image};
use jpeg_encoder::{ColorType, Encoder};
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone)]
pub struct Frame {
    pub id: u64,
    pub at: Instant,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    /// BGRx, 4 bytes per pixel.
    pub data: Arc<[u8]>,
}

impl Frame {
    /// Synthetic solid-color BGRx frame (for tests and mock mode).
    pub fn solid(id: u64, width: u32, height: u32, bgr: [u8; 3]) -> Self {
        let stride = width * 4;
        let mut buf = vec![0u8; (stride * height) as usize];
        for px in buf.chunks_exact_mut(4) {
            px[0] = bgr[0];
            px[1] = bgr[1];
            px[2] = bgr[2];
            px[3] = 255;
        }
        Self {
            id,
            at: Instant::now(),
            width,
            height,
            stride,
            data: buf.into(),
        }
    }

    /// 64-bit FNV-1a sampled hash across the frame (fast, <1ms at 4K) for screen-state binding.
    #[allow(dead_code)]
    pub fn content_hash(&self) -> u64 {
        self.content_hash_excluding(&[])
    }

    /// 64-bit FNV-1a sampled hash across the frame while skipping `exclude_rects` `(x, y, w, h)`.
    /// Used for real screen-change detection so Yeet's own HUD bar and GNOME top panel updates
    /// never cause false-positive "screen changed" reports on no-op clicks or edge-of-page scrolls.
    pub fn content_hash_excluding(&self, exclude_rects: &[(u32, u32, u32, u32)]) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        let step_y = (self.height / 64).max(1);
        let step_x = (self.width / 64).max(1);
        let stride = self.stride as usize;
        for y in (0..self.height).step_by(step_y as usize) {
            let row = y as usize * stride;
            for x in (0..self.width).step_by(step_x as usize) {
                if exclude_rects
                    .iter()
                    .any(|&(rx, ry, rw, rh)| x >= rx && x < rx.saturating_add(rw) && y >= ry && y < ry.saturating_add(rh))
                {
                    continue;
                }
                let i = row + x as usize * 4;
                if i + 3 <= self.data.len() {
                    for &b in &self.data[i..i + 3] {
                        h ^= u64::from(b);
                        h = h.wrapping_mul(0x100000001b3);
                    }
                }
            }
        }
        h
    }

    /// Encode overview or cropped region to JPEG bytes.
    /// `crop`: optional `(x, y, w, h)` in monitor pixels.
    /// `max_width`: resize proportionally if wider.
    pub fn encode_jpeg(
        &self,
        crop: Option<(u32, u32, u32, u32)>,
        max_width: u32,
        quality: u8,
    ) -> Result<(Vec<u8>, u32, u32)> {
        let (cx, cy, cw, ch) = match crop {
            Some((x, y, w, h)) => {
                let x = x.min(self.width.saturating_sub(1));
                let y = y.min(self.height.saturating_sub(1));
                let w = w.min(self.width - x).max(1);
                let h = h.min(self.height - y).max(1);
                (x, y, w, h)
            }
            None => (0, 0, self.width, self.height),
        };

        // Extract RGB (3 bytes/px) from BGRx crop
        let mut rgb = vec![0u8; (cw * ch * 3) as usize];
        let stride = self.stride as usize;
        for row in 0..ch {
            let src_off = (cy + row) as usize * stride + cx as usize * 4;
            let dst_off = row as usize * cw as usize * 3;
            for col in 0..cw as usize {
                let s = src_off + col * 4;
                let d = dst_off + col * 3;
                if s + 3 <= self.data.len() {
                    rgb[d] = self.data[s + 2]; // R
                    rgb[d + 1] = self.data[s + 1]; // G
                    rgb[d + 2] = self.data[s]; // B
                }
            }
        }

        let (out_w, out_h, final_rgb) = if max_width > 0 && cw > max_width {
            let scale = f64::from(max_width) / f64::from(cw);
            let nw = max_width;
            let nh = ((f64::from(ch) * scale).round() as u32).max(1);
            let src_img = Image::from_vec_u8(cw, ch, rgb, PixelType::U8x3)
                .map_err(|e| anyhow!("resize src: {e}"))?;
            let mut dst_img = Image::new(nw, nh, PixelType::U8x3);
            let mut resizer = Resizer::new();
            resizer
                .resize(&src_img, &mut dst_img, None)
                .map_err(|e| anyhow!("resize: {e}"))?;
            (nw, nh, dst_img.into_vec())
        } else {
            (cw, ch, rgb)
        };

        let mut jpeg = Vec::with_capacity((out_w * out_h / 4) as usize);
        let enc = Encoder::new(&mut jpeg, quality);
        enc.encode(&final_rgb, out_w as u16, out_h as u16, ColorType::Rgb)
            .map_err(|e| anyhow!("jpeg encode: {e}"))?;
        Ok((jpeg, out_w, out_h))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solid_frame_hashes_and_encodes_jpeg() {
        let f1 = Frame::solid(1, 640, 360, [20, 40, 60]);
        let f2 = Frame::solid(2, 640, 360, [20, 40, 61]);
        assert_ne!(f1.content_hash(), f2.content_hash());
        let (jpg, w, h) = f1.encode_jpeg(None, 320, 80).unwrap();
        assert_eq!((w, h), (320, 180));
        assert!(jpg.starts_with(&[0xFF, 0xD8]));
    }

    #[test]
    fn content_hash_excluding_ignores_hud_and_top_panel_mutations() {
        let mut f1 = Frame::solid(1, 640, 360, [30, 30, 30]);
        let mut buf = f1.data.to_vec();
        // Paint inside top panel (y < 36) and HUD corner (x in 460..640, y in 36..120)
        for y in 0..120u32 {
            for x in 0..640u32 {
                if y < 36 || (x >= 460 && y < 120) {
                    let i = (y * f1.stride + x * 4) as usize;
                    buf[i] = 240;
                    buf[i + 1] = 10;
                    buf[i + 2] = 10;
                }
            }
        }
        let f2 = Frame { data: buf.clone().into(), id: 2, ..f1.clone() };
        let excludes = [(0, 0, 640, 36), (460, 36, 180, 84)];
        // Full hash changes, but HUD-excluded hash stays identical!
        assert_ne!(f1.content_hash(), f2.content_hash());
        assert_eq!(f1.content_hash_excluding(&excludes), f2.content_hash_excluding(&excludes));

        // Now paint inside main app content area -> excluded hash MUST change!
        for y in 180..220u32 {
            for x in 100..200u32 {
                let i = (y * f1.stride + x * 4) as usize;
                buf[i] = 250;
            }
        }
        f1 = Frame { data: buf.into(), id: 3, ..f2.clone() };
        assert_ne!(f2.content_hash_excluding(&excludes), f1.content_hash_excluding(&excludes));
    }
}
