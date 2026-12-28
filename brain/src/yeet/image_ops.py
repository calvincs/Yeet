"""Deterministic, Undo-backed Tier-1 image editing helper (Pillow).

Replaces 50-100 turn GIMP click marathons for pixel-exact edits:
- info: inspect dimensions, mode, dominant colors
- clipboard_save: save current Wayland/X11 clipboard image directly to PNG
- crop / resize / rotate / brightness_contrast
- recolor: replace a named color (e.g. 'blue', 'green', 'white', 'red') or #RRGGBB
  within tolerance, preserving shading/luminance so objects stay natural-looking
- fill_region / blur_region: remove text/logos by blending a normalized [x0,y0,x1,y1]
  box with border-sampled background or solid color
- remove_bg: turn uniform/edge-sampled background transparent (RGBA PNG)
"""

from __future__ import annotations

import base64
import colorsys
import io
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

_NAMED_COLORS: dict[str, tuple[int, int, int]] = {
    "red": (220, 38, 38),
    "dark red": (153, 27, 27),
    "crimson": (200, 20, 45),
    "blue": (37, 99, 235),
    "dark blue": (29, 78, 216),
    "navy": (30, 58, 138),
    "light blue": (96, 165, 250),
    "cyan": (6, 182, 212),
    "teal": (13, 148, 136),
    "green": (22, 163, 74),
    "dark green": (21, 128, 61),
    "lime": (132, 204, 22),
    "yellow": (234, 179, 8),
    "gold": (217, 165, 32),
    "orange": (234, 88, 12),
    "purple": (147, 51, 234),
    "violet": (124, 58, 237),
    "magenta": (219, 39, 119),
    "pink": (236, 72, 153),
    "white": (255, 255, 255),
    "black": (15, 15, 15),
    "gray": (128, 128, 128),
    "grey": (128, 128, 128),
    "brown": (146, 64, 14),
}

# Hue ranges in [0, 360) for semantic color matching during recolor
_HUE_RANGES: dict[str, list[tuple[float, float]]] = {
    "red": [(0, 20), (340, 360)],
    "orange": [(18, 45)],
    "yellow": [(42, 72)],
    "green": [(70, 165)],
    "cyan": [(165, 200)],
    "teal": [(155, 195)],
    "blue": [(190, 258)],
    "purple": [(255, 305)],
    "violet": [(255, 305)],
    "magenta": [(295, 342)],
    "pink": [(315, 355)],
}


def parse_color(spec: str) -> tuple[int, int, int]:
    s = spec.strip().lower()
    if s in _NAMED_COLORS:
        return _NAMED_COLORS[s]
    h = s.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) == 6:
        try:
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
        except ValueError:
            pass
    raise ValueError(f"Unrecognized color '{spec}'. Use a color name (red/blue/white/black/...) or #RRGGBB.")


def _norm_box(region: list[Any] | None, w: int, h: int) -> tuple[int, int, int, int]:
    if not region or len(region) != 4:
        return (0, 0, w, h)
    x0, y0, x1, y1 = [float(v) for v in region]
    # Treat values <= 1000 as normalized 0..1000 if max <= 1000
    if max(x0, y0, x1, y1) <= 1000.0:
        px0 = int(round((x0 / 1000.0) * w))
        py0 = int(round((y0 / 1000.0) * h))
        px1 = int(round((x1 / 1000.0) * w))
        py1 = int(round((y1 / 1000.0) * h))
    else:
        px0, py0, px1, py1 = int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))
    px0, px1 = sorted((max(0, min(w, px0)), max(0, min(w, px1))))
    py0, py1 = sorted((max(0, min(h, py0)), max(0, min(h, py1))))
    return (px0, py0, max(px0 + 1, px1), max(py0 + 1, py1))


def encode_preview_jpeg(img: Image.Image, max_width: int = 896) -> str:
    rgb = img.convert("RGB")
    if rgb.width > max_width:
        nh = max(1, int(round(rgb.height * (max_width / rgb.width))))
        rgb = rgb.resize((max_width, nh), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=82)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def save_clipboard_image(out_path: Path) -> tuple[bool, str]:
    """Save an image from the Wayland/X11 clipboard directly to `out_path`."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmds: list[list[str]] = []
    if shutil.which("wl-paste"):
        cmds.extend([
            ["wl-paste", "--type", "image/png"],
            ["wl-paste", "--type", "image/jpeg"],
            ["wl-paste", "--type", "image/webp"],
        ])
    if shutil.which("xclip"):
        cmds.append(["xclip", "-selection", "clipboard", "-t", "image/png", "-o"])
    if not cmds:
        return (False, "Neither wl-paste nor xclip is installed to read clipboard images.")

    for cmd in cmds:
        try:
            r = subprocess.run(cmd, capture_output=True, timeout=3.0)
            if r.returncode == 0 and len(r.stdout) > 64:
                img = Image.open(io.BytesIO(r.stdout))
                img.load()
                img.save(out_path)
                return (True, f"Saved clipboard image ({img.width}x{img.height} {img.mode}) to {out_path}")
        except Exception:
            continue
    return (False, "Clipboard does not currently contain an image (copy an image first).")


def _sample_border_color(img: Image.Image, box: tuple[int, int, int, int]) -> tuple[int, int, int]:
    rgb = img.convert("RGB")
    w, h = rgb.size
    x0, y0, x1, y1 = box
    px = rgb.load()
    assert px is not None
    samples: list[tuple[int, int, int]] = []
    step_x = max(1, (x1 - x0) // 24)
    step_y = max(1, (y1 - y0) // 24)
    for x in range(x0, x1, step_x):
        if y0 > 0:
            samples.append(px[x, y0 - 1])
        if y1 < h:
            samples.append(px[x, min(h - 1, y1)])
    for y in range(y0, y1, step_y):
        if x0 > 0:
            samples.append(px[x0 - 1, y])
        if x1 < w:
            samples.append(px[min(w - 1, x1), y])
    if not samples:
        return (255, 255, 255)
    # Use per-channel median so outlier text pixels don't skew fill
    rs = sorted(c[0] for c in samples)
    gs = sorted(c[1] for c in samples)
    bs = sorted(c[2] for c in samples)
    mid = len(samples) // 2
    return (rs[mid], gs[mid], bs[mid])


def locate_pdf_query_bbox(pdf_path: Path, query: str, *, page: int | None = None) -> dict[str, Any] | None:
    """Use `pdftotext -bbox` to pinpoint the exact page and normalized [x0,y0,x1,y1] bounding box of matching text."""
    exe = shutil.which("pdftotext")
    if not exe or not query.strip():
        return None
    import re as _re
    import xml.etree.ElementTree as ET

    cmd = [exe, "-q", "-bbox"]
    if page is not None and page >= 1:
        cmd += ["-f", str(page), "-l", str(page)]
    else:
        cmd += ["-f", "1", "-l", "25"]
    cmd += [str(pdf_path), "-"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=15.0)
        if r.returncode != 0 or not r.stdout.strip():
            return None
        root = ET.fromstring(r.stdout)
    except Exception:
        return None

    try:
        pat = _re.compile(query.strip(), _re.I)
    except _re.error:
        pat = _re.compile(_re.escape(query.strip()), _re.I)

    page_hits: list[tuple[int, int, list[int], list[str]]] = []
    start_pg = page if (page is not None and page >= 1) else 1
    pages = [el for el in root.iter() if el.tag.endswith("page")]
    for idx, pg_el in enumerate(pages, start=start_pg):
        pw = float(pg_el.attrib.get("width") or 0.0)
        ph = float(pg_el.attrib.get("height") or 0.0)
        if pw <= 0 or ph <= 0:
            continue
        xs0, ys0, xs1, ys1 = [], [], [], []
        matched_words: list[str] = []
        for w_el in pg_el.iter():
            if not w_el.tag.endswith("word"):
                continue
            wtxt = (w_el.text or "").strip()
            if wtxt and pat.search(wtxt):
                xs0.append(float(w_el.attrib.get("xMin", 0)))
                ys0.append(float(w_el.attrib.get("yMin", 0)))
                xs1.append(float(w_el.attrib.get("xMax", pw)))
                ys1.append(float(w_el.attrib.get("yMax", ph)))
                if len(matched_words) < 10:
                    matched_words.append(wtxt)
        if xs0:
            # Pad around matched text cluster by ~12% of page so surrounding schematic/diagram is visible
            pad_x, pad_y = pw * 0.12, ph * 0.12
            nx0 = max(0, int(round(((min(xs0) - pad_x) / pw) * 1000)))
            ny0 = max(0, int(round(((min(ys0) - pad_y) / ph) * 1000)))
            nx1 = min(1000, int(round(((max(xs1) + pad_x) / pw) * 1000)))
            ny1 = min(1000, int(round(((max(ys1) + pad_y) / ph) * 1000)))
            page_hits.append((len(xs0), idx, [nx0, ny0, nx1, ny1], matched_words))

    if not page_hits:
        return None
    page_hits.sort(key=lambda t: (-t[0], t[1]))
    cnt, best_pg, best_box, words = page_hits[0]
    return {
        "page": best_pg,
        "match_count": cnt,
        "region": best_box,
        "matched_words": words,
        "all_pages": [(pg, c) for c, pg, _, _ in page_hits[:8]],
    }


def apply_image_op(
    op: str,
    *,
    input_path: Path | None,
    output_path: Path | None,
    params: dict[str, Any],
) -> tuple[str, Image.Image]:
    """Execute a deterministic Pillow edit and return `(summary, result_image)`."""
    if op == "clipboard_save":
        if output_path is None:
            raise ValueError("clipboard_save requires output_path")
        ok, msg = save_clipboard_image(output_path)
        if not ok:
            raise RuntimeError(msg)
        img = Image.open(output_path)
        img.load()
        return msg, img

    if op == "svg_render":
        if input_path is None or not input_path.exists():
            raise FileNotFoundError(f"SVG not found: {input_path}")
        if output_path is None:
            raise ValueError("svg_render requires output_path")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        w_req = int(params.get("width") or 0)
        h_req = int(params.get("height") or 0)
        dpi = max(72, min(300, int(params.get("dpi") or 150)))

        cmd: list[str] | None = None
        if rsvg := shutil.which("rsvg-convert"):
            cmd = [rsvg, "-o", str(output_path)]
            if w_req > 0:
                cmd += ["-w", str(w_req)]
            if h_req > 0:
                cmd += ["-h", str(h_req)]
            cmd.append(str(input_path))
        elif ink := shutil.which("inkscape"):
            cmd = [ink, str(input_path), "--export-type=png", f"--export-filename={output_path}"]
            if w_req > 0:
                cmd.append(f"--export-width={w_req}")
            if h_req > 0:
                cmd.append(f"--export-height={h_req}")
        elif magick := (shutil.which("magick") or shutil.which("convert")):
            cmd = [magick, "-background", "white", "-density", str(dpi), str(input_path)]
            if w_req > 0 or h_req > 0:
                geom = f"{w_req or ''}x{h_req or ''}"
                cmd += ["-resize", geom]
            cmd.append(str(output_path))
        else:
            raise RuntimeError("No SVG rasterizer installed (need rsvg-convert, inkscape, or ImageMagick convert).")

        r = subprocess.run(cmd, capture_output=True, text=True, timeout=25.0)
        if r.returncode != 0 or not output_path.exists():
            raise RuntimeError(f"SVG render failed: {(r.stderr or r.stdout).strip()[:160]}")
        img = Image.open(output_path)
        img.load()
        return (
            f"Rendered SVG {input_path.name} ({img.width}x{img.height}) -> {output_path}",
            img,
        )

    if op == "pdf_render":
        if input_path is None or not input_path.exists():
            raise FileNotFoundError(f"PDF not found: {input_path}")
        if output_path is None:
            raise ValueError("pdf_render requires output_path")
        exe = shutil.which("pdftoppm") or shutil.which("pdftocairo")
        if not exe:
            raise RuntimeError("Neither pdftoppm nor pdftocairo is installed to render PDF pages.")
        explicit_page = int(params["page"]) if params.get("page") is not None else None
        query_str = str(params.get("query") or "").strip()
        loc_note = ""
        region = params.get("region")
        if query_str:
            loc = locate_pdf_query_bbox(input_path, query_str, page=explicit_page)
            if loc:
                if explicit_page is None:
                    explicit_page = int(loc["page"])
                if not region:
                    region = loc["region"]
                loc_note = f" [matched {loc['match_count']}x for {query_str!r} on p.{loc['page']} region={loc['region']}]"
        page = max(1, explicit_page or 1)
        dpi = max(72, min(300, int(params.get("dpi") or 150)))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        # Render to a prefix without suffix because pdftoppm/pdftocairo appends .png with -singlefile
        prefix = output_path.with_suffix("")
        r = subprocess.run(
            [exe, "-png", "-r", str(dpi), "-f", str(page), "-l", str(page), "-singlefile", str(input_path), str(prefix)],
            capture_output=True,
            text=True,
            timeout=25.0,
        )
        rendered_png = prefix.with_suffix(".png")
        if r.returncode != 0 or not rendered_png.exists():
            raise RuntimeError(f"PDF render failed (page {page}): {(r.stderr or r.stdout).strip()[:160]}")
        img = Image.open(rendered_png)
        img.load()
        crop_note = ""
        if region:
            box = _norm_box(region, img.width, img.height)
            img = img.crop(box)
            crop_note = f" cropped to {box}"
        if rendered_png != output_path or crop_note:
            save_img = img.convert("RGB") if output_path.suffix.lower() in (".jpg", ".jpeg") and img.mode == "RGBA" else img
            save_img.save(output_path)
            if rendered_png != output_path and rendered_png.exists():
                rendered_png.unlink(missing_ok=True)
        return (
            f"Rendered page {page} of {input_path.name} at {dpi} DPI{crop_note}{loc_note} ({img.width}x{img.height}) -> {output_path}",
            img,
        )

    if input_path is None or not input_path.exists():
        raise FileNotFoundError(f"Input image not found: {input_path}")

    img = Image.open(input_path)
    img.load()
    w, h = img.size

    if op == "info":
        thumb = img.convert("RGB").resize((64, 64))
        pal = thumb.quantize(colors=6).convert("RGB")
        cols = pal.getcolors(maxcolors=64 * 64) or []
        cols.sort(reverse=True)
        top_hex = [f"#{r:02x}{g:02x}{b:02x}" for _, (r, g, b) in cols[:6]]
        return (
            f"Image {input_path.name}: {w}x{h} mode={img.mode} format={img.format} top_colors={', '.join(top_hex)}",
            img,
        )

    out_img = img.copy()

    if op == "crop":
        box = _norm_box(params.get("region"), w, h)
        out_img = out_img.crop(box)
        summary = f"Cropped {input_path.name} to {box} -> {out_img.width}x{out_img.height}"

    elif op == "resize":
        nw = int(params.get("width") or 0)
        nh = int(params.get("height") or 0)
        if nw <= 0 and nh <= 0:
            raise ValueError("resize requires positive width and/or height")
        if nw <= 0:
            nw = max(1, int(round(w * (nh / h))))
        elif nh <= 0:
            nh = max(1, int(round(h * (nw / w))))
        out_img = out_img.resize((nw, nh), Image.Resampling.LANCZOS)
        summary = f"Resized {input_path.name} from {w}x{h} to {nw}x{nh}"

    elif op == "rotate":
        deg = float(params.get("degrees", 90.0))
        out_img = out_img.rotate(-deg, expand=True, resample=Image.Resampling.BICUBIC)
        summary = f"Rotated {input_path.name} by {deg}° -> {out_img.width}x{out_img.height}"

    elif op == "brightness_contrast":
        b_fac = float(params.get("brightness", 1.0))
        c_fac = float(params.get("contrast", 1.0))
        s_fac = float(params.get("saturation", 1.0))
        rgb = out_img.convert("RGB")
        if abs(b_fac - 1.0) > 1e-3:
            rgb = ImageEnhance.Brightness(rgb).enhance(b_fac)
        if abs(c_fac - 1.0) > 1e-3:
            rgb = ImageEnhance.Contrast(rgb).enhance(c_fac)
        if abs(s_fac - 1.0) > 1e-3:
            rgb = ImageEnhance.Color(rgb).enhance(s_fac)
        out_img = rgb
        summary = f"Adjusted brightness={b_fac}, contrast={c_fac}, saturation={s_fac}"

    elif op == "recolor":
        src_spec = str(params.get("from_color") or "").strip().lower()
        dst_spec = str(params.get("to_color") or "").strip()
        if not src_spec or not dst_spec:
            raise ValueError("recolor requires from_color and to_color")
        dst_r, dst_g, dst_b = parse_color(dst_spec)
        dst_h, dst_s, dst_v = colorsys.rgb_to_hsv(dst_r / 255.0, dst_g / 255.0, dst_b / 255.0)
        tol = float(params.get("tolerance", 45.0))
        preserve_shading = bool(params.get("preserve_shading", True))
        box = _norm_box(params.get("region"), w, h)

        use_hue = src_spec in _HUE_RANGES
        hue_ranges = _HUE_RANGES.get(src_spec, [])
        src_rgb = None if use_hue else parse_color(src_spec)

        rgba = out_img.convert("RGBA")
        px = rgba.load()
        assert px is not None
        changed = 0
        x0, y0, x1, y1 = box
        for y in range(y0, y1):
            for x in range(x0, x1):
                r, g, b, a = px[x, y]
                if a < 10:
                    continue
                matched = False
                if use_hue:
                    hh, ss, vv = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
                    hdeg = hh * 360.0
                    if ss >= 0.18 and vv >= 0.12:
                        for lo, hi in hue_ranges:
                            if lo <= hdeg <= hi:
                                matched = True
                                break
                elif src_rgb is not None:
                    dist = abs(r - src_rgb[0]) + abs(g - src_rgb[1]) + abs(b - src_rgb[2])
                    matched = dist <= tol * 3.0
                if matched:
                    if preserve_shading and dst_s > 0.08:
                        _, ss, vv = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
                        nr, ng, nb = colorsys.hsv_to_rgb(dst_h, min(1.0, max(dst_s * 0.75, ss)), min(1.0, vv * max(0.55, dst_v)))
                        px[x, y] = (int(nr * 255), int(ng * 255), int(nb * 255), a)
                    else:
                        px[x, y] = (dst_r, dst_g, dst_b, a)
                    changed += 1
        out_img = rgba if img.mode == "RGBA" else rgba.convert("RGB")
        summary = f"Recolored {changed} pixels from '{src_spec}' to '{dst_spec}' in region {box}"

    elif op in ("fill_region", "blur_region"):
        if not params.get("region"):
            raise ValueError(f"{op} requires region=[x0, y0, x1, y1] (0..1000 normalized)")
        box = _norm_box(params.get("region"), w, h)
        rgb = out_img.convert("RGB")
        if op == "blur_region":
            radius = float(params.get("radius", 12.0))
            patch = rgb.crop(box).filter(ImageFilter.GaussianBlur(radius=radius))
            rgb.paste(patch, box[:2])
            summary = f"Blurred region {box} (radius={radius})"
        else:
            col_spec = str(params.get("color") or "auto").strip().lower()
            fill_rgb = _sample_border_color(rgb, box) if col_spec in ("", "auto", "sample", "background") else parse_color(col_spec)
            draw = ImageDraw.Draw(rgb)
            draw.rectangle(box, fill=fill_rgb)
            # Softly feather a 2px border so filled regions look clean
            pad = 4
            fb = (max(0, box[0] - pad), max(0, box[1] - pad), min(w, box[2] + pad), min(h, box[3] + pad))
            soft = rgb.crop(fb).filter(ImageFilter.GaussianBlur(radius=1.2))
            rgb.paste(soft, fb[:2])
            summary = f"Filled region {box} with RGB{fill_rgb} (feathered)"
        out_img = rgb

    elif op == "remove_bg":
        tol = float(params.get("tolerance", 35.0))
        col_spec = str(params.get("color") or "auto").strip().lower()
        rgba = out_img.convert("RGBA")
        px = rgba.load()
        assert px is not None
        if col_spec in ("", "auto", "sample"):
            bg = _sample_border_color(rgba, (1, 1, w - 1, h - 1))
        else:
            bg = parse_color(col_spec)
        # Flood-fill from image edges so interior white/matching highlights aren't punched out!
        visited = bytearray(w * h)
        stack: list[tuple[int, int]] = []
        for x in range(w):
            stack.append((x, 0))
            stack.append((x, h - 1))
        for y in range(h):
            stack.append((0, y))
            stack.append((w - 1, y))
        removed = 0
        thr = tol * 3.0
        while stack:
            cx, cy = stack.pop()
            idx = cy * w + cx
            if visited[idx]:
                continue
            visited[idx] = 1
            r, g, b, a = px[cx, cy]
            if abs(r - bg[0]) + abs(g - bg[1]) + abs(b - bg[2]) <= thr:
                px[cx, cy] = (r, g, b, 0)
                removed += 1
                if cx > 0:
                    stack.append((cx - 1, cy))
                if cx + 1 < w:
                    stack.append((cx + 1, cy))
                if cy > 0:
                    stack.append((cx, cy - 1))
                if cy + 1 < h:
                    stack.append((cx, cy + 1))
        out_img = rgba
        summary = f"Removed edge-connected background RGB{bg} ({removed} pixels made transparent)"

    else:
        raise ValueError(
            f"Unknown image_edit op '{op}'. Supported: info, clipboard_save, pdf_render, crop, resize, rotate, "
            "recolor, fill_region, blur_region, brightness_contrast, remove_bg."
        )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        save_img = out_img
        if output_path.suffix.lower() in (".jpg", ".jpeg") and save_img.mode == "RGBA":
            save_img = save_img.convert("RGB")
        save_img.save(output_path)
        summary = f"{summary} -> saved to {output_path}"

    return summary, out_img
