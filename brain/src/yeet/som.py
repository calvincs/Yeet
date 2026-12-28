"""Set-of-Mark (SoM) screenshot annotation for higher VLM click accuracy.

Draws crisp, high-contrast numbered boxes (`e1`, `c1`, ...) directly onto a copy of
the JPEG sent to the vision model — never cluttering the user's real screen.
"""

from __future__ import annotations

import base64
import io
from typing import Any

from PIL import Image, ImageDraw, ImageFont


def annotate_screenshot(
    jpeg_b64: str,
    *,
    monitor_w: int,
    monitor_h: int,
    refs: list[dict[str, Any]],
    max_badges: int = 45,
) -> tuple[str, int]:
    """Overlay numbered Set-of-Mark badges for located refs onto `jpeg_b64`.

    Each item in `refs` has `ref` (str) and `monitor_rect` (`[x, y, w, h]` in monitor pixels).
    Returns `(annotated_jpeg_b64, badges_drawn)`.
    """
    located = [r for r in refs if r.get("monitor_rect") and len(r["monitor_rect"]) == 4][:max_badges]
    if not located or monitor_w <= 0 or monitor_h <= 0:
        return jpeg_b64, 0

    raw = base64.b64decode(jpeg_b64)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    iw, ih = img.size
    sx = iw / float(monitor_w)
    sy = ih / float(monitor_h)
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    drawn = 0
    for item in located:
        rx, ry, rw, rh = item["monitor_rect"]
        x0 = max(0, min(iw - 2, int(round(rx * sx))))
        y0 = max(0, min(ih - 2, int(round(ry * sy))))
        x1 = max(x0 + 2, min(iw - 1, int(round((rx + rw) * sx))))
        y1 = max(y0 + 2, min(ih - 1, int(round((ry + rh) * sy))))
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue

        tag = str(item["ref"])
        color = (234, 88, 12) if tag.startswith("e") else (37, 99, 235)
        draw.rectangle([x0, y0, x1, y1], outline=color, width=2)

        tb = draw.textbbox((0, 0), tag, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        bx0 = x0
        by0 = max(0, y0 - th - 4)
        draw.rectangle([bx0, by0, bx0 + tw + 6, by0 + th + 4], fill=color)
        draw.text((bx0 + 3, by0 + 2), tag, fill=(255, 255, 255), font=font)
        drawn += 1

    if drawn == 0:
        return jpeg_b64, 0

    out = io.BytesIO()
    img.save(out, format="JPEG", quality=84)
    return base64.b64encode(out.getvalue()).decode("ascii"), drawn


def draw_click_marker(
    jpeg_b64: str,
    *,
    monitor_w: int,
    monitor_h: int,
    px: float,
    py: float,
) -> str:
    """Draw a high-contrast red crosshair + normalized (x, y) label showing where the last click landed.

    Helps the VLM instantly see if a click missed its target and adjust on the next turn instead of guessing.
    Gracefully returns `jpeg_b64` unchanged if decoding fails (e.g. mock test fixtures).
    """
    if not jpeg_b64 or monitor_w <= 0 or monitor_h <= 0:
        return jpeg_b64
    try:
        raw = base64.b64decode(jpeg_b64)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        return jpeg_b64

    iw, ih = img.size
    cx = max(2, min(iw - 3, int(round((px / float(monitor_w)) * iw))))
    cy = max(2, min(ih - 3, int(round((py / float(monitor_h)) * ih))))
    nx = int(round((px / float(monitor_w)) * 1000.0))
    ny = int(round((py / float(monitor_h)) * 1000.0))

    draw = ImageDraw.Draw(img)
    r = 12
    # White halo + red crosshair so it pops against both dark and light UIs
    draw.ellipse([cx - r - 1, cy - r - 1, cx + r + 1, cy + r + 1], outline=(255, 255, 255), width=3)
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(239, 68, 68), width=2)
    draw.line([cx - r - 5, cy, cx + r + 5, cy], fill=(239, 68, 68), width=2)
    draw.line([cx, cy - r - 5, cx, cy + r + 5], fill=(239, 68, 68), width=2)

    tag = f"({nx},{ny})"
    font = ImageFont.load_default()
    tb = draw.textbbox((0, 0), tag, font=font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    tx = min(iw - tw - 8, max(2, cx + r + 4))
    ty = max(2, cy - th - 4) if cy > th + 10 else min(ih - th - 6, cy + r + 4)
    draw.rectangle([tx, ty, tx + tw + 6, ty + th + 4], fill=(220, 38, 38))
    draw.text((tx + 3, ty + 2), tag, fill=(255, 255, 255), font=font)

    out = io.BytesIO()
    img.save(out, format="JPEG", quality=82)
    return base64.b64encode(out.getvalue()).decode("ascii")


def draw_zoom_grid(
    jpeg_b64: str,
    *,
    monitor_w: int,
    monitor_h: int,
    crop_x: int,
    crop_y: int,
    crop_w: int,
    crop_h: int,
) -> str:
    """Overlay a semi-transparent FULL-SCREEN 0..1000 coordinate ruler/grid onto a zoomed `see()` crop.

    Eliminates mental affine coordinate math for VLMs: the model can read exact full-screen
    `click(x, y)` coordinates directly off the labeled axes & grid lines of any zoomed crop.
    """
    if not jpeg_b64 or monitor_w <= 0 or monitor_h <= 0 or crop_w <= 0 or crop_h <= 0:
        return jpeg_b64
    try:
        raw = base64.b64decode(jpeg_b64)
        base = Image.open(io.BytesIO(raw)).convert("RGBA")
    except Exception:
        return jpeg_b64

    iw, ih = base.size
    overlay = Image.new("RGBA", (iw, ih), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = ImageFont.load_default()

    nx0 = (crop_x / float(monitor_w)) * 1000.0
    nx1 = ((crop_x + crop_w) / float(monitor_w)) * 1000.0
    ny0 = (crop_y / float(monitor_h)) * 1000.0
    ny1 = ((crop_y + crop_h) / float(monitor_h)) * 1000.0
    if nx1 <= nx0 or ny1 <= ny0:
        return jpeg_b64

    step = 50
    first_x = int(nx0 // step) * step
    for gx in range(first_x, int(nx1) + step, step):
        if gx <= nx0 + 1 or gx >= nx1 - 1:
            continue
        px = int(round(((gx - nx0) / (nx1 - nx0)) * iw))
        major = (gx % 100 == 0)
        line_col = (234, 88, 12, 130) if major else (234, 88, 12, 65)
        draw.line([(px, 0), (px, ih)], fill=line_col, width=1)
        tag = f"x{gx}" if major else str(gx)
        tb = draw.textbbox((0, 0), tag, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        bx = max(2, min(iw - tw - 6, px - tw // 2 - 2))
        bg = (180, 40, 12, 215) if major else (30, 41, 59, 185)
        draw.rectangle([bx, 2, bx + tw + 4, 4 + th], fill=bg)
        draw.text((bx + 2, 3), tag, fill=(255, 255, 255, 255), font=font)

    first_y = int(ny0 // step) * step
    for gy in range(first_y, int(ny1) + step, step):
        if gy <= ny0 + 1 or gy >= ny1 - 1:
            continue
        py = int(round(((gy - ny0) / (ny1 - ny0)) * ih))
        major = (gy % 100 == 0)
        line_col = (234, 88, 12, 130) if major else (234, 88, 12, 65)
        draw.line([(0, py), (iw, py)], fill=line_col, width=1)
        tag = f"y{gy}" if major else str(gy)
        tb = draw.textbbox((0, 0), tag, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        by = max(18, min(ih - th - 6, py - th // 2 - 1))
        bg = (180, 40, 12, 215) if major else (30, 41, 59, 185)
        draw.rectangle([2, by, 6 + tw, by + th + 2], fill=bg)
        draw.text((4, by + 1), tag, fill=(255, 255, 255, 255), font=font)

    merged = Image.alpha_composite(base, overlay).convert("RGB")
    out = io.BytesIO()
    merged.save(out, format="JPEG", quality=84)
    return base64.b64encode(out.getvalue()).decode("ascii")
