"""Built-in plugin: `image_edit` (Undo-backed Pillow image + Poppler PDF-page renderer)."""

from __future__ import annotations

import asyncio
import base64
import importlib.util
import io
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from yeet.plugin_api import ToolOutcome, ToolPlugin, fn_schema


class ImageEditPlugin(ToolPlugin):
    name = "image_edit"
    description = "Undo-backed pixel/PDF-page image editor (pdf_render, recolor, fill_region, remove_bg, clipboard_save, crop/resize)"
    builtin = True

    def __init__(self) -> None:
        self._has_pil: bool = importlib.util.find_spec("PIL") is not None

    def is_available(self, runtime: Any) -> bool:
        del runtime
        return self._has_pil

    def schemas(self) -> list[dict[str, Any]]:
        return [
            fn_schema(
                "image_edit",
                "Deterministic, Undo-backed Tier-1 image, SVG, screenshot & PDF-page editor (Pillow + Poppler + ImageMagick). Use for pixel-exact edits and clean artwork instead of dozens of GIMP mouse drags: render an SVG file to crisp PNG (`svg_render`, write clean SVG with `file_write` then render with `open_in_gimp=true` to draw clocks/diagrams/illustrations cleanly!), capture the desktop screen to PNG (`screenshot_save`, with optional region crop and `open_in_gimp=true`), render a PDF page to crisp PNG (`pdf_render`, with optional page/dpi/region crop), save clipboard image (`clipboard_save`), recolor while preserving shading (`recolor`), remove text/logos (`fill_region`/`blur_region`), `remove_bg`, `crop`, `resize`, `rotate`, `brightness_contrast`, or `info`.",
                {
                    "op": {
                        "type": "string",
                        "enum": [
                            "info", "svg_render", "screenshot_save", "clipboard_save", "pdf_render", "recolor", "fill_region",
                            "blur_region", "remove_bg", "crop", "resize", "rotate", "brightness_contrast",
                        ],
                    },
                    "input_path": {"type": "string", "description": "Source image or PDF file path (omit for screenshot_save or clipboard_save)"},
                    "output_path": {"type": "string", "description": "Output image file path (defaults to overwriting input_path with Undo backup, or timestamped PNG for screenshot_save/clipboard_save)"},
                    "page": {"type": "integer", "description": "For pdf_render: 1-based PDF page number (default 1, or auto-detected when `query` is given)"},
                    "query": {"type": "string", "description": "For pdf_render: optional text/regex (e.g. 'MIC|microphone') — uses pdftotext -bbox to auto-locate the exact matching page & crop region!"},
                    "dpi": {"type": "integer", "description": "For pdf_render/svg_render: render resolution 72..300 DPI (default 150)"},
                    "from_color": {"type": "string", "description": "For recolor: color name ('blue', 'green', 'white', 'red', ...) or #RRGGBB"},
                    "to_color": {"type": "string", "description": "For recolor: replacement color name or #RRGGBB"},
                    "color": {"type": "string", "description": "For fill_region/remove_bg: 'auto' (sample border) or color name/#RRGGBB"},
                    "region": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "Optional normalized 0-1000 bounding box [x0, y0, x1, y1] relative to the SOURCE IMAGE FILE ITSELF (NOT desktop screen/window coordinates!)",
                    },
                    "tolerance": {"type": "number", "description": "Color match tolerance 10..120 (default 45)"},
                    "preserve_shading": {"type": "boolean", "description": "Keep 3D luminance/shading during recolor (default true)"},
                    "width": {"type": "integer"},
                    "height": {"type": "integer"},
                    "degrees": {"type": "number"},
                    "brightness": {"type": "number"},
                    "contrast": {"type": "number"},
                    "saturation": {"type": "number"},
                    "radius": {"type": "number"},
                    "open_in_gimp": {"type": "boolean", "description": "Open the resulting image in GIMP after editing"},
                },
                ["op"],
            )
        ]

    def prompt_hint(self) -> str:
        return (
            "Use `image_edit` for drawing clean artwork/clocks/diagrams (`file_write` an .svg then `image_edit(op='svg_render', open_in_gimp=true)` instead of hand-dragging GIMP tools!), "
            "saving screenshots (`screenshot_save`), PDF-to-PNG extraction (`pdf_render`), recoloring, removing text/backgrounds, or cropping."
        )

    def classify_risk(self, name: str, args: dict[str, Any], runtime: Any) -> tuple[str, bool, str]:
        del name, runtime
        op = str(args.get("op", ""))
        if op == "info":
            return ("read", True, f"inspect image {args.get('input_path')}")
        return ("none", True, f"image_edit({op})")

    async def execute(self, name: str, args: dict[str, Any], runtime: Any) -> ToolOutcome:
        del name
        if not self._has_pil:
            return ToolOutcome("image_edit unavailable: Pillow (PIL) is not installed.", ok=False)
        from PIL import Image

        from yeet.image_ops import _norm_box, apply_image_op, encode_preview_jpeg

        op = str(args.get("op") or "").strip()
        if op == "screenshot_save":
            out_p = runtime._expand(str(args["output_path"])) if args.get("output_path") else (Path.cwd() / f"screenshot_{int(time.time())}.png")
            undo_entry = runtime.undo.record_file_before_write(out_p, f"image_edit screenshot_save {out_p.name}")
            cap = await runtime.body.call("capture", {"max_width": max(1280, runtime.monitor_size[0]), "quality": 95})
            b64 = cap.get("jpeg_b64")
            if not b64:
                return ToolOutcome("screenshot_save failed: compositor returned no frame.", ok=False)
            try:
                img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
                crop_note = ""
                if args.get("region"):
                    box = _norm_box(args.get("region"), img.width, img.height)
                    img = img.crop(box)
                    crop_note = f" cropped to {box}"
                out_p.parent.mkdir(parents=True, exist_ok=True)
                img.save(out_p)
            except Exception as e:
                return ToolOutcome(f"screenshot_save failed: {e}", ok=False)
            if undo_entry is not None:
                runtime.undo.finalize_write(undo_entry.id)
            summary = f"Saved desktop screenshot{crop_note} ({img.width}x{img.height}) -> {out_p}"
            if args.get("open_in_gimp") and shutil.which("gimp"):
                proc = subprocess.Popen(["gimp", str(out_p)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                if runtime.sandbox_dir:
                    runtime.spawned_procs.append(proc)
                summary += " (opened in GIMP)"
            prev_b64 = encode_preview_jpeg(img, max_width=min(runtime.cfg.model.overview_width, 896))
            return ToolOutcome(summary, ok=True, image_b64=prev_b64, is_write=True)

        in_p = runtime._expand(str(args["input_path"])) if args.get("input_path") else None
        out_raw = args.get("output_path")
        if out_raw:
            out_p: Path | None = runtime._expand(str(out_raw))
        elif op == "clipboard_save":
            out_p = Path.cwd() / f"clipboard_{int(time.time())}.png"
        elif op == "pdf_render":
            stem = in_p.stem if in_p else "pdf"
            pg = max(1, int(args.get("page") or 1))
            out_p = Path.cwd() / f"{stem}_p{pg}.png"
        elif op == "svg_render":
            stem = in_p.stem if in_p else "drawing"
            out_p = (in_p.parent if in_p else Path.cwd()) / f"{stem}.png"
        elif op == "info":
            out_p = None
        else:
            out_p = in_p
        undo_entry = None
        if out_p is not None and op != "info":
            undo_entry = runtime.undo.record_file_before_write(out_p, f"image_edit {op} {out_p.name}")
        try:
            summary, res_img = await asyncio.to_thread(
                apply_image_op,
                op,
                input_path=in_p,
                output_path=out_p,
                params=dict(args),
            )
        except Exception as e:
            return ToolOutcome(f"image_edit({op}) failed: {e}", ok=False)
        if undo_entry is not None:
            runtime.undo.finalize_write(undo_entry.id)
        if args.get("open_in_gimp") and out_p is not None and out_p.exists() and shutil.which("gimp"):
            proc = subprocess.Popen(["gimp", str(out_p)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if runtime.sandbox_dir:
                runtime.spawned_procs.append(proc)
            summary += " (opened in GIMP)"
        prev_b64 = encode_preview_jpeg(res_img, max_width=min(runtime.cfg.model.overview_width, 896))
        return ToolOutcome(summary, ok=True, image_b64=prev_b64, is_write=(op != "info"))


def register() -> ToolPlugin:
    return ImageEditPlugin()
