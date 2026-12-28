"""Built-in plugin: `notebook` (structured data table, deterministic math/sort, .ods/.csv/.md export)."""

from __future__ import annotations

import json
import shutil
import subprocess
from typing import Any

from yeet.plugin_api import ToolOutcome, ToolPlugin, fn_schema


class NotebookPlugin(ToolPlugin):
    name = "notebook"
    description = "Structured comparison notebook (notebook_add, notebook_query, notebook_export to .ods/.csv/.md)"
    builtin = True

    def is_available(self, runtime: Any) -> bool:
        return getattr(runtime, "notebook", None) is not None

    def schemas(self) -> list[dict[str, Any]]:
        return [
            fn_schema(
                "notebook_add",
                "Record one structured item (e.g., a listing, product, row) into the task Notebook for exact comparison and export.",
                {
                    "name": {"type": "string"},
                    "fields": {"type": "object", "additionalProperties": {"type": "string"}},
                    "link": {"type": "string"},
                    "period": {"type": "string", "description": "Optional year/period e.g. '2025'"},
                },
                ["name", "fields"],
            ),
            fn_schema(
                "notebook_query",
                "Deterministically compute lowest, highest, sort, sum, or count over items in the Notebook (never do math in your head).",
                {
                    "op": {"type": "string", "enum": ["lowest", "highest", "sort", "sum", "count"]},
                    "column": {"type": "string"},
                    "ascending": {"type": "boolean"},
                },
                ["op"],
            ),
            fn_schema(
                "notebook_export",
                "Export the Notebook to a real spreadsheet (.ods), .csv, or .md file (Undo-backed) and optionally open it.",
                {
                    "path": {"type": "string"},
                    "format": {"type": "string", "enum": ["ods", "csv", "md"]},
                    "open_after": {"type": "boolean"},
                },
                ["path", "format"],
            ),
        ]

    def prompt_hint(self) -> str:
        return "Never do math or comparisons over multiple items in your head — put rows into `notebook_add` and use `notebook_query` / `notebook_export`."

    def classify_risk(self, name: str, args: dict[str, Any], runtime: Any) -> tuple[str, bool, str]:
        if name == "notebook_export":
            p = runtime._expand(str(args.get("path", "")))
            eff = "overwrite" if p.exists() else "none"
            return (eff, True, f"export notebook to {p}")
        return ("read", True, f"{name}({json.dumps(args)[:80]})")

    async def execute(self, name: str, args: dict[str, Any], runtime: Any) -> ToolOutcome:
        if name == "notebook_add":
            try:
                idx, merged = runtime.notebook.add_row(
                    name=str(args["name"]),
                    fields=dict(args.get("fields") or {}),
                    link=str(args.get("link") or ""),
                    period=str(args.get("period") or ""),
                )
            except ValueError as e:
                return ToolOutcome(str(e), ok=False)
            return ToolOutcome(
                f"Notebook row #{idx + 1} {'merged' if merged else 'added'} (total {len(runtime.notebook.items)} rows)."
            )
        if name == "notebook_query":
            res = runtime.notebook.query(
                op=str(args["op"]),
                column=str(args.get("column") or ""),
                ascending=bool(args.get("ascending", True)),
            )
            return ToolOutcome(json.dumps(res, ensure_ascii=False))
        if name == "notebook_export":
            p = runtime._expand(args["path"])
            fmt = str(args["format"])
            undo_entry = runtime.undo.record_file_before_write(p, f"export notebook ({fmt})")
            runtime.notebook.export(p, fmt)
            if undo_entry is not None:
                runtime.undo.finalize_write(undo_entry.id)
            sz = p.stat().st_size
            if args.get("open_after") and shutil.which("gio"):
                subprocess.Popen(["gio", "open", str(p)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return ToolOutcome(f"Exported {len(runtime.notebook.items)} items to {p} ({sz} bytes, verified).", is_write=True)
        return ToolOutcome(f"Unknown notebook tool '{name}'", ok=False)


def register() -> ToolPlugin:
    return NotebookPlugin()
