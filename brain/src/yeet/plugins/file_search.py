"""Built-in plugin: `file_search` (fast read-only filename + PDF/Office/text search)."""

from __future__ import annotations

import json
from typing import Any

from yeet.file_search import format_search_results, search_files
from yeet.plugin_api import ToolOutcome, ToolPlugin, fn_schema


class FileSearchPlugin(ToolPlugin):
    name = "file_search"
    description = "Fast read-only local file & document search (filenames + decompressed PDF/DOCX/ODT/ODS/text)"
    builtin = True

    def schemas(self) -> list[dict[str, Any]]:
        return [
            fn_schema(
                "file_search",
                "Fast, strictly read-only local file & document search across user folders (filenames AND real decompressed full-text search inside PDFs, DOCX, ODT, ODS, TXT, Markdown, etc.). Automatically skips .cache/.git/node_modules/.venv so it never times out. ALWAYS prefer this over `shell_read` when looking for user files or PDFs!",
                {
                    "query": {"type": "string", "description": "Keyword, phrase, or |-separated regex (e.g. 'quarterly report', 'invoice', 'budget|expenses')"},
                    "extensions": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional file extensions filter e.g. ['.pdf'] or ['.pdf', '.docx', '.txt']",
                    },
                    "scope": {
                        "type": "string",
                        "enum": ["user", "home"],
                        "description": "'user' (default: standard user folders like Desktop/Documents/Downloads/Pictures/Videos/Music) or 'home' (all non-hidden folders in ~)",
                    },
                    "roots": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional explicit folders to search instead of defaults",
                    },
                    "search_content": {"type": "boolean", "description": "Search inside PDF/Office/text file contents too (default true)"},
                    "max_results": {"type": "integer", "description": "Max hits to return (default 25)"},
                },
                ["query"],
            )
        ]

    def prompt_hint(self) -> str:
        return (
            "Use `file_search` FIRST whenever searching local files, PDFs, or Office docs by filename or content "
            "(extracts real decompressed PDF/DOCX/ODT/ODS text in <1s; use `scope='home'` if `scope='user'` misses)."
        )

    def classify_risk(self, name: str, args: dict[str, Any], runtime: Any) -> tuple[str, bool, str]:
        del runtime
        return ("read", True, f"{name}({json.dumps(args)[:80]})")

    async def execute(self, name: str, args: dict[str, Any], runtime: Any) -> ToolOutcome:
        del name, runtime
        q = str(args.get("query") or "").strip()
        if not q:
            return ToolOutcome("file_search requires a non-empty `query`.", ok=False)
        res = await search_files(
            query=q,
            roots=args.get("roots"),
            scope=str(args.get("scope") or "user"),
            extensions=args.get("extensions"),
            search_content=bool(args.get("search_content", True)),
            search_content_explicit="search_content" in args,
            max_results=int(args.get("max_results", 25)),
        )
        text = str(res.get("summary") or "").strip()
        if not text:
            text = format_search_results(res)
        content_trunc = str(res.get("content_truncation_note") or "").strip()
        if content_trunc and content_trunc not in text:
            text = f"{text}\n[{content_trunc}]"
        return ToolOutcome(text, ok=True)


def register() -> ToolPlugin:
    return FileSearchPlugin()
