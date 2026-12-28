"""Structured Notebook for multi-item research, deterministic comparison, and real exports.

Eliminates LLM arithmetic/memory drift:
- Stores typed facts (text, number, money, date, link, yesno, not_shown) with source URLs & periods.
- Computes min / max / sort / filter / sum deterministically in Python.
- Exports to Markdown, formula-injection-safe CSV, and real OpenDocument `.ods` spreadsheets
  (stdlib zipfile + ODF XML with typed currency/float/date cells and working hyperlinks).
"""

from __future__ import annotations

import csv
import io
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse
from xml.sax.saxutils import escape

PRIVATE_COL_RE = re.compile(
    r"\b(password|passcode|card\s*number|cvv|cvc|pin|otp|one[- ]time|verification\s*code|ssn|social\s*security|account\s*number)\b",
    re.I,
)

TRACKING_PARAMS = frozenset({"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "fbclid", "gclid"})


def canonical_url(url: str) -> str:
    try:
        u = urlparse(url.strip())
        host = (u.netloc or "").lower().removeprefix("www.")
        q = [(k, v) for k, v in parse_qsl(u.query) if k.lower() not in TRACKING_PARAMS]
        return urlunparse((u.scheme.lower(), host, u.path.rstrip("/"), "", urlencode(q), ""))
    except Exception:
        return url.strip()


def parse_number(raw: str) -> float | None:
    s = raw.strip().replace(",", "")
    m = re.search(r"(-?\d+(?:\.\d+)?)\s*([kKmMbB])?", s)
    if not m:
        return None
    val = float(m.group(1))
    suf = (m.group(2) or "").lower()
    if suf == "k":
        val *= 1_000
    elif suf == "m":
        val *= 1_000_000
    elif suf == "b":
        val *= 1_000_000_000
    return val


def is_not_shown(raw: str) -> bool:
    s = raw.strip().lower()
    return s in {"", "n/a", "na", "-", "—", "–", "none", "not shown", "not available", "unknown", "contact for price"}


@dataclass
class Fact:
    raw: str
    numeric: float | None = None
    currency: str = ""
    period: str = ""
    source: str = ""
    not_shown: bool = False


@dataclass
class NotebookItem:
    name: str
    link: str = ""
    facts: dict[str, Fact] = field(default_factory=dict)


class Notebook:
    def __init__(self, title: str = "Notebook") -> None:
        self.title = title
        self.columns: list[str] = []
        self.items: list[NotebookItem] = []

    def add_row(
        self,
        name: str,
        fields: dict[str, str],
        link: str = "",
        source: str = "",
        period: str = "",
    ) -> tuple[int, bool]:
        for col in fields:
            if PRIVATE_COL_RE.search(col):
                raise ValueError(f"Refusing to store private/secret column '{col}' in notebook")

        # Merge duplicates by canonical link or exact name
        canon = canonical_url(link) if link else ""
        existing_idx = None
        for idx, it in enumerate(self.items):
            if canon and it.link and canonical_url(it.link) == canon:
                existing_idx = idx
                break
            if not canon and it.name.strip().lower() == name.strip().lower():
                existing_idx = idx
                break

        if existing_idx is not None:
            item = self.items[existing_idx]
            merged = True
        else:
            item = NotebookItem(name=name.strip(), link=link.strip())
            self.items.append(item)
            existing_idx = len(self.items) - 1
            merged = False

        for k, raw in fields.items():
            if k not in self.columns:
                self.columns.append(k)
            val_str = str(raw).strip()
            if is_not_shown(val_str):
                item.facts[k] = Fact(raw="Not shown", not_shown=True, source=source or link, period=period)
            else:
                curr = "USD" if "$" in val_str else ("EUR" if "€" in val_str else ("GBP" if "£" in val_str else ""))
                num = parse_number(val_str) if (curr or re.fullmatch(r"[\d,.\s+-]+[kKmMbB]?%?", val_str)) else None
                item.facts[k] = Fact(raw=val_str, numeric=num, currency=curr, period=period, source=source or link)
        return existing_idx, merged

    def query(self, op: str, column: str = "", ascending: bool = True, limit: int = 20) -> dict[str, Any]:
        """Deterministic queries: lowest | highest | sort | sum | count."""
        if op == "count":
            return {"count": len(self.items), "columns": self.columns}
        valid: list[tuple[int, NotebookItem, float]] = []
        missing: list[str] = []
        for idx, it in enumerate(self.items):
            f = it.facts.get(column)
            if f and not f.not_shown and f.numeric is not None:
                valid.append((idx, it, f.numeric))
            else:
                why = f.raw if f else "missing"
                missing.append(f"{it.name} ({why})")

        if not valid:
            return {"op": op, "column": column, "results": [], "missing": missing, "summary": f"No numeric values for '{column}'."}

        if op == "sum":
            total = sum(v for _, _, v in valid)
            return {
                "op": "sum",
                "column": column,
                "sum": total,
                "counted": len(valid),
                "of": len(self.items),
                "missing": missing,
                "summary": f"Sum of {column}: {total:,.2f} ({len(valid)} of {len(self.items)} items).",
            }

        if op in ("lowest", "highest"):
            target = min(v for _, _, v in valid) if op == "lowest" else max(v for _, _, v in valid)
            winners = [it for _, it, v in valid if abs(v - target) < 1e-9]
            names = ", ".join(w.name for w in winners)
            return {
                "op": op,
                "column": column,
                "value": target,
                "winners": [{"name": w.name, "link": w.link, "raw": w.facts[column].raw} for w in winners],
                "counted": len(valid),
                "of": len(self.items),
                "missing": missing,
                "summary": f"{op.title()} {column}: {names} ({winners[0].facts[column].raw}). Counted {len(valid)} of {len(self.items)}.",
            }

        # sort
        valid.sort(key=lambda x: x[2], reverse=not ascending)
        rows = [
            {"name": it.name, "link": it.link, column: it.facts[column].raw, "numeric": v}
            for _, it, v in valid[:limit]
        ]
        return {"op": "sort", "column": column, "results": rows, "missing": missing}

    def render_markdown(self) -> str:
        cols = ["Name", *self.columns, "Link"]
        lines = [f"# {self.title}", "", "| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
        for it in self.items:
            vals = [it.name] + [it.facts[c].raw if c in it.facts else "Not shown" for c in self.columns] + [it.link]
            lines.append("| " + " | ".join(v.replace("|", "\\|") for v in vals) + " |")
        return "\n".join(lines) + "\n"

    def render_csv(self) -> str:
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["Name", *self.columns, "Link"])
        for it in self.items:
            row = [_csv_safe(it.name)]
            for c in self.columns:
                f = it.facts.get(c)
                if f is None or f.not_shown:
                    row.append("Not shown")
                elif f.numeric is not None:
                    row.append(str(int(f.numeric) if f.numeric.is_integer() else f.numeric))
                else:
                    row.append(_csv_safe(f.raw))
            row.append(_csv_safe(it.link))
            w.writerow(row)
        return buf.getvalue()

    def render_ods(self) -> bytes:
        """Build a valid OpenDocument Spreadsheet (.ods) with typed numeric/currency cells."""
        rows_xml = []
        headers = ["Name", *self.columns, "Link"]
        rows_xml.append(
            "<table:table-row>"
            + "".join(
                f'<table:table-cell office:value-type="string"><text:p>{escape(h)}</text:p></table:table-cell>'
                for h in headers
            )
            + "</table:table-row>"
        )
        for it in self.items:
            cells = [
                f'<table:table-cell office:value-type="string"><text:p>{escape(it.name)}</text:p></table:table-cell>'
            ]
            for c in self.columns:
                f = it.facts.get(c)
                if f is None or f.not_shown:
                    cells.append('<table:table-cell office:value-type="string"><text:p>Not shown</text:p></table:table-cell>')
                elif f.numeric is not None and f.currency:
                    cells.append(
                        f'<table:table-cell office:value-type="currency" office:currency="{escape(f.currency)}" '
                        f'office:value="{f.numeric}"><text:p>{escape(f.raw)}</text:p></table:table-cell>'
                    )
                elif f.numeric is not None:
                    cells.append(
                        f'<table:table-cell office:value-type="float" office:value="{f.numeric}">'
                        f'<text:p>{escape(f.raw)}</text:p></table:table-cell>'
                    )
                else:
                    cells.append(
                        f'<table:table-cell office:value-type="string"><text:p>{escape(f.raw)}</text:p></table:table-cell>'
                    )
            if it.link.startswith(("http://", "https://")):
                cells.append(
                    f'<table:table-cell office:value-type="string"><text:p>'
                    f'<text:a xlink:href="{escape(it.link)}" xlink:type="simple">{escape(it.link)}</text:a>'
                    f"</text:p></table:table-cell>"
                )
            else:
                cells.append(
                    f'<table:table-cell office:value-type="string"><text:p>{escape(it.link)}</text:p></table:table-cell>'
                )
            rows_xml.append("<table:table-row>" + "".join(cells) + "</table:table-row>")

        content_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
            'xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" '
            'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" '
            'xmlns:xlink="http://www.w3.org/1999/xlink" office:version="1.2">'
            "<office:body><office:spreadsheet>"
            f'<table:table table:name="Notebook">{"".join(rows_xml)}</table:table>'
            "</office:spreadsheet></office:body></office:document-content>"
        )
        manifest_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<manifest:manifest xmlns:manifest="urn:oasis:names:tc:opendocument:xmlns:manifest:1.0" manifest:version="1.2">'
            '<manifest:file-entry manifest:full-path="/" manifest:media-type="application/vnd.oasis.opendocument.spreadsheet"/>'
            '<manifest:file-entry manifest:full-path="content.xml" manifest:media-type="text/xml"/>'
            "</manifest:manifest>"
        )
        bio = io.BytesIO()
        with zipfile.ZipFile(bio, "w") as zf:
            # ODF requires uncompressed mimetype as first entry
            zf.writestr("mimetype", "application/vnd.oasis.opendocument.spreadsheet", compress_type=zipfile.ZIP_STORED)
            zf.writestr("content.xml", content_xml.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)
            zf.writestr("META-INF/manifest.xml", manifest_xml.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)
        return bio.getvalue()

    def export(self, path: Path, fmt: str) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        fmt = fmt.lower().strip()
        if fmt == "ods":
            path.write_bytes(self.render_ods())
        elif fmt == "csv":
            path.write_text(self.render_csv(), encoding="utf-8")
        else:
            path.write_text(self.render_markdown(), encoding="utf-8")
        return path


def _csv_safe(text: str) -> str:
    """Prevent spreadsheet formula injection on text cells."""
    if text and text[0] in ("=", "+", "-", "@"):
        return "\t" + text
    return text
