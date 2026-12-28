"""Fast, strictly read-only local file & document search (filenames + full-text PDF/Office/text).

Replaces slow, timeout-prone `find ~` and raw `grep` on compressed PDFs with one dedicated,
safe Tier-1 tool:
- Skips noisy/huge cache, build, and VCS directories automatically (`.cache`, `.cargo`,
  `.git`, `node_modules`, `.venv`, `target`, `__pycache__`, `snap`, etc.)
- Matches filenames instantly AND extracts real decompressed text from:
  - `.pdf` (via `pdftotext -f 1 -l 25 <file> -`, parallelized)
  - `.docx`, `.odt`, `.ods`, `.pptx` (pure-Python read-only zipfile XML extraction)
  - Plain text, Markdown, CSV, JSON, HTML, logs, and source files
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import zipfile
from collections import OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SKIP_DIR_NAMES: frozenset[str] = frozenset({
    ".git", ".hg", ".svn", ".cache", ".cargo", ".rustup", ".local", ".npm", ".bun",
    ".venv", "venv", ".pytest_cache", "__pycache__", "node_modules", "target",
    "dist", "build", ".mypy_cache", ".ruff_cache", "snap", ".mozilla", ".config",
    ".gnupg", ".ssh", ".pki", ".dbus", ".gvfs",
})

TEXT_EXTENSIONS: frozenset[str] = frozenset({
    ".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".yaml", ".yml", ".toml",
    ".ini", ".cfg", ".conf", ".log", ".html", ".htm", ".xml", ".svg", ".rtf",
    ".py", ".rs", ".js", ".ts", ".sh", ".sql", ".tex",
})

OFFICE_ZIP_EXTENSIONS: frozenset[str] = frozenset({".docx", ".odt", ".ods", ".odp", ".pptx"})

DEFAULT_USER_SUBDIRS: tuple[str, ...] = (
    "Desktop", "Documents", "Downloads", "Pictures", "Music", "Videos",
    "Public", "Templates", "Calibre Library",
)

PDF_MAX_CONTENT_BYTES: int = 12 * 1024 * 1024
PDF_LARGE_BYTES: int = 5 * 1024 * 1024
PDF_TIMEOUT_S: float = 1.2
PDF_RETRY_TIMEOUT_S: float = 2.5
_PDF_CACHE_MAX: int = 256
# Bounded LRU cache keyed by (path_str, mtime_ns, size_bytes) -> extracted text (caches empty/retried timeouts too!)
_PDF_TEXT_CACHE: OrderedDict[tuple[str, int, int], str] = OrderedDict()
# Tracks keys that timed out once so they get 1 retry with PDF_RETRY_TIMEOUT_S before permanent empty caching.
_PDF_TIMEOUT_ONCE: OrderedDict[tuple[str, int, int], bool] = OrderedDict()


@dataclass
class SearchHit:
    path: str
    match_type: str  # "filename" | "content" | "filename+content"
    snippet: str = ""
    size_bytes: int = 0


def default_search_roots(*, scope: str = "user") -> list[Path]:
    home = Path.home().resolve()
    roots: list[Path] = []
    seen: set[Path] = set()
    # Prepend cwd ONLY when it's a meaningful working dir (not ~ and not /)
    try:
        cwd = Path.cwd().resolve()
        if cwd.is_dir() and cwd != home and cwd != Path("/"):
            roots.append(cwd)
            seen.add(cwd)
    except OSError:
        pass
    # ALWAYS prioritize user folders (Desktop, Documents, Downloads, ...) next even in scope='home'!
    for sub in DEFAULT_USER_SUBDIRS:
        p = (home / sub).resolve()
        if p.is_dir() and p not in seen:
            roots.append(p)
            seen.add(p)
    if scope == "home":
        try:
            for entry in sorted(home.iterdir()):
                if entry.name.startswith(".") or entry.name in SKIP_DIR_NAMES:
                    continue
                ep = entry.resolve()
                if ep not in seen and entry.is_dir():
                    roots.append(ep)
                    seen.add(ep)
        except OSError:
            pass
    return roots or [home]


def _is_strong_filename_match(fp: Path, query: str, pat: re.Pattern[str]) -> bool:
    """True only for exact filename/stem matches, extension-qualified queries, or >=2 query tokens matching fp.name.

    Avoids skipping PDF content search on generic single-word or `|`-alternation topic queries
    (e.g. 'warranty', 'water|softener') unless the query is an exact filename/stem match.
    """
    q = query.strip()
    if not q:
        return False
    q_low = q.lower()
    name_low = fp.name.lower()
    stem_low = fp.stem.lower()
    if q_low == name_low or q_low == stem_low:
        return True
    if "|" in q_low:
        return False
    if re.search(r"\.[a-z0-9]{1,6}$", q_low) and pat.search(fp.name):
        return True
    toks = [t for t in re.findall(r"[a-z0-9]+", q_low) if len(t) >= 2]
    if len(toks) < 2:
        return False
    name_words = set(re.findall(r"[a-z0-9]+", name_low))
    if all(t in name_words for t in toks):
        return True
    if "".join(toks) == stem_low:
        return True
    return False


def _build_query_regex(query: str) -> re.Pattern[str]:
    q = query.strip()
    # If caller passed explicit regex alternation (e.g. "water softener|water treatment"), honor it directly
    if "|" in q:
        try:
            return re.compile(q, re.I)
        except re.error:
            pass
    # Match either the whole phrase or whitespace-flexible words
    parts = [re.escape(tok) for tok in q.split() if tok]
    if not parts:
        return re.compile(r".")
    if len(parts) == 1:
        return re.compile(parts[0], re.I)
    return re.compile(r"[\s._-]*".join(parts), re.I)


def _extract_snippet(text: str, m: re.Match[str], radius: int = 70) -> str:
    s = max(0, m.start() - radius)
    e = min(len(text), m.end() + radius)
    return " ".join(text[s:e].split())


def _extract_office_text(path: Path) -> str:
    try:
        with zipfile.ZipFile(path, "r") as zf:
            chunks: list[str] = []
            for name in zf.namelist():
                if name.endswith(".xml") and (
                    "document" in name or "content" in name or "slide" in name or "sheet" in name
                ):
                    raw = zf.read(name).decode("utf-8", errors="ignore")
                    chunks.append(re.sub(r"<[^>]+>", " ", raw))
            return " ".join(chunks)[:200_000]
    except Exception:
        return ""


def _pdf_cache_put(key: tuple[str, int, int], value: str) -> None:
    _PDF_TIMEOUT_ONCE.pop(key, None)
    _PDF_TEXT_CACHE[key] = value
    _PDF_TEXT_CACHE.move_to_end(key)
    while len(_PDF_TEXT_CACHE) > _PDF_CACHE_MAX:
        _PDF_TEXT_CACHE.popitem(last=False)


def _pdf_timeout_mark(key: tuple[str, int, int]) -> None:
    _PDF_TIMEOUT_ONCE[key] = True
    _PDF_TIMEOUT_ONCE.move_to_end(key)
    while len(_PDF_TIMEOUT_ONCE) > _PDF_CACHE_MAX:
        _PDF_TIMEOUT_ONCE.popitem(last=False)


async def _extract_pdf_text(
    path: Path,
    sem: asyncio.Semaphore,
    max_pages: int | None = None,
    *,
    timeout: float = PDF_TIMEOUT_S,
) -> str:
    try:
        st = path.stat()
    except OSError:
        return ""
    if st.st_size <= 0 or st.st_size > PDF_MAX_CONTENT_BYTES:
        return ""
    cache_key = (str(path), st.st_mtime_ns, st.st_size)
    if cache_key in _PDF_TEXT_CACHE:
        _PDF_TEXT_CACHE.move_to_end(cache_key)
        return _PDF_TEXT_CACHE[cache_key]

    exe = shutil.which("pdftotext")
    if not exe:
        return ""
    pages = max_pages if max_pages is not None else (15 if st.st_size > PDF_LARGE_BYTES else 25)
    result = ""
    timed_out = False
    is_retry = False
    async with sem:
        # Re-check cache after acquiring semaphore in case a concurrent call filled it
        if cache_key in _PDF_TEXT_CACHE:
            _PDF_TEXT_CACHE.move_to_end(cache_key)
            return _PDF_TEXT_CACHE[cache_key]
        is_retry = cache_key in _PDF_TIMEOUT_ONCE
        eff_timeout = max(timeout, PDF_RETRY_TIMEOUT_S) if is_retry else timeout
        proc: asyncio.subprocess.Process | None = None
        try:
            proc = await asyncio.create_subprocess_exec(
                exe, "-q", "-f", "1", "-l", str(pages), str(path), "-",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            out, _ = await asyncio.wait_for(proc.communicate(), timeout=eff_timeout)
            if proc.returncode == 0:
                result = out.decode("utf-8", errors="ignore")[:200_000]
        except asyncio.CancelledError:
            if proc is not None:
                try:
                    proc.kill()
                    await proc.wait()
                except Exception:
                    pass
            raise
        except (asyncio.TimeoutError, TimeoutError):
            timed_out = True
            if proc is not None:
                try:
                    proc.kill()
                    await proc.wait()
                except Exception:
                    pass
        except Exception:
            if proc is not None:
                try:
                    proc.kill()
                    await proc.wait()
                except Exception:
                    pass
    if timed_out and not is_retry:
        # Allow 1 retry with a longer timeout (PDF_RETRY_TIMEOUT_S) before permanently caching empty text.
        _pdf_timeout_mark(cache_key)
        return ""
    # Cache successful extractions, non-timeout empties, and second-attempt timeouts permanently.
    _pdf_cache_put(cache_key, result)
    return result


def _walk_candidates(
    roots: list[Path],
    *,
    extensions: set[str] | None,
    max_depth: int = 6,
    max_files: int = 12000,
    max_per_top_subtree: int = 2500,
) -> tuple[list[Path], bool]:
    """Breadth-first walk across all roots so shallow user docs are ALWAYS found before huge deep source trees."""
    out: list[Path] = []
    seen: set[str] = set()
    queue: deque[tuple[Path, int, str]] = deque()
    subtree_counts: dict[str, int] = {}

    for root in roots:
        if not root.exists():
            continue
        if root.is_file():
            key = str(root)
            if key not in seen:
                seen.add(key)
                out.append(root)
            continue
        queue.append((root, 0, str(root)))

    truncated = False
    while queue:
        dp, depth, bucket = queue.popleft()
        try:
            entries = sorted(os.scandir(dp), key=lambda e: e.name.lower())
        except OSError:
            continue

        for ent in entries:
            name = ent.name
            if name.startswith("."):
                continue
            try:
                is_dir = ent.is_dir(follow_symlinks=False)
            except OSError:
                continue
            if is_dir:
                if depth < max_depth and name not in SKIP_DIR_NAMES:
                    # Track per-child-of-root budget (depth==1) so one giant repo on Desktop cannot starve siblings!
                    child_bucket = ent.path if depth == 0 else bucket
                    if subtree_counts.get(child_bucket, 0) < max_per_top_subtree:
                        queue.append((Path(ent.path), depth + 1, child_bucket))
                continue

            if subtree_counts.get(bucket, 0) >= max_per_top_subtree:
                continue
            fp = Path(ent.path)
            if extensions and fp.suffix.lower() not in extensions:
                continue
            key = ent.path
            if key not in seen:
                seen.add(key)
                out.append(fp)
                subtree_counts[bucket] = subtree_counts.get(bucket, 0) + 1
                if len(out) >= max_files:
                    truncated = True
                    return out, truncated
    return out, truncated


async def search_files(
    *,
    query: str,
    roots: list[str] | None = None,
    scope: str = "user",
    extensions: list[str] | None = None,
    search_content: bool = True,
    search_content_explicit: bool = False,
    max_results: int = 25,
    max_content_files: int = 120,
) -> dict[str, Any]:
    """Search local files by filename and (optionally) full-text content including PDFs & Office docs."""
    ext_set: set[str] | None = None
    if extensions:
        ext_set = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions if e.strip()}

    if roots:
        root_paths = [Path(os.path.expanduser(r)).resolve() for r in roots if str(r).strip()]
    else:
        root_paths = default_search_roots(scope=scope)

    pat = _build_query_regex(query)
    # Also prepare individual terms for relaxed fallback matching if phrase misses
    terms = [t for t in re.split(r"[\s|]+", query.strip()) if len(t) >= 3]
    candidates, truncated = await asyncio.to_thread(_walk_candidates, root_paths, extensions=ext_set)

    home_str = str(Path.home())
    primary_prefixes = tuple(str(Path.home() / d) for d in ("Desktop", "Documents", "Downloads"))
    doc_priority_exts = frozenset({".pdf", ".docx", ".odt", ".ods", ".pptx", ".md", ".markdown", ".txt", ".rtf"})

    # Pass 1: fast filename match across all candidates
    hits: dict[str, SearchHit] = {}
    name_hit_paths: set[str] = set()
    has_strong_filename_hit = False

    for fp in candidates:
        fp_str = str(fp)
        rel_str = fp_str[len(home_str) :].lstrip("/") if fp_str.startswith(home_str) else fp_str
        name_hit = bool(pat.search(fp.name)) or bool(pat.search(rel_str))
        if name_hit:
            name_hit_paths.add(fp_str)
            if not has_strong_filename_hit and _is_strong_filename_match(fp, query, pat):
                has_strong_filename_hit = True
            try:
                sz = fp.stat().st_size
            except OSError:
                sz = 0
            hits[fp_str] = SearchHit(path=fp_str, match_type="filename", size_bytes=sz)

    # Pass 2: skip slow PDF/content extraction when we already found >= 1 strong filename match
    # and the caller did NOT explicitly request search_content!
    should_scan_content = bool(search_content) and (search_content_explicit or not has_strong_filename_hit)

    content_scanned = 0
    eligible_content = 0
    eligible_skipped = 0
    if should_scan_content:
        scored_content: list[tuple[int, int, Path]] = []
        for fp in candidates:
            suf = fp.suffix.lower()
            if suf != ".pdf" and suf not in OFFICE_ZIP_EXTENSIONS and suf not in TEXT_EXTENSIONS:
                continue
            try:
                sz = fp.stat().st_size
            except OSError:
                continue
            max_sz = (
                PDF_MAX_CONTENT_BYTES
                if suf == ".pdf"
                else (4 * 1024 * 1024 if suf in TEXT_EXTENSIONS else 25 * 1024 * 1024)
            )
            if 0 < sz <= max_sz:
                fp_str = str(fp)
                in_primary = fp_str.startswith(primary_prefixes)
                is_doc = suf in doc_priority_exts
                name_hit = fp_str in name_hit_paths
                # Priority: path-matched docs (0) -> primary-folder docs (1) -> other docs (2) -> primary text/code (3) -> rest (4)
                if name_hit and is_doc:
                    prio = 0
                elif in_primary and is_doc:
                    prio = 1
                elif is_doc:
                    prio = 2
                elif in_primary:
                    prio = 3
                else:
                    prio = 4
                scored_content.append((prio, len(fp.parts), fp))

        scored_content.sort(key=lambda t: (t[0], t[1]))
        eligible_content = len(scored_content)
        content_queue = [fp for _, _, fp in scored_content[:max_content_files]]
        eligible_skipped = max(0, eligible_content - len(content_queue))
    else:
        content_queue = []

    if should_scan_content and content_queue:
        pdf_sem = asyncio.Semaphore(6)

        async def _scan_one(fp: Path) -> tuple[Path, str] | None:
            suf = fp.suffix.lower()
            if suf == ".pdf":
                txt = await _extract_pdf_text(fp, pdf_sem)
            elif suf in OFFICE_ZIP_EXTENSIONS:
                txt = await asyncio.to_thread(_extract_office_text, fp)
            else:
                try:
                    if fp.stat().st_size > 4 * 1024 * 1024:
                        return None
                    txt = await asyncio.to_thread(fp.read_text, encoding="utf-8", errors="ignore")
                except Exception:
                    return None
            if not txt:
                return None
            page_note = ""
            if suf == ".pdf" and "\x0c" in txt:
                pages = txt.split("\x0c")
                matched_pages: list[int] = []
                for idx, ptxt in enumerate(pages, start=1):
                    if pat.search(ptxt) or (len(terms) >= 2 and "|" not in query and all(t.lower() in ptxt.lower() for t in terms)):
                        matched_pages.append(idx)
                if matched_pages:
                    p_list = ", ".join(f"p.{p}" for p in matched_pages[:8])
                    page_note = f"[{p_list}] "
            m = pat.search(txt)
            if m:
                return (fp, page_note + _extract_snippet(txt, m))
            # If multi-word phrase didn't match adjacently, check if ALL meaningful words appear in the document
            if len(terms) >= 2 and "|" not in query:
                low_txt = txt.lower()
                if all(t.lower() in low_txt for t in terms):
                    m0 = re.search(re.escape(terms[0]), txt, re.I)
                    snip = _extract_snippet(txt, m0) if m0 else ""
                    return (fp, page_note + snip)
            return None

        results = await asyncio.gather(*(_scan_one(fp) for fp in content_queue))
        content_scanned = len(content_queue)
        for item in results:
            if not item:
                continue
            fp, snip = item
            key = str(fp)
            if key in hits:
                hits[key].match_type = "filename+content"
                hits[key].snippet = snip
            else:
                try:
                    sz = fp.stat().st_size
                except OSError:
                    sz = 0
                hits[key] = SearchHit(path=key, match_type="content", snippet=snip, size_bytes=sz)

    # Sort: filename+content first, then filename, then content
    order = {"filename+content": 0, "filename": 1, "content": 2}
    ranked = sorted(hits.values(), key=lambda h: (order.get(h.match_type, 3), h.path))[: max(1, max_results)]
    content_trunc_note = (
        f"content scan capped at {content_scanned} of {eligible_content} eligible files — pass roots or extensions to narrow"
        if eligible_skipped > 0
        else ""
    )
    res: dict[str, Any] = {
        "query": query,
        "roots": [str(r) for r in root_paths],
        "files_walked": len(candidates),
        "truncated": truncated,
        "content_scanned": content_scanned,
        "eligible_content": eligible_content,
        "eligible_skipped": eligible_skipped,
        "content_truncation_note": content_trunc_note,
        "total_hits": len(hits),
        "hits": ranked,
    }
    res["summary"] = format_search_results(res)
    return res


def format_search_results(res: dict[str, Any]) -> str:
    """Format a `search_files` result dict with explicit walk and content-scan truncation notices."""
    notes: list[str] = []
    if res.get("truncated"):
        notes.append("walk truncated at file cap — pass `roots` for deeper subdirs")
    if res.get("eligible_skipped", 0) > 0:
        note = str(res.get("content_truncation_note") or "").strip()
        if not note:
            scanned = int(res.get("content_scanned", 0))
            eligible = int(res.get("eligible_content", scanned + int(res["eligible_skipped"])))
            note = f"content scan capped at {scanned} of {eligible} eligible files — pass roots or extensions to narrow"
        notes.append(note)
    trunc_note = f" [{'; '.join(notes)}]" if notes else ""
    q = res.get("query", "")
    roots = res.get("roots") or []
    lines = [
        f"Searched {res.get('files_walked', 0)} files ({res.get('content_scanned', 0)} content-scanned, incl. PDF/Office text) "
        f"across {', '.join(roots[:6])}{trunc_note}: {res.get('total_hits', 0)} match(es) for {q!r}."
    ]
    for h in res.get("hits") or []:
        snip = f" — {h.snippet}" if h.snippet else ""
        lines.append(f"  [{h.match_type}] {h.path}{snip}")
    return "\n".join(lines)
