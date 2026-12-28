"""Built-in plugin: `code_delegate` (async background thinking-model code/file delegation)."""

from __future__ import annotations

import inspect
from typing import Any

from yeet.plugin_api import ToolOutcome, ToolPlugin, fn_schema


def _format_single_task(item: Any) -> str:
    """Format a task object or dict into a concise single-line status summary."""
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        get = item.get
    else:
        get = lambda k, default=None: getattr(item, k, default)

    tid = get("task_id") or get("id") or "?"
    status = get("status") or get("state") or "unknown"
    goal = str(get("goal") or "")[:70]
    files = get("files") or []
    if isinstance(files, (list, tuple)):
        files_s = ", ".join(str(f) for f in files[:4])
        if len(files) > 4:
            files_s += f" (+{len(files) - 4} more)"
    else:
        files_s = str(files)
    model_label = get("model_label") or ""
    elapsed = get("elapsed_s")
    summary = str(get("summary") or "").strip()
    diff_summary = str(get("diff_summary") or "").strip()
    error = str(get("error") or "").strip()
    conflicts = get("staged_files") or get("conflicts") or get("staged_conflicts") or []

    parts = [f"[{tid}] {status}"]
    if model_label:
        parts.append(f"({model_label})")
    if elapsed is not None:
        try:
            parts.append(f"{float(elapsed):.1f}s")
        except (TypeError, ValueError):
            pass
    if goal:
        parts.append(f"— {goal}")
    if files_s:
        parts.append(f"[{files_s}]")
    line = " ".join(parts)
    if diff_summary:
        line += f"\n  Diff: {diff_summary}"
    if summary:
        line += f"\n  Result: {summary}"
    if error:
        line += f"\n  Error: {error}"
    if conflicts:
        line += f"\n  Staged files: {conflicts}"
    return line


def _format_status_result(res: Any, task_id: str | None) -> str:
    if res is None:
        if task_id:
            return f"No background coding task found with id '{task_id}'."
        return "No background coding tasks."
    if isinstance(res, str):
        return res
    if isinstance(res, dict):
        if "tasks" in res and isinstance(res["tasks"], (list, tuple)):
            items = res["tasks"]
            if not items:
                return "No background coding tasks."
            return "\n".join(_format_single_task(it) for it in items)
        return _format_single_task(res)
    if isinstance(res, (list, tuple)):
        if not res:
            if task_id:
                return f"No background coding task found with id '{task_id}'."
            return "No background coding tasks."
        return "\n".join(_format_single_task(it) for it in res)
    return _format_single_task(res)


class CodeDelegatePlugin(ToolPlugin):
    name = "code_delegate"
    description = "Delegate heavy code/file editing to an async background thinking worker"
    builtin = True

    def is_available(self, runtime: Any) -> bool:
        return bool(
            getattr(runtime, "bg_tasks", None) is not None
            and getattr(runtime, "model", None) is not None
            and getattr(runtime, "bg_tasks_enabled", True)
        )

    def prompt_hint(self) -> str:
        return (
            "For non-trivial code creation, multi-function refactoring, or HTML/JS/CSS redesigns (>40 lines), "
            "prefer delegate_code_task(goal, files, instructions) to run a thinking-intensive background worker "
            "while staying responsive for other voice/UI tasks."
        )

    def schemas(self) -> list[dict[str, Any]]:
        return [
            fn_schema(
                "delegate_code_task",
                "Delegate a non-trivial coding, refactoring, or HTML/JS/CSS redesign task to an async background thinking worker. Files are checked out and locked until completion so you can continue handling other user requests.",
                {
                    "goal": {
                        "type": "string",
                        "description": "Clear description of the coding or editing goal to accomplish",
                    },
                    "files": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of file paths to check out, lock, and edit/create",
                    },
                    "instructions": {
                        "type": "string",
                        "description": "Optional detailed implementation notes, constraints, or design requirements",
                    },
                    "apply_mode": {
                        "type": "string",
                        "enum": ["auto", "review"],
                        "description": "Whether to apply changes automatically ('auto', default) or stage them for review ('review')",
                    },
                },
                ["goal", "files"],
            ),
            fn_schema(
                "code_task_status",
                "Check the status of one background coding task (by task_id) or list all recent/active background coding tasks.",
                {
                    "task_id": {
                        "type": "string",
                        "description": "Optional task ID to inspect; omit to list all background coding tasks",
                    },
                },
                [],
            ),
            fn_schema(
                "cancel_code_task",
                "Cancel a running background coding task and immediately release its file locks.",
                {
                    "task_id": {
                        "type": "string",
                        "description": "ID of the background coding task to cancel",
                    },
                },
                ["task_id"],
            ),
        ]

    def classify_risk(self, name: str, args: dict[str, Any], runtime: Any) -> tuple[str, bool, str]:
        del runtime
        if name == "code_task_status":
            tid = str(args.get("task_id") or "").strip()
            return ("read", True, f"check code task status ({tid or 'all'})")
        if name == "cancel_code_task":
            tid = str(args.get("task_id") or "").strip()
            return ("none", True, f"cancel background code task {tid}")
        goal = str(args.get("goal") or "").strip()
        return ("none", True, f"delegate background edit: {goal[:60]}")

    async def execute(self, name: str, args: dict[str, Any], runtime: Any) -> ToolOutcome:
        bg_tasks = getattr(runtime, "bg_tasks", None)
        if bg_tasks is None:
            return ToolOutcome("Background code delegation is not available in this runtime.", ok=False)

        if name == "delegate_code_task":
            goal = str(args.get("goal") or "").strip()
            if not goal:
                return ToolOutcome("delegate_code_task requires a non-empty `goal`.", ok=False)
            raw_files = args.get("files")
            if isinstance(raw_files, str):
                files = [raw_files.strip()] if raw_files.strip() else []
            elif isinstance(raw_files, (list, tuple)):
                files = [str(f).strip() for f in raw_files if str(f).strip()]
            else:
                files = []
            if not files:
                return ToolOutcome("delegate_code_task requires a non-empty `files` list.", ok=False)
            instructions = str(args.get("instructions") or "").strip()
            apply_mode = str(args.get("apply_mode") or "auto").strip().lower()
            if apply_mode not in ("auto", "review"):
                apply_mode = "auto"
            try:
                res = bg_tasks.submit_code_task(
                    goal=goal,
                    files=files,
                    instructions=instructions,
                    apply_mode=apply_mode,
                )
                task = await res if inspect.isawaitable(res) else res
            except Exception as exc:
                return ToolOutcome(str(exc), ok=False)
            if isinstance(task, tuple) and len(task) == 2 and isinstance(task[0], bool):
                ok_flag, payload = task
                if not ok_flag:
                    return ToolOutcome(str(payload), ok=False)
                task = payload
            task_id = getattr(task, "task_id", str(task))
            model_label = getattr(task, "model_label", "background worker")
            return ToolOutcome(
                f"Started background coding task {task_id} on {files} ({model_label}). "
                "Files are checked out and locked until completion; you can tell the user it's running "
                "in the background and continue with other requests."
            )

        if name == "code_task_status":
            task_id = str(args.get("task_id") or "").strip() or None
            try:
                res = bg_tasks.get_status(task_id)
                status_data = await res if inspect.isawaitable(res) else res
            except Exception as exc:
                return ToolOutcome(f"Failed to query code task status: {exc}", ok=False)
            return ToolOutcome(_format_status_result(status_data, task_id))

        if name == "cancel_code_task":
            task_id = str(args.get("task_id") or "").strip()
            if not task_id:
                return ToolOutcome("cancel_code_task requires a non-empty `task_id`.", ok=False)
            try:
                res = bg_tasks.cancel(task_id)
                cancelled = await res if inspect.isawaitable(res) else res
            except Exception as exc:
                return ToolOutcome(f"Failed to cancel code task '{task_id}': {exc}", ok=False)
            if isinstance(cancelled, bool):
                if cancelled:
                    return ToolOutcome(f"Cancelled background coding task {task_id} and released its file locks.")
                return ToolOutcome(
                    f"Could not cancel background coding task '{task_id}' (not found or already finished).",
                    ok=False,
                )
            if isinstance(cancelled, tuple) and len(cancelled) == 2 and isinstance(cancelled[0], bool):
                return ToolOutcome(str(cancelled[1]), ok=cancelled[0])
            if isinstance(cancelled, str):
                return ToolOutcome(cancelled, ok=True)
            if cancelled is None:
                return ToolOutcome(
                    f"Could not cancel background coding task '{task_id}' (not found or already finished).",
                    ok=False,
                )
            return ToolOutcome(f"Cancelled background coding task {task_id}: {cancelled}")

        return ToolOutcome(f"Unknown code_delegate tool '{name}'.", ok=False)


def register() -> ToolPlugin:
    return CodeDelegatePlugin()
