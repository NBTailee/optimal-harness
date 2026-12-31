"""Generic file and execution tools.

Extracted from the former tools/tools.py when the Kaggle / W&B / Codabench
surface was removed; only the host-filesystem and sandbox-exec tools remain.
"""
import html
import json
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.sandbox.model import ToolContext

PROJECT_ROOT = Path.cwd().resolve()

SANDBOX_MOUNT_HINT = (
    "Use a sandbox path under /deliverables, a path relative to "
    "/deliverables, or a host path inside an allowed folder."
)


def _sandbox_mounts(context: ToolContext) -> dict[str, Path]:
    """Sandbox mount point -> host folder."""
    return {"/deliverables": Path(context.deliverables_dir).resolve()}


def _to_host_path(
    path: str | Path,
    context: ToolContext,
    mode: str,
    relative_base: Path,
) -> Path:
    """
    Translate a path the agent wrote into an absolute, allowed host path.

    - /deliverables/x                      -> matching host folder
    - relative x                           -> relative_base / x
    - absolute host path                   -> unchanged
    Then enforce the host filesystem read/write roots.
    """
    raw = str(path).strip().replace("\\", "/")
    target = None

    for prefix, host_root in _sandbox_mounts(context).items():
        if raw == prefix or raw.startswith(prefix + "/"):
            target = host_root / raw[len(prefix):].lstrip("/")
            break

    if target is None:
        target = Path(path)
        # "/x" on Windows has no drive, so it is not a real host path.
        if not target.is_absolute() and not raw.startswith("/"):
            target = Path(relative_base) / target

    try:
        return context.host_filesystem._resolve(target.resolve(), mode)
    except PermissionError as exc:
        raise PermissionError(f"{exc}. {SANDBOX_MOUNT_HINT}") from exc
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"File not found: {path} (host: {target})"
        ) from exc



EXEC_MAX_TOKENS = 5000


def _cap_output(result):
    """Keep the start and end of very long stdout/stderr, with a hint to print less."""
    if not isinstance(result, dict):
        return result
    from context.compact import head_tail, estimate_tokens
    for stream in ("stdout", "stderr"):
        text = result.get(stream)
        if isinstance(text, str) and estimate_tokens(text) > EXEC_MAX_TOKENS:
            result[stream] = (head_tail(text, EXEC_MAX_TOKENS)
                              + f"\n[{stream} truncated: {len(text):,} chars. Print less (counts, head(), "
                                "samples), or write the output to a file and read it in parts.]")
    return result


def execute_python(code: str, timeout: int, context: ToolContext):
    return _cap_output(context.sandbox.execute_python(
        run_id=context.run_id,
        code=code,
        timeout=timeout,
    ))


def execute_bash(command: str, timeout: int, context: ToolContext):
    return _cap_output(context.sandbox.execute_bash(
        run_id=context.run_id,
        command=command,
        timeout=timeout,
    ))


def bash(command: str) -> str:
    """Execute a shell command and return its output."""
    try:
        result = subprocess.run(command, shell=True,
                                capture_output=True, text=True, timeout=100)
    except Exception as err:
        return str(err)
    return result.stdout + result.stderr


READ_MAX_CHARS = 12000  # ~3k tokens; PDF-converted lines are whole paragraphs


def read_file(path: str, start_line: int = 1, max_lines: int = 400,
              section: str | None = None, context: ToolContext = None) -> str:
    """
    Read a file, whole if small, otherwise one page or one Markdown section at a time.

    Accepts sandbox paths (/deliverables/...),
    host paths, or relative paths. A relative path is looked up in
    /deliverables first, then in the project root.
    """
    if context is None:
        target = Path(path)
    else:
        deliverables = Path(context.deliverables_dir).resolve()
        candidate = deliverables / path
        base = (
            deliverables
            if not Path(path).is_absolute() and candidate.exists()
            else PROJECT_ROOT
        )
        target = _to_host_path(path, context, "read", relative_base=base)

    if target.name == ".env" or target.name.startswith(".env."):
        return "Error: reading .env files is not allowed."

    if target.suffix.lower() == ".pdf":
        if not target.with_suffix(".md").is_file():
            return f"Error: {path} is a PDF; download it with web_download first (it writes a .md copy)."
        target = target.with_suffix(".md")

    if not target.is_file():
        return f"{path} is not a file (host: {target})"

    try:
        text = target.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return f"Error reading file '{path}': {exc}"

    if not isinstance(start_line, int) or not isinstance(max_lines, int) or start_line < 1 or max_lines < 1:
        return "Error: start_line and max_lines must be positive integers."

    lines = text.splitlines()
    total = len(lines)
    paged = section is not None or start_line != 1
    if not paged and total <= max_lines and len(text) <= READ_MAX_CHARS:
        return text  # small file, no paging arguments: unchanged behaviour

    from tools.web.download import markdown_outline
    outline = markdown_outline(text)
    note = ""
    end = total
    if section is not None:
        # models sometimes write & as &amp;
        wanted = html.unescape(section).lower()
        matches = [o for o in outline if wanted in o[0].lower()]
        if not matches:
            headings = "\n".join(
                f"- {h} (lines {a}-{b})" for h, a, b in outline) or "(no headings)"
            return f"No section matching '{section}' in {path}. Headings:\n{headings}"
        _, start_line, end = matches[0]
        if len(matches) > 1:
            note = " Other matches: " + \
                "; ".join(f"{h} (line {a})" for h, a, _ in matches[1:5]) + "."

    if start_line > total:
        return f"Error: start_line {start_line} is past the end of {path} ({total} lines)."

    out, size, last = [], 0, start_line - 1
    for i in range(start_line - 1, min(end, start_line - 1 + max_lines)):
        if out and size + len(lines[i]) > READ_MAX_CHARS:
            break
        # one minified line must not blow the budget
        out.append(lines[i][:READ_MAX_CHARS])
        size += len(out[-1]) + 1
        last = i + 1

    # Point to the next section first, so reading by section is the obvious next step.
    current = next((h for h, a, _ in reversed(
        outline) if a <= start_line), None)
    following = next((h for h, a, _ in outline if a >
                     (end if section else last)), None)
    parts = [f"lines {start_line}-{last} of {total}"]
    if current:
        parts.append(f'in "{current}"')
    if following:
        parts.append(f'next: section="{following}"')
    if last < end:
        parts.append(f"rest of this part: start_line={last + 1}")
    return "\n".join(out) + "\n\n[" + " · ".join(parts) + "]" + note


def write_file(
    path: str,
    operation: str = "write",
    content: str = "",
    old_text: str = "",
    new_text: str = "",
    replace_many: bool = False,
    allow_empty: bool = False,
    context: ToolContext = None
) -> str:
    """Create, overwrite, append to, or partially edit a project file."""

    if operation not in {"write", "replace", "append"}:
        return (
            "Error: operation must be 'write', "
            "'replace', or 'append'."
        )

    # Guard against a whole-file overwrite when an edit was meant.
    if operation != "replace" and (old_text or new_text):
        return (
            "Error: old_text/new_text are only used with operation='replace'. "
            "Nothing was written."
        )
    if operation in {"write", "append"} and not content and not allow_empty:
        return (
            "Error: content is missing or empty, so nothing was written. Send "
            "the text in `content`. For a long file, write the first part with "
            "operation='write' and add the rest with operation='append'. To "
            "create an empty file on purpose, pass allow_empty=true."
        )
    if operation == "replace" and content and not new_text:
        return (
            "Error: for operation='replace' put the new text in new_text, "
            "not content. Nothing was written."
        )

    # Translate sandbox/relative paths and enforce the write roots.
    # A relative path is relative to /deliverables (sandbox working dir).
    target = _to_host_path(
        path,
        context,
        "write",
        relative_base=Path(context.deliverables_dir).resolve(),
    )

    if not target.is_relative_to(PROJECT_ROOT):
        return "Error: path is outside the project directory."

    if operation == "replace" and not old_text:
        return "Error: old_text cannot be empty."

    if operation == "write":
        # Create parent directories if necessary.
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Successfully wrote {len(content)} characters to {path}."

    if not target.is_file():
        return f"Error: file does not exist: {path}"

    # Read the existing file for append and replace operations.
    existing = target.read_text(encoding="utf-8")

    if operation == "append":
        with target.open("a", encoding="utf-8", newline="") as file:
            file.write(content)
        return f"Successfully appended {len(content)} characters to {path}."

    # operation == "replace"
    matches = existing.count(old_text)

    if matches == 0:
        return "Error: old_text was not found. File unchanged."

    if matches > 1 and not replace_many:
        return (
            f"Error: old_text matched {matches} times. "
            "Provide a more specific section. File unchanged."
        )

    # Replace one occurrence by default, or all if requested.
    count = -1 if replace_many else 1
    updated = existing.replace(old_text, new_text, count)

    target.write_text(updated, encoding="utf-8", newline="")

    replaced = matches if replace_many else 1
    return f"Successfully replaced {replaced} occurrence(s) in {path}."


def write_and_run_temp_file(
    filename: str,
    content: str,
):
    relative_path = Path(filename)

    if relative_path.is_absolute():
        return "Error: Absolute is NOT allowed"

    try:
        with TemporaryDirectory(prefix="agent_") as temp_dir:
            workspace = Path(temp_dir).resolve()
            target_path = (workspace / relative_path).resolve()

            if not target_path.is_relative_to(workspace):
                return "Error: Invalid file path."

            target_path.parent.mkdir(parents=True, exist_ok=True)
            target_path.write_text(content, encoding="utf-8")

            result = subprocess.run(
                [sys.executable, str(target_path)],
                cwd=workspace,
                capture_output=True,
                text=True,
                timeout=200,
            )

            return (
                f"Exit code: {result.returncode}\n"
                f"STDOUT:\n{result.stdout}\n"
                f"STDERR:\n{result.stderr}"
            )

    except subprocess.TimeoutExpired:
        return "Error: Execution Time out after 200s"

