"""web_download: fetch a paper or text file into the run's downloads folder (spec: specs/paper-reading.md)."""

import html
import ipaddress
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import httpx

from tools.sandbox.model import ToolContext
from tools.web.utils.validation import validate_url

MAX_BYTES = 50 * 1024 * 1024
TIMEOUT_S = 60
MAX_REDIRECTS = 5
RUN_MAX_FILES = 20
RUN_MAX_BYTES = 200 * 1024 * 1024
CONVERT_TIMEOUT_S = 180  # the layout model needs ~1.4 s per page
CONVERT_MAX_PAGES = 100

TEXT_EXTS = {".txt", ".md", ".tex", ".bib", ".csv", ".json", ".yaml", ".yml", ".py", ".ipynb"}
ALLOWED_EXTS = TEXT_EXTS | {".pdf"}
BLOCKED_EXTS = {
    ".exe", ".dll", ".msi", ".bat", ".cmd", ".ps1", ".vbs", ".scr", ".lnk", ".so", ".sh",
    ".jar", ".apk", ".zip", ".tar", ".gz", ".tgz", ".7z", ".rar", ".doc", ".docx", ".docm",
    ".xls", ".xlsx", ".xlsm", ".ppt", ".pptx", ".html", ".htm", ".js", ".svg",
}
CONTENT_TYPE_EXTS = {
    "application/pdf": ".pdf", "text/plain": ".txt", "text/markdown": ".md",
    "text/x-tex": ".tex", "application/x-tex": ".tex", "text/csv": ".csv",
    "application/json": ".json", "text/x-python": ".py", "application/x-yaml": ".yaml",
}
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def _plain(heading: str) -> str:
    """Drop Markdown emphasis from a heading: '**1. Introduction**' -> '1. Introduction'."""
    return re.sub(r"\*+|`|(?<!\w)_|_(?!\w)", "", html.unescape(heading)).strip()


def markdown_outline(text: str) -> list[tuple[str, int, int]]:
    """(heading, first_line, last_line) for each Markdown heading; lines are 1-based."""
    lines = text.splitlines()
    heads = [(i + 1, len(m.group(1)), _plain(m.group(2))) for i, line in enumerate(lines)
             if (m := HEADING_RE.match(line))]
    outline = []
    for k, (start, level, title) in enumerate(heads):
        # A section includes its subsections: it ends before the next heading of the same or higher level.
        end = next((s - 1 for s, lv, _ in heads[k + 1:] if lv <= level), len(lines))
        outline.append((title, start, end))
    return outline


def _check_host(url: str) -> None:
    """validate_url only rejects literal IPs; also resolve the name and reject private targets."""
    validate_url(url)
    host = urlsplit(url).hostname
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise ValueError(f"cannot resolve host {host}: {exc}") from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if not ip.is_global:
            raise ValueError(f"blocked address: {host} resolves to {ip}")
    # shortcut: httpx resolves again (DNS rebinding window); pin the IP if this ever faces hostile DNS.


def _safe_stem(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]", "_", Path(name).name)
    while Path(stem).suffix.lower() in ALLOWED_EXTS | BLOCKED_EXTS:
        stem = stem[: -len(Path(stem).suffix)]
    stem = stem.replace(".", "_").strip("_-")  # one extension only, no hidden files
    return stem[:100] or "download"


def _usage(folder: Path) -> tuple[int, int]:
    """Downloaded files and bytes so far; a .md converted from a sibling .pdf does not count."""
    files = [p for p in folder.iterdir() if p.is_file()
             and not (p.suffix == ".md" and p.with_suffix(".pdf").exists())]
    return len(files), sum(p.stat().st_size for p in files)


def _content_ok(path: Path, ext: str) -> bool:
    with open(path, "rb") as f:
        if ext == ".pdf":
            return f.read(5) == b"%PDF-"
        data = f.read()
    if b"\x00" in data:
        return False
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def _convert_pdf(pdf: Path, md: Path) -> dict:
    """Convert in a child process so a hostile or broken PDF can only kill that process."""
    script = (
        "import sys, json, pymupdf, pymupdf4llm\n"
        "doc = pymupdf.open(sys.argv[1])\n"
        "pages = list(range(min(doc.page_count, int(sys.argv[3]))))\n"
        "text = pymupdf4llm.to_markdown(doc, pages=pages)\n"
        "open(sys.argv[2], 'w', encoding='utf-8').write(text)\n"
        "print(json.dumps({'pages': doc.page_count, 'pages_converted': len(pages),"
        " 'title': (doc.metadata or {}).get('title') or ''}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script, str(pdf), str(md), str(CONVERT_MAX_PAGES)],
        capture_output=True, text=True, timeout=CONVERT_TIMEOUT_S,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else "converter failed")
    md.write_text(_clean_markdown(md.read_text(encoding="utf-8")), encoding="utf-8")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _clean_markdown(text: str) -> str:
    """pymupdf4llm writes italic decimal points as '96 _._ 7'; restore '96.7' so grep finds numbers."""
    return re.sub(r"(\d) _\._ (\d)", r"\1.\2", text)


assert _clean_markdown("96 _._ 7% and 0 _._ 44") == "96.7% and 0.44"


def _fetch(url: str, tmp: Path, budget: int) -> tuple[str, str]:
    """Stream url into tmp with every network check; returns (final_url, content_type)."""
    deadline = time.monotonic() + TIMEOUT_S
    headers = {"User-Agent": "agent-harness-downloader/1.0"}
    with httpx.Client(follow_redirects=False, timeout=30, headers=headers) as client:
        for _ in range(MAX_REDIRECTS + 1):
            _check_host(url)  # again for every redirect target
            with client.stream("GET", url) as resp:
                if resp.is_redirect:
                    url = urljoin(url, resp.headers.get("location", ""))
                    continue
                resp.raise_for_status()
                received = 0
                with open(tmp, "wb") as out:
                    # iter_bytes yields decompressed data, so gzip cannot exceed the limit
                    for chunk in resp.iter_bytes():
                        received += len(chunk)
                        if received > budget:
                            raise ValueError(f"too large: over {budget // (1024 * 1024)} MB")
                        if time.monotonic() > deadline:
                            raise TimeoutError(f"download took longer than {TIMEOUT_S} s")
                        out.write(chunk)
                return url, resp.headers.get("content-type", "").split(";")[0].strip().lower()
    raise ValueError(f"too many redirects (more than {MAX_REDIRECTS})")


def web_download(url: str, filename: str | None = None, context: ToolContext = None) -> str:
    def fail(reason: str) -> str:
        return json.dumps({"success": False, "error": reason}, ensure_ascii=False)

    if context is None:
        return fail("web_download needs a run context")
    folder = (Path(context.deliverables_dir) / "downloads").resolve()
    folder.mkdir(parents=True, exist_ok=True)

    url = re.sub(r"^(https?://(?:www\.)?arxiv\.org)/abs/", r"\1/pdf/", url.strip())
    try:
        _check_host(url)
    except ValueError as exc:
        return fail(str(exc))

    named_ext = Path(filename or urlsplit(url).path).suffix.lower()
    if named_ext in BLOCKED_EXTS:
        return fail(f"file type not allowed: {named_ext}")

    count, used = _usage(folder)
    if count >= RUN_MAX_FILES or used >= RUN_MAX_BYTES:
        return fail(f"per-run limit reached ({RUN_MAX_FILES} files / {RUN_MAX_BYTES // (1024 * 1024)} MB)")

    fd, tmp_name = tempfile.mkstemp(dir=folder, prefix="~dl-", suffix=".part")
    tmp = Path(tmp_name)
    try:
        os.close(fd)
        final_url, content_type = _fetch(url, tmp, min(MAX_BYTES, RUN_MAX_BYTES - used))

        ext = named_ext if named_ext in ALLOWED_EXTS else CONTENT_TYPE_EXTS.get(content_type)
        if not ext:
            return fail(f"file type not allowed: {named_ext or '(none)'} / {content_type or 'unknown'}")
        if not _content_ok(tmp, ext):
            return fail(f"content does not match type {ext}")

        stem = _safe_stem(filename or Path(urlsplit(final_url).path).name or "download")
        target, n = folder / f"{stem}{ext}", 2
        while target.exists():  # never overwrite
            target, n = folder / f"{stem}-{n}{ext}", n + 1
        if target.resolve().parent != folder:
            return fail("unsafe file name")
        tmp.replace(target)
    except (httpx.HTTPError, ValueError, TimeoutError, OSError) as exc:
        return fail(f"{type(exc).__name__}: {exc}")
    finally:
        tmp.unlink(missing_ok=True)

    result = {"success": True, "path": f"/deliverables/downloads/{target.name}",
              "bytes": target.stat().st_size, "text_path": None}
    text_file = target
    if ext == ".pdf":
        md = target.with_suffix(".md")
        try:
            info = _convert_pdf(target, md)
            result.update(info, text_path=f"/deliverables/downloads/{md.name}")
            text_file = md
        except (subprocess.TimeoutExpired, RuntimeError, ValueError) as exc:
            result["conversion_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            return json.dumps(result, ensure_ascii=False, indent=2)
    else:
        result["text_path"] = result["path"]

    text = text_file.read_text(encoding="utf-8", errors="replace")
    outline = markdown_outline(text)
    result["lines"] = len(text.splitlines())
    if outline and not result.get("title"):
        result["title"] = outline[0][0]
    result["outline"] = [{"heading": h, "lines": f"{a}-{b}"} for h, a, b in outline[:80]]
    if not outline:
        result["note"] = "No headings found: read with start_line/max_lines or grep the text file."
    if result.get("pages_converted", 0) < result.get("pages", 0):
        result["note"] = (f"Only pages 1-{result['pages_converted']} of {result['pages']} were converted; "
                          "content after that (usually appendix) is not in the text file.")
    return json.dumps(result, ensure_ascii=False, indent=2)
