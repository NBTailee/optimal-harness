"""Experiment lineage: which code produced which W&B run and weights (spec: specs/experiment-lineage.md)."""

import hashlib
import json
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

VERSION_RE = re.compile(r"Kernel version (\d+) successfully pushed", re.I)
START_MARK = "# ---- AgentRun (agent-harness) ----"
END_MARK = "# ---- end AgentRun ----"
AGENT_RUN_LINE = "from agent_run import AgentRun\n"
ORIGINAL_PREFIX = "# original: "  # the agent's own import line, kept by kaggle_push after START_MARK
MODEL_DOWNLOAD_MAX_MB = 500
NOTE = "Restored code is the agent's own earlier code; review it before pushing."


def code_sha(text: str) -> str:
    """Hash of the agent's train.py (before AgentRun is inlined), newline-normalised by read_text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _run_dir(context) -> Path:
    return Path(context.deliverables_dir).parent


def read_ledger(context) -> list:
    path = _run_dir(context) / "experiments.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def _write_ledger(context, entries: list) -> None:
    path = _run_dir(context) / "experiments.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)  # atomic: a crash never leaves a half-written ledger


def record_push(context, kernel_id: str, slug: str, code_text: str, stdout: str, no_run: bool,
                stage: str = "full", platform: str = "kaggle") -> dict:
    """Keep a never-overwritten copy of the pushed train.py and add a ledger entry."""
    sha = code_sha(code_text)
    store = _run_dir(context) / "code"
    store.mkdir(parents=True, exist_ok=True)
    path = store / f"{slug}-{sha}.py"
    if not path.exists():
        path.write_text(code_text, encoding="utf-8")
    match = VERSION_RE.search(stdout or "")
    entry = {"kernel": kernel_id, "kaggle_version": int(match.group(1)) if match else None,
             "code_sha": sha, "code_path": f"code/{path.name}", "no_run": bool(no_run),
             "platform": platform,
             "stage": stage,  # "proxy" or "full"; entries written before this field are full runs
             "pushed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
             "wandb_run": None, "best": None, "model_artifact": None, "model_location": None}
    entries = read_ledger(context)
    entries.append(entry)
    _write_ledger(context, entries)
    return entry


def link_run(context, run, monitor) -> dict | None:
    """Fill the ledger entry of this run's push (matched by code_sha) and, once finished, its kaggle_version."""
    sha = run.config.get("code_sha")
    if not sha:
        return None
    entries = read_ledger(context)
    entry = next((e for e in entries if e.get("wandb_run") == run.id), None)
    if entry is None:  # the latest push of this code before the run started (earlier ones may never have run)
        started = str(getattr(run, "created_at", "") or "")[:19]
        entry = next((e for e in reversed(entries) if e.get("code_sha") == sha and not e.get("wandb_run")
                      and not e.get("no_run") and (not started or e.get("pushed_utc", "")[:19] <= started)), None)
    if entry is None:
        return None
    metric, _ = monitor.primary(run)
    value = run.summary.get(f"best/{metric}", run.summary.get(metric)) if metric else None
    entry["wandb_run"] = run.id
    if value is not None:
        entry["best"] = {"metric": metric, "value": value, "step": run.summary.get("best/step")}
    for key in ("model_artifact", "model_location"):
        if run.summary.get(key):
            entry[key] = run.summary.get(key)
    _write_ledger(context, entries)
    # Config writes from the host could clash with the kernel's own while it runs.
    if entry.get("kaggle_version") and run.state != "running" and "kaggle_version" not in run.config:
        monitor.update_config(run.id, {"kaggle_version": entry["kaggle_version"]})
    return entry


def refresh_from_rows(context, metric: str, rows: list) -> None:
    """Fill ledger entries from leaderboard rows (they already carry best value and model artifact)."""
    entries = read_ledger(context)
    by_run = {r.get("id"): r for r in rows if r.get("id")}
    changed = False
    linked = {e.get("wandb_run") for e in entries if e.get("wandb_run")}
    for e in reversed(entries):  # latest push first: re-pushes of the same code mean the earlier ones never ran
        row = by_run.get(e.get("wandb_run"))
        if not row and not e.get("wandb_run") and not e.get("no_run"):
            # never linked (e.g. single-fit runs skip wandb_training_metrics): match by code_sha
            row = next((r for r in rows if r.get("code_sha") == e.get("code_sha") and r.get("id") not in linked), None)
            if row:
                e["wandb_run"] = row["id"]
                linked.add(row["id"])
        if not row:
            continue
        if row.get(metric) is not None:
            e["best"] = {"metric": metric, "value": row[metric], "step": row.get("best_step")}
        for key in ("model_artifact", "model_location"):
            if row.get(key):
                e[key] = row[key]
        changed = True
    if changed:
        _write_ledger(context, entries)


def uninline(text: str) -> str:
    """Pushed script -> the agent's train.py: the inlined AgentRun block back to the import line."""
    start, end = text.find(START_MARK), text.find(END_MARK)
    if start < 0 or end < 0:
        return text
    end = text.find("\n", end)
    end = len(text) if end < 0 else end + 1
    if text[end:end + 1] == "\n":  # the push adds one newline after the snippet
        end += 1
    line = AGENT_RUN_LINE
    after_start = text[start + len(START_MARK):].lstrip("\r\n")
    if after_start.startswith(ORIGINAL_PREFIX):
        line = after_start[len(ORIGINAL_PREFIX):].split("\n", 1)[0].rstrip("\r") + "\n"
    return text[:start] + line + text[end:]


def _find_run(monitor, run_ref: str | None, metric: str | None, goal: str | None):
    api = monitor.api
    api.flush()
    if not run_ref:
        metric, goal, rows = monitor.leaderboard(metric, goal, 1, None)
        if not rows:
            raise ValueError(f"No runs with summary '{metric}' in project '{monitor.project}'.")
        run_ref = rows[0]["id"]
    try:
        run = api.run(f"{monitor.path}/{run_ref}")
        run.id  # noqa: B018  (forces the load, so a bad id fails here)
        return run
    except Exception:
        run = next(iter(api.runs(monitor.path, filters={"display_name": run_ref}, per_page=1)), None)
        if run is None:
            raise ValueError(f"No run '{run_ref}' (id or name) in project '{monitor.project}'.") from None
        return run


def _code_from_wandb(monitor, kernel: str, sha: str) -> str | None:
    try:
        art = monitor.api.artifact(f"{monitor.path}/code-{kernel}:sha-{sha}", type="code")
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(art.download(root=tmp))
            script = next(folder.rglob("*.py"), None)
            return uninline(script.read_text(encoding="utf-8")) if script else None
    except Exception:
        return None


def _code_from_store(context, sha: str) -> str | None:
    runs_root = _run_dir(context).parent  # every harness run on this machine keeps its pushed code
    hit = next(iter(sorted(runs_root.glob(f"*/code/*-{sha}.py"))), None)
    return hit.read_text(encoding="utf-8") if hit else None


def restore_run(context, monitor, run_ref=None, metric=None, goal=None, what=None) -> dict:
    what = set(what or ["code"])
    if not what <= {"code", "model"}:
        raise ValueError("what must contain 'code' and/or 'model'")
    run = _find_run(monitor, run_ref, metric, goal)
    key, run_goal = monitor.primary(run)
    sha, kernel = run.config.get("code_sha"), run.config.get("kaggle_kernel")
    name = re.sub(r"[^A-Za-z0-9_.-]", "-", run.name or run.id)[:80]
    folder = Path(context.kaggle_manager.kernel_executor.kernel_path) / "restored" / name
    hparams = {k: v for k, v in run.config.items()
               if not k.startswith("_") and isinstance(v, (int, float, str, bool))}
    version = run.config.get("kaggle_version")
    if version is None:  # the W&B config write can lag; the local ledger has it at push time
        version = next((e.get("kaggle_version") for e in read_ledger(context)
                        if e.get("wandb_run") == run.id or (sha and e.get("code_sha") == sha and not e.get("no_run"))),
                       None)
        if version is not None and run.state != "running":
            try:  # backfill, so restores from other harness runs see it too
                monitor.update_config(run.id, {"kaggle_version": version})
            except Exception:
                pass
    out = {"success": True, "run": run.name, "id": run.id, "url": run.url,
           "metric": key, "goal": run_goal,
           "value": run.summary.get(f"best/{key}", run.summary.get(key)) if key else None,
           "code_sha": sha, "kaggle_kernel": kernel, "kaggle_version": version,
           "hyperparameters": hparams, "note": NOTE}

    if "code" in what:
        if not sha:
            out["code"] = "not available: this run predates code lineage (no code_sha in its config)"
        else:
            text, source = _code_from_wandb(monitor, kernel, sha), "wandb artifact"
            if text is None or code_sha(text) != sha:  # the local copy is always byte-exact
                local = _code_from_store(context, sha)
                if local is not None:
                    text, source = local, "local code store"
            if text is None:
                out["code"] = (f"not found: no W&B code artifact and no local copy for code_sha {sha}. "
                               f"Kaggle keeps the code in version {out['kaggle_version']} of {kernel}.")
            else:
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "train.py").write_text(text, encoding="utf-8")
                out.update(code=f"/kaggle_sandbox/restored/{name}/train.py", code_source=source,
                           code_sha_verified=code_sha(text) == sha)

    model = run.summary.get("model_artifact")
    out["model_artifact"] = model
    out["model_location"] = run.summary.get("model_location")
    if model:
        out["use_in_next_kernel"] = f'path = run.use_best("{model}")  # after run = AgentRun(...)'
    if "model" in what:
        if not model:
            out["model"] = ("no model artifact: " + (f"weights are at {out['model_location']}"
                            if out["model_location"] else "the run did not call run.save_best(path)"))
        else:
            art = monitor.api.artifact(f"{monitor.path}/{model}", type="model")
            size_mb = (art.size or 0) / (1024 * 1024)
            if size_mb > MODEL_DOWNLOAD_MAX_MB:
                out["model"] = (f"not downloaded: {size_mb:.0f} MB > {MODEL_DOWNLOAD_MAX_MB} MB. "
                                "Load it inside the next kernel with use_in_next_kernel.")
            else:
                target = folder / "model"
                shutil.rmtree(target, ignore_errors=True)
                art.download(root=str(target))
                out["model"] = f"/kaggle_sandbox/restored/{name}/model"
    return out
