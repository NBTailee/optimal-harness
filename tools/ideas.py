import json
from datetime import datetime, timezone
from pathlib import Path

SOURCES = {"error-analysis", "paper", "web", "user", "baseline"}
TIERS = {"cpu", "proxy", "full"}
STATUSES = {"proposed", "testing", "cpu-pass", "cpu-fail", "proxy-pass", "proxy-fail",
            "full-pass", "full-fail", "dropped", "error"}
NEEDS_WHY = {"cpu-fail", "proxy-fail", "full-fail", "dropped", "error"}
LIST_CAP = 50
MIN_WHY = 25  # a reason short enough to be useless ("bad", "no gain") is refused


def _path(context) -> Path:
    return Path(context.deliverables_dir).parent / "ideas.json"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _norm(text: str) -> str:
    return " ".join(str(text).lower().split())


def read_ideas(context) -> dict:
    path = _path(context)
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return {"round": data.get("round", 1), "ideas": data.get("ideas", [])}


def current_round(context) -> int:
    return read_ideas(context)["round"]


def _save(context, data: dict) -> None:
    path = _path(context)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)  # atomic: a crash never leaves a half-written log


def _check(name: str, value, allowed: set):
    if value not in allowed:
        raise ValueError(f"{name} must be one of {sorted(allowed)}, got {value!r}")


def _find(data: dict, idea_id: str) -> dict:
    for idea in data["ideas"]:
        if idea["id"] == idea_id:
            return idea
    raise ValueError(f"Unknown idea id {idea_id!r}; use idea_log(action='list')")


def _row(idea: dict) -> str:
    res = idea.get("result") or {}
    score = (f"{res.get('value')} vs {res.get('baseline')} ({res.get('stage', '?')})"
             if res else "-")
    return (f"{idea['id']} | r{idea['round']} | {idea['tier']} | {idea['status']} | "
            f"{idea['hypothesis'][:120]} | {score}")


def idea_log(action: str, id: str = None, hypothesis: str = None, source: str = None,
             tier: str = None, expected_gain: str = None, parent: str = None,
             refs: list = None, status: str = None, result: dict = None,
             experiments: list = None, why: str = None, round: int = None,
             context=None) -> dict:
    """One tool for the whole log: list, get, add, update, next_round."""
    data = read_ideas(context)

    if action == "list":
        ideas = [i for i in reversed(data["ideas"])
                 if (status is None or i["status"] == status)
                 and (round is None or i["round"] == round)]
        out = {"round": data["round"], "count": len(ideas),
               "columns": "id | round | tier | status | hypothesis | result vs baseline (stage)",
               "rows": [_row(i) for i in ideas[:LIST_CAP]]}
        if len(ideas) > LIST_CAP:
            out["note"] = f"Showing the newest {LIST_CAP}; filter by status or round to see others."
        return out

    if action == "get":
        return _find(data, id)

    if action == "next_round":
        data["round"] += 1
        _save(context, data)
        return {"round": data["round"]}

    if action == "add":
        if not hypothesis or not source or not tier:
            raise ValueError("add needs hypothesis, source and tier")
        _check("source", source, SOURCES)
        _check("tier", tier, TIERS)
        if parent is not None:
            _find(data, parent)
        dup = next((i for i in data["ideas"] if _norm(i["hypothesis"]) == _norm(hypothesis)), None)
        if dup:
            return {"success": False, "duplicate_of": dup["id"], "status": dup["status"],
                    "why": dup.get("why"),
                    "error": "This hypothesis is already logged; update that entry instead."}
        now = _now()
        idea = {"id": f"I{len(data['ideas']) + 1}", "round": data["round"],
                "hypothesis": hypothesis, "source": source, "tier": tier,
                "expected_gain": expected_gain, "parent": parent, "status": "proposed",
                "result": None, "experiments": [], "why": None, "refs": list(refs or []),
                "created_utc": now, "updated_utc": now}
        data["ideas"].append(idea)
        _save(context, data)
        return {"success": True, "id": idea["id"], "round": idea["round"]}

    if action == "update":
        idea = _find(data, id)
        if status is not None:
            _check("status", status, STATUSES)
            reason = why or idea.get("why") or ""
            if status in NEEDS_WHY and len(reason.strip()) < MIN_WHY:
                raise ValueError(
                    f"status {status!r} needs a why of at least {MIN_WHY} characters that states the "
                    "cause and the numbers, e.g. 'no gain: +0.001 vs baseline 0.925, within seed noise "
                    "(seed spread 0.004)' or 'error: CUDA OOM at batch 16, max_len 256 on T4'. Future "
                    "rounds decide what to explore from it.")
            idea["status"] = status
        if result is not None:
            if not isinstance(result, dict):
                raise ValueError("result must be an object like "
                                 "{'metric': ..., 'value': ..., 'baseline': ..., 'stage': ...}")
            idea["result"] = result
        if experiments:
            idea["experiments"].extend(experiments)
        if refs:
            idea["refs"].extend(refs)
        if why is not None:
            idea["why"] = why
        idea["updated_utc"] = _now()
        _save(context, data)
        return {"success": True, "idea": idea}

    raise ValueError("action must be one of list, get, add, update, next_round")


def experiment_history(context=None) -> dict:
    """Read-only score history: every Kaggle push and every Codabench submission of this run."""
    from tools.codabench import _ledger as codabench_ledger
    from tools.lineage import read_ledger

    pushes = [{"kernel": e.get("kernel"), "version": e.get("kaggle_version"),
               "stage": e.get("stage", "full"), "pushed_utc": e.get("pushed_utc"),
               "code_sha": e.get("code_sha"), "best": e.get("best"), "wandb_run": e.get("wandb_run")}
              for e in read_ledger(context) if not e.get("no_run")]
    subs = [{"submission_id": s.get("submission_id"), "phase_id": s.get("phase_id"),
             "created_utc": s.get("created_utc"), "status": s.get("status"),
             "scores": s.get("scores"), "zip": s.get("zip"), "wandb_run": s.get("wandb_run")}
            for s in codabench_ledger(context)]
    scored = [s for s in subs if isinstance(s.get("scores"), dict) and s["scores"]]
    return {"pushes": pushes, "submissions": subs,
            "note": ("best values in pushes are each run's own validation metric; submission scores "
                     "come from Codabench on the hidden eval set. Compare the two to judge how well "
                     "validation predicts the leaderboard."),
            "submissions_scored": len(scored)}
