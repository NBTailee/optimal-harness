"""
Google Colab as a second training backend, next to Kaggle.

It runs the same /kaggle_sandbox project (kernel-metadata.json, train.py, AgentRun) on a Colab VM.
Some VMs mount /kaggle/input read-only, so the pushed copy of train.py reads its inputs from
COLAB_INPUT instead; /kaggle/working is the same as on Kaggle.

The host calls the `colab` CLI (google-colab-cli). Training runs detached on the VM:
colab_push starts it, colab_training_progress follows it and, when it ends, downloads the
outputs and releases the VM. A VM costs compute units until it is stopped, so every job is
recorded before the VM is requested and the run stops what is left when it ends.
"""

import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
import zipfile
from fnmatch import fnmatch
from pathlib import Path

from tools import lineage
from tools.sandbox.model import ToolContext

KEYS_SOURCE = "nbtailee22/secret-keys"  # Kaggle's key dataset; on Colab the key comes from the host
SECRET_FILES = (".env", "*.env", "kaggle.json", ".netrc", "id_rsa*", "*.pem", "credentials*", "secrets*")
MAX_INPUT_MB = 500
MIN_JOB_SECONDS = 600
MARK = "AHJSON:"
COLAB_INPUT = "/content/kaggle/input"
LOST_SIGNS = ("appears to be lost", "not found", "404")
REFUSED_SIGNS = ("refused", "http 503", "capacity")  # Colab would not allocate a VM
KEEPALIVE_SECONDS = 60
LOSSES_BEFORE_KAGGLE = 3  # reclaimed or refused VMs (not code errors) before short jobs go back to Kaggle
_pingers: dict = {}  # session -> (stop event, thread)


class ColabError(RuntimeError):
    pass


def colab_status_line(policy) -> str:
    """One line for the prompts (`{{colab_status}}`)."""
    if not policy:
        return "disabled (do not use the colab_* tools in this run)"
    wandb = "on" if policy.wandb else "off (runs log offline)"
    return (f"enabled: GPU {', '.join(policy.gpus)} or CPU, {policy.max_hours:g} h of VM time for the whole run, "
            f"GPU jobs of at most {policy.max_job_hours:g} h go to Colab and longer ones to Kaggle, live W&B {wandb}")


def kaggle_route_error(context, timeout: int | None, stage: str = "full") -> str | None:
    """
    Why a Kaggle GPU push must go to Colab instead, or None. A job up to max_job_hours (its timeout)
    goes to Colab, which keeps the Kaggle GPU quota for long jobs. Kaggle is allowed again after
    LOSSES_BEFORE_KAGGLE Colab VMs were reclaimed or refused in this run (a crash in train.py does not count),
    or when the Colab budget cannot hold the job.
    Proxy runs always go to Colab, with no fallback.
    """
    policy = getattr(context, "colab", None)
    if not policy:
        return None
    if stage == "proxy":
        return "Proxy runs go to Colab when it is enabled: use colab_push(stage='proxy'). Do not use Kaggle for them."
    if not timeout or timeout > policy.max_job_hours * 3600:
        return None
    if sum(j["status"] in ("LOST", "REFUSED") for j in _jobs(context)) >= LOSSES_BEFORE_KAGGLE:
        return None
    if (policy.max_hours - _hours_used(context)) * 3600 < max(timeout, MIN_JOB_SECONDS):
        return None
    return (f"This GPU job's timeout ({timeout / 3600:.1f} h) is within {policy.max_job_hours:g} h, so it runs on "
            "Colab: use colab_push with the same timeout. Kaggle's GPU quota is kept for longer jobs.")


# ---------------------------------------------------------------- CLI and ledger

def _dir(context) -> Path:
    path = Path(context.deliverables_dir).parent / "colab"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _cli(context, *args, code: str | None = None, timeout: int = 300) -> str:
    binary = os.environ.get("COLAB_BIN") or shutil.which("colab")
    if not binary:
        raise ColabError("The `colab` CLI is not installed on the host. The user can install it with "
                         "`uv tool install google-colab-cli`, or set COLAB_BIN to its path.")
    command = [binary, f"--auth={os.environ.get('COLAB_AUTH', 'adc')}",
               "--config", str(_dir(context) / "sessions.json"), *map(str, args)]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "NO_COLOR": "1", "TERM": "dumb",
           "COLUMNS": "200"}
    stdin = {"input": code} if code is not None else {"stdin": subprocess.DEVNULL}
    try:
        done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              env=env, timeout=timeout, **stdin)
    except subprocess.TimeoutExpired as exc:
        raise ColabError(f"colab {args[0]} did not answer within {timeout} s") from exc
    if done.returncode != 0:
        output = f"{done.stdout}\n{done.stderr}".strip()[-1000:]
        raise ColabError(f"colab {args[0]} failed (exit {done.returncode}): {output}")
    return done.stdout


def _remote(context, session: str, code: str, timeout: int = 120) -> dict:
    """Run code in the VM's kernel; the code reports back with one `AHJSON:{...}` line."""
    out = _cli(context, "exec", "-s", session, "--timeout", timeout, code=code, timeout=timeout + 60)
    for line in reversed(out.splitlines()):
        if line.startswith(MARK):
            return json.loads(line[len(MARK):])
    raise ColabError(f"No reply from the Colab VM: {out.strip()[-500:]}")


def _jobs(context) -> list:
    path = _dir(context) / "jobs.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def _save(context, job: dict) -> None:
    jobs = [j for j in _jobs(context) if j["session"] != job["session"]] + [job]
    tmp = _dir(context) / "jobs.tmp"
    tmp.write_text(json.dumps(jobs, indent=2), encoding="utf-8")
    tmp.replace(_dir(context) / "jobs.json")


def _open_job(context) -> dict | None:
    return next((j for j in reversed(_jobs(context)) if j["stopped"] is None), None)


def _hours_used(context) -> float:
    return sum((j["stopped"] or time.time()) - j["started"] for j in _jobs(context)) / 3600


def _keep_alive(context, session: str, seconds: float) -> None:
    """
    Ping the kernel while the job runs: training is detached, so the VM can otherwise look idle and be
    reclaimed. Ends when the job is released, or after `seconds`, so a forgotten VM can still time out.
    """
    stop = threading.Event()

    def ping():
        deadline = time.time() + seconds
        while not stop.wait(KEEPALIVE_SECONDS) and time.time() < deadline:
            try:
                _remote(context, session, "print('AHJSON:{}')")
            except Exception:
                pass  # colab_training_progress reports a lost VM

    thread = threading.Thread(target=ping, name=f"keepalive-{session}", daemon=True)
    _pingers[session] = (stop, thread)
    thread.start()


# ---------------------------------------------------------------- push

def _dataset_folder(context, source: str) -> Path:
    """Host folder holding the files of a Kaggle dataset source."""
    root = Path(context.kaggle_manager.kernel_executor.kernel_path)
    own = root / "dataset" / "dataset-metadata.json"
    if own.is_file() and json.loads(own.read_text(encoding="utf-8")).get("id") == source:
        return own.parent
    slug = source.split("/")[-1]
    downloaded = root / "output" / "datasets" / slug
    if downloaded.is_dir() and any(downloaded.iterdir()):
        return downloaded
    raise ValueError(
        f"Dataset {source} is not on the host, and Colab cannot mount Kaggle datasets. Download it first: set "
        f"its id with write_kaggle_dataset_metadata, then kaggle_dataset_download(output_path='output/datasets/{slug}').")


def _build_inputs(context, target: Path, code: str, sources: list, send_key: bool) -> None:
    """One zip: train.py, input/<slug>/... and, if allowed, the W&B key where AgentRun looks for it."""
    size = 0
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("train.py", code.replace("/kaggle/input", COLAB_INPUT))
        for source in sources:
            folder = _dataset_folder(context, source)
            for path in sorted(folder.rglob("*")):
                if (not path.is_file() or path.name == "dataset-metadata.json"
                        or any(fnmatch(path.name.lower(), p) for p in SECRET_FILES)):
                    continue
                size += path.stat().st_size
                if size > MAX_INPUT_MB * 1024 * 1024:
                    raise ValueError(f"The dataset files are over {MAX_INPUT_MB} MB: too large to upload to Colab.")
                bundle.write(path, f"input/{source.split('/')[-1]}/{path.relative_to(folder).as_posix()}")
        if send_key:
            bundle.writestr("input/secret-keys/keys/.env", f"WANDB_API_KEY={os.environ['WANDB_API_KEY']}\n")


LAUNCH = """
import os, subprocess, sys, zipfile
os.makedirs('/kaggle/working', exist_ok=True)
with zipfile.ZipFile('/content/job/inputs.zip') as z:
    z.extractall('/content/kaggle')
os.remove('/content/job/inputs.zip')
cmd = 'timeout -k 60 {seconds} ' + sys.executable + ' -u /content/kaggle/train.py > /content/job/train.log 2>&1; ' \\
      'echo $? > /content/job/exit_code'
subprocess.Popen(['bash', '-c', cmd], cwd='/kaggle/working', start_new_session=True,
                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print('AHJSON:{{"started": true}}')
"""


def colab_push(gpu: str = None, timeout: int = None, stage: str = "full", context: ToolContext = None) -> dict:
    """Start the current /kaggle_sandbox project on a new Colab VM."""
    from tools import tools as host_tools  # imported late: tools.py is large and imports the registry's world

    policy = context.colab
    if not policy:
        return {"success": False, "error": "Colab is not enabled for this run. Use Kaggle, or ask the user."}
    if stage not in ("proxy", "full"):
        return {"success": False, "error": f"stage must be 'proxy' or 'full', got {stage!r}"}
    try:
        job = _open_job(context)
        if job:
            return {"success": False, "error": (
                f"Colab session {job['session']} ({job['kernel']}) is still open. Follow it with "
                "colab_training_progress, or end it with colab_stop, before pushing again.")}

        executor = context.kaggle_manager.kernel_executor
        code = host_tools._agent_run_code(context)  # refuses hand-written W&B code, as kaggle_push does
        metadata = executor.validate_for_push()
        unsupported = [k for k in ("kernel_sources", "model_sources", "competition_sources") if metadata.get(k)]
        if unsupported:
            raise ValueError(f"Colab supports dataset_sources only; {unsupported} need Kaggle.")

        gpu = (gpu or (policy.gpus[0] if metadata.get("enable_gpu") else "")).upper()
        if gpu == "CPU":
            gpu = ""
        if gpu and gpu not in policy.gpus:
            raise ValueError(f"GPU {gpu!r} is not allowed in this run. Allowed: {', '.join(policy.gpus)} or CPU.")

        left = int((policy.max_hours - _hours_used(context)) * 3600)
        if left < MIN_JOB_SECONDS:
            raise ValueError(f"The run's Colab budget of {policy.max_hours:g} h is used up. Do not push; "
                             "report this to the user.")
        if stage == "proxy":
            timeout = timeout or host_tools.PROXY_TIMEOUT_DEFAULT
            if timeout > host_tools.PROXY_TIMEOUT_MAX:
                raise ValueError(f"Proxy runs are capped at {host_tools.PROXY_TIMEOUT_MAX} s.")
        longest = int(policy.max_job_hours * 3600)
        if timeout and timeout > longest:
            raise ValueError(f"Colab runs jobs of at most {policy.max_job_hours:g} h (a free VM can be reclaimed "
                             "after that, losing all outputs). Use kaggle_push for this job.")
        seconds = min(timeout or longest, left)

        send_key = policy.wandb and bool(os.environ.get("WANDB_API_KEY"))
        sources = [s for s in metadata.get("dataset_sources") or [] if s != KEYS_SOURCE]
        source_code = (executor.kernel_path / metadata["code_file"]).read_text(encoding="utf-8")
        slug = executor.kernel_slug()
        session = f"ah-{slug[:30]}-{int(time.time())}"

        with tempfile.TemporaryDirectory() as scratch:
            inputs = Path(scratch) / "inputs.zip"
            _build_inputs(context, inputs, code or source_code, sources, send_key)

            job = {"session": session, "kernel": executor.read_kernel_id(), "gpu": gpu or "CPU", "stage": stage,
                   "timeout_seconds": seconds, "started": time.time(), "stopped": None, "status": "STARTING"}
            _save(context, job)  # before the VM exists, so it can always be found and stopped
            try:
                _cli(context, "new", "-s", session, *(["--gpu", gpu] if gpu else []), timeout=600)
                job["started"] = time.time()
                _remote(context, session, "import os; os.makedirs('/content/job', exist_ok=True); "
                                          "print('AHJSON:{}')")
                _cli(context, "upload", "-s", session, inputs, "/content/job/inputs.zip", timeout=900)
                _remote(context, session, LAUNCH.format(seconds=seconds))
            except Exception as exc:
                # REFUSED: Colab would not give a VM (counts toward falling back to Kaggle); other start errors do not
                _release(context, job, "REFUSED" if any(m in str(exc).lower() for m in REFUSED_SIGNS) else "FAILED_TO_START")
                raise

        job["status"] = "RUNNING"
        _save(context, job)
        _keep_alive(context, session, seconds + 1800)
        output = {"success": True, "session": session, "gpu": job["gpu"], "timeout_seconds": seconds,
                  "wandb": "live" if send_key else "offline",
                  "next_step": "Follow it with colab_training_progress."}
        if timeout and seconds < timeout:
            output["note"] = f"Timeout shortened to {seconds} s, the Colab budget left in this run."
        try:
            entry = lineage.record_push(context, job["kernel"], slug, source_code, "", False, stage,
                                        platform="colab")
            output["code_sha"] = entry["code_sha"]
        except Exception as exc:  # a record must not fail a started job
            output["lineage_error"] = f"{type(exc).__name__}: {exc}"
        return output
    except Exception as exc:
        return {"success": False, "error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------- follow, collect, stop

STATUS = """
import json, os
log = ''
if os.path.exists('/content/job/train.log'):
    with open('/content/job/train.log', 'rb') as f:
        f.seek(max(0, os.path.getsize('/content/job/train.log') - 30000))
        log = f.read().decode('utf-8', 'replace')
code = None
if os.path.exists('/content/job/exit_code'):
    code = open('/content/job/exit_code').read().strip() or None
print('AHJSON:' + json.dumps({'exit_code': code, 'log': log}))
"""

PACK = """
import fnmatch, os, tarfile
skip = %r
def keep(info):
    name = os.path.basename(info.name).lower()
    # links are dropped: W&B writes an absolute latest-run link that a safe extract refuses
    return None if info.issym() or info.islnk() or any(fnmatch.fnmatch(name, p) for p in skip) else info
with tarfile.open('/content/job/outputs.tar.gz', 'w:gz') as tar:
    if os.path.isdir('/kaggle/working'):
        tar.add('/kaggle/working', arcname='.', filter=keep)
print('AHJSON:{}')
""" % (SECRET_FILES,)


def _collect(context, job: dict) -> str:
    """Download the log and /kaggle/working into output/colab/<session>; returns the sandbox path."""
    session = job["session"]
    target = Path(context.kaggle_manager.kernel_executor.output_path) / "colab" / session
    target.mkdir(parents=True, exist_ok=True)
    _remote(context, session, PACK, timeout=600)
    with tempfile.TemporaryDirectory() as scratch:
        archive = Path(scratch) / "outputs.tar.gz"
        _cli(context, "download", "-s", session, "/content/job/outputs.tar.gz", archive, timeout=1800)
        with tarfile.open(archive) as tar:
            tar.extractall(target, filter="data")  # no paths outside target, no special files
    _cli(context, "download", "-s", session, "/content/job/train.log", target / "train.log", timeout=300)
    return f"/kaggle_sandbox/output/colab/{session}"


def _release(context, job: dict, status: str) -> str | None:
    """Stop the VM. Returns an error text if it may still be running."""
    stop, thread = _pingers.pop(job["session"], (None, None))
    if stop:  # wait for a ping in flight, so it cannot touch a stopped session
        stop.set()
        thread.join(200)
    try:
        _cli(context, "stop", "-s", job["session"], timeout=300)
    except Exception as exc:
        if not any(sign in str(exc).lower() for sign in LOST_SIGNS):
            job["status"] = status
            _save(context, job)  # stays open: it keeps counting against the budget until stopped
            return (f"Could not stop Colab session {job['session']}: {exc}. It may still be billing: tell the "
                    "user to stop it.")
    job["status"], job["stopped"] = status, time.time()
    _save(context, job)
    return None


def colab_training_progress(context: ToolContext = None) -> dict:
    """Status and live progress of the open Colab job; collects outputs and frees the VM when it ends."""
    from tools.training_orchestrator.kaggle_executor import parse_progress

    try:
        job = _open_job(context)
        if not job:
            last = _jobs(context)[-1:]
            return {"success": True, "status": last[0]["status"] if last else "NONE",
                    "next_step": "No Colab job is open."}
        try:
            reply = _remote(context, job["session"], STATUS)
        except ColabError as exc:
            if not any(sign in str(exc).lower() for sign in LOST_SIGNS):
                raise
            _release(context, job, "LOST")
            return {"success": False, "status": "LOST",
                    "error": "Colab reclaimed the VM; outputs that were not downloaded are lost."}

        code = reply["exit_code"]
        status = ("RUNNING" if code is None else "COMPLETE" if code == "0"
                  else "TIMEOUT" if code == "124" else "ERROR")
        progress = parse_progress(reply["log"])
        output = {"success": True, "status": status, "session": job["session"], "progress": progress,
                  "colab_hours_used": round(_hours_used(context), 2),
                  "colab_hours_limit": context.colab.max_hours if context.colab else None}
        if status == "RUNNING":
            remaining = progress.get("remaining_seconds")
            wait = 60 if remaining is None else remaining // 2 if remaining > 120 else remaining + 30
            output["suggested_wait_seconds"] = max(30, min(wait, 900))
            return output

        output["suggested_wait_seconds"] = 0
        output["output_dir"] = _collect(context, job)  # on failure the VM stays up and the next call retries
        error = _release(context, job, status)
        if error:
            output["warning"] = error
        output["next_step"] = "Outputs and train.log are in output_dir; the VM is released."
        return output
    except Exception as exc:
        return {"success": False, "error": f"{type(exc).__name__}: {exc}"}


def colab_stop(context: ToolContext = None) -> dict:
    """Stop the open Colab job and free its VM, saving whatever outputs exist."""
    try:
        job = _open_job(context)
        if not job:
            return {"success": True, "next_step": "No Colab job is open."}
        output = {"session": job["session"]}
        try:
            output["output_dir"] = _collect(context, job)
        except Exception as exc:
            output["collect_error"] = f"{type(exc).__name__}: {exc}"
        error = _release(context, job, "STOPPED")
        return {**output, "success": not error, **({"error": error} if error else {})}
    except Exception as exc:
        return {"success": False, "error": f"{type(exc).__name__}: {exc}"}


def stop_all(context) -> None:
    """Run end (also after a crash or Ctrl+C): leave no VM billing. Never raises."""
    try:
        while _open_job(context):
            result = colab_stop(context)
            print(f"[COLAB] run ended, stopped {result.get('session')}: {result.get('error') or 'ok'}")
            if not result["success"]:
                break
    except Exception as exc:
        print(f"[COLAB] could not stop sessions, check `colab sessions`: {type(exc).__name__}: {exc}")
