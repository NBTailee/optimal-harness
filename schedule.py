import re
import shutil
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass
import os
from harness import _run_one, write_json_atomic
import json
from prompt.registry import PromptRegistry
from prompt.render import render_prompt
from context.trajectory import _construct_trajectory
from tools.sandbox.model import ToolContext, CodabenchPolicy, ColabPolicy
from tools.codabench import codabench_status
from tools.colab import colab_status_line, stop_all as stop_colab
from tools.training_orchestrator.kaggle_executor import KernelExecutor, ModelExecutor, DatasetExecutor
from tools.training_orchestrator.kaggle_manager import KaggleManager
from tools.registry import MAIN_TOOL_SCHEMAS
from tools.training_orchestrator.wandb_monitor import WandbMonitor, wandb_enabled
from tools.sandbox.manager import SandboxManager
from tools.host.file_system import HostFilesystem


def get_current_time():
    current_datetime = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
    return current_datetime.replace(" ", "_").replace("/", "-").replace(":", "-")


def validate_tag(tag: str) -> None:
    """Check a tag's shape: it becomes a path segment and must not spell a seed segment."""
    if not tag:
        return
    if not re.fullmatch(r"[A-Za-z0-9_.][A-Za-z0-9_.\-]*", tag):
        raise ValueError(
            f"tag {tag!r} must be [A-Za-z0-9_.-] with no leading '-' and "
            f"no '/': it becomes a path segment and a run-id segment"
        )
    if re.match(r"s\d+(-|$)", tag):
        raise ValueError(
            f"tag {tag!r} spells a seed segment; pass --seed instead so "
            f"seeded and tagged namespaces can never collide"
        )


def ns(
    task_id: str, *, seed: int | None = None, tag: str = ""
) -> str:

    validate_tag(tag)
    out = f"{task_id}"
    if seed is not None:
        out += f"-s{int(seed)}"
    if tag:
        out += f"-{tag}"
    return out


@dataclass
class NameSpace:

    task_id: str
    seed: int
    tag: str

    def __str__(self) -> str:
        return ns(self.task_id, seed=self.seed, tag=self.tag)

    def task_dir(self, root: Path):
        return Path(root) / "runs" / self.run_id()

    def run_id(self):
        current = get_current_time()
        return f"{self.task_id}-{current}"


def resume_paths(resume) -> tuple[Path, Path]:
    """resume = a run folder (runs/<id>) or a history file in it -> (run folder, history file).
    A run folder resumes from history.json, or history_full.json if the run crashed before writing it."""
    resume = Path(resume)
    if resume.is_dir():
        run_dir = resume
        history = next((run_dir / "history" / n for n in ("history.json", "history_full.json")
                        if (run_dir / "history" / n).is_file()), None)
        if history is None:
            raise FileNotFoundError(f"no history/history.json or history_full.json in {run_dir}")
    else:
        if not resume.is_file():
            raise FileNotFoundError(resume)
        history, run_dir = resume, resume.parent.parent  # runs/<id>/history/<file>
    if not (run_dir / "deliverables").is_dir():
        raise ValueError(f"{run_dir} is not a run folder (no deliverables/)")
    return run_dir, history


def _write_file(path: Path, content: str):
    path = Path(path)
    path.write_text(content, encoding="utf-8")


class Scheduler:
    def __init__(
        self,
        MAX_TURNS: int,
        prompt_registry: PromptRegistry,
        prompt_name: str,
        render_dict: dict,
        root: Path,
        name_space: NameSpace,
        resume: Path = None,
        codabench: dict | None = None,
        colab: dict | None = None,
    ):
        """codabench: e.g. {"competition_id": 1234, "phase_ids": [5678], "max_submissions": 2}
        allows Codabench submissions in this run; without it the agent cannot submit.
        colab: e.g. {"gpus": ["T4"], "max_hours": 4, "wandb": True} lets the agent also train on Google Colab."""
        self.colab = ColabPolicy(**colab) if colab else None
        self.codabench = CodabenchPolicy(**codabench) if codabench else None
        self.MAX_TURNS = MAX_TURNS
        self.prompt_registry = prompt_registry
        self.prompt_name = prompt_name
        self.render_dict = render_dict
        self.root = root
        self.name_space = name_space
        # Resume reuses the run folder, so files, W&B project and Kaggle ids stay the same.
        self.resume_dir, self.resume = resume_paths(resume) if resume else (None, None)

    def build(self):
        if not (Path(self.root) / "runs").is_dir():
            os.mkdir(Path(self.root) / "runs")
            print(f"[CREATE] {Path(self.root) / "runs"} folder")

        task_dir = self.resume_dir or self.name_space.task_dir(self.root)
        task_dir.mkdir(parents=True, exist_ok=True)

        self.task_dir = task_dir
        print(f"[{'RESUME' if self.resume_dir else 'CREATE'}] {task_dir} folder")

        deliverables_dir = task_dir / "deliverables"
        deliverables_dir.mkdir(parents=True, exist_ok=True)

        # create kaggle sandbox dir inside deliverables
        kaggle_sandbox_dir = task_dir / "kaggle_sandbox"
        kaggle_sandbox_dir.mkdir(parents=True, exist_ok=True)

        # AgentRun and its examples, readable at /kaggle_sandbox; kaggle_push inlines agent_run.py.
        for name in ("agent_run.py", "agent_run_adapters.py"):
            shutil.copy(Path(self.root) / "prompt" / "snippets" /
                        name, kaggle_sandbox_dir / name)

        # render prompt
        self.render_dict["deliverables_dir"] = str(deliverables_dir)
        self.render_dict["kaggle_sandbox_dir"] = str(kaggle_sandbox_dir)
        self.render_dict["wandb_status"] = "enabled" if wandb_enabled(
        ) else "disabled"
        wandb_project = task_dir.name  # run id, e.g. test-wb-26-11-2026_22-13-10
        self.render_dict["wandb_project"] = wandb_project
        self.render_dict["tools"] = "\n".join(
            f"- {t['function']['name']}" for t in MAIN_TOOL_SCHEMAS)

        # Tool context preparation
        host_system = HostFilesystem(
            allowed_roots_read=[self.root], allowed_roots_write=[deliverables_dir, kaggle_sandbox_dir])
        sandbox_manager = SandboxManager()

        # Kaggle executors init
        kaggle_id = task_dir.name  # task_dir is runs/<run id>
        kernel_executor = KernelExecutor(
            kernel_path=kaggle_sandbox_dir, output_path=kaggle_sandbox_dir / "output", kernel_id=f"nbtailee22/{kaggle_id}")

        dataset_path = Path(kaggle_sandbox_dir / "dataset")
        dataset_path.mkdir(parents=True, exist_ok=True)
        dataset_executor = DatasetExecutor(
            dataset_path=dataset_path, dataset_id=f"nbtailee22/{kaggle_id}-dataset", timeout=6000)

        model_path = Path(kaggle_sandbox_dir / "model")
        model_path.mkdir(parents=True, exist_ok=True)
        model_executor = ModelExecutor(
            model_path=model_path, model_ref=f"nbtailee22/{kaggle_id}-model", timeout=2000)

        # One W&B project per schedule run; every training run of the task goes in it.
        wandb_monitor = None
        if wandb_enabled():
            wandb_monitor = WandbMonitor(project=wandb_project)
            try:
                created = wandb_monitor.ensure_project(wandb_project)
                print(
                    f"[W&B] {'created' if created else 'using'} project {wandb_monitor.path}")
            except Exception as exc:
                # W&B also creates the project on the first logged run.
                print(f"[W&B] could not create project {wandb_project}: {exc}")

        kaggle_manager = KaggleManager(
            kernel_executor,
            dataset_executor,
            model_executor,
            wandb_monitor
        )

        self.tool_context = ToolContext(
            run_id=str(self.name_space),
            deliverables_dir=deliverables_dir,
            sandbox=sandbox_manager,
            kaggle_manager=kaggle_manager,
            host_filesystem=host_system,
            codabench=self.codabench,
            colab=self.colab,
        )
        self.render_dict["codabench_status"] = codabench_status(self.codabench)
        self.render_dict["colab_status"] = colab_status_line(self.colab)

        # start Docker container; a fresh one, since a kernel restart can leave the old one
        # running with another run's folders mounted (the name comes from the namespace)
        self.tool_context.sandbox.destroy(run_id=self.tool_context.run_id)
        self.tool_context.sandbox.ensure(
            run_id=self.tool_context.run_id,
            workspace=deliverables_dir,
            kaggle=kaggle_sandbox_dir
        )

    def run(self, task: str):

        history_dir = self.task_dir / "history"
        history_dir.mkdir(parents=True, exist_ok=True)
        if self.resume:
            # This session rewrites the history files; keep the earlier ones.
            backup = history_dir / f"before-resume-{get_current_time()}"
            backup.mkdir()
            for f in history_dir.glob("history*.json"):
                shutil.copy2(f, backup / f.name)
            print(f"[RESUME] from {self.resume}; earlier history kept in {backup}")
            original = (self.task_dir / "task.md").read_text(encoding="utf-8") if (self.task_dir / "task.md").exists() else ""
            if task and task.strip() != original.strip():
                with open(self.task_dir / "task.md", "a", encoding="utf-8") as f:
                    f.write(f"\n\n---\n## Resumed {get_current_time()}\n\n{task}\n")
                print("[RESUME] new task added as a user message")
            else:
                task = None  # the same task again: just continue
        else:
            # write task.md file that contain the information of task
            _write_file(self.task_dir / "task.md", task)

        system_prompt = self.prompt_registry.get(self.prompt_name)
        system_prompt = render_prompt(system_prompt, self.render_dict)

        full_history = []  # uncompacted; history.json stays the resumable state
        output = None

        def checkpoint(messages, transcript):
            write_json_atomic(history_dir / "history.json", messages)
            write_json_atomic(history_dir / "history_full.json", transcript)

        try:
            output = _run_one(self.MAX_TURNS, system_prompt, task,
                              self.resume, context=self.tool_context,
                              tool_schemas=MAIN_TOOL_SCHEMAS,
                              transcript=full_history, on_record=checkpoint)
        finally:
            # Runs on crash or Ctrl+C too: no leaked container, transcript kept.
            stop_colab(self.tool_context)
            self.tool_context.sandbox.destroy(run_id=self.tool_context.run_id)
            write_json_atomic(history_dir / "history_full.json", full_history)

        write_json_atomic(history_dir / "history.json", output)

        rollout_dir = self.task_dir / "rollouts"
        rollout_dir.mkdir(parents=True, exist_ok=True)
        _write_file(
            rollout_dir / f"{self.name_space.task_id}.md",
            _construct_trajectory(output)
        )


def run_task(
    MAX_TURNS: int,
    prompt_registry: PromptRegistry,
    prompt_name: str,
    render_dict: dict,
    task: str,
    root: Path,
    name_space: NameSpace,
    resume: Path = None,
    codabench: dict | None = None,
    colab: dict | None = None,
):
    """Build and run in one call (kept for existing notebooks)."""
    scheduler = Scheduler(MAX_TURNS, prompt_registry, prompt_name,
                          render_dict, root, name_space, resume, codabench, colab)
    scheduler.build()
    scheduler.run(task)
    return scheduler
