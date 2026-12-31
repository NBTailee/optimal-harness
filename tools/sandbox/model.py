from dataclasses import dataclass, field
from pathlib import Path

from tools.training_orchestrator.kaggle_manager import KaggleManager
from tools.sandbox.manager import SandboxManager
from tools.host.file_system import HostFilesystem


@dataclass
class CodabenchPolicy:
    """Set per run by the person starting it; without it codabench_submit refuses."""
    competition_id: int
    phase_ids: list[int] | None = None  # None = any phase of the competition
    max_submissions: int | str = 1      # number = per harness run (all agents); "daily" = phase's per-day limit, resets each UTC day
    max_total: int | None = None        # optional cap across the whole run, any mode

    def __post_init__(self):
        m = self.max_submissions
        if m != "daily" and not (isinstance(m, int) and not isinstance(m, bool) and m > 0):
            raise ValueError(f"max_submissions must be a positive int or 'daily', not {m!r}")
        t = self.max_total
        if t is not None and not (isinstance(t, int) and not isinstance(t, bool) and t > 0):
            raise ValueError(f"max_total must be a positive int, not {t!r}")


@dataclass
class ColabPolicy:
    """Set per run; without it colab_push refuses. A Colab VM spends paid compute units."""
    gpus: list[str] = field(default_factory=lambda: ["T4"])  # first one is the default; CPU is always allowed
    max_hours: float = 4.0   # VM time for the whole run
    wandb: bool = False      # copy the host's WANDB_API_KEY to the VM for live monitoring
    # GPU jobs up to this long go to Colab, longer ones to Kaggle (a free Colab VM was reclaimed after ~2.7 h)
    max_job_hours: float = 2.5

    def __post_init__(self):
        self.gpus = [g.upper() for g in self.gpus]
        # The CLI silently picks an A100 for a name it does not know, so check here.
        unknown = set(self.gpus) - {"T4", "L4", "G4", "A100", "H100"}
        if unknown or not self.gpus:
            raise ValueError(f"gpus must be a non-empty list of T4, L4, G4, A100, H100, not {self.gpus}")
        if not (self.max_hours > 0 and self.max_job_hours > 0):
            raise ValueError(f"max_hours and max_job_hours must be positive, not {self.max_hours!r}, "
                             f"{self.max_job_hours!r}")


@dataclass
class ToolContext:
    run_id: str
    deliverables_dir: Path

    sandbox: SandboxManager
    kaggle_manager: KaggleManager
    host_filesystem: HostFilesystem
    codabench: CodabenchPolicy | None = None
    colab: ColabPolicy | None = None


@dataclass
class SandboxConfig:
    memory: str = "2g"
    memory_swap: str = "2g"
    cpus: float = 1.0
    pids_limit: int = 128
    timeout: int = 60
    tmpfs_size: str = "256m"
