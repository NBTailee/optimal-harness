from dataclasses import dataclass
from typing import Optional


@dataclass
class AgentConfig:
    name: str
    description: str
    max_turns: int = 20
    system_prompt: str = None
    allowed_tools: Optional[list[str]] = None


AGENTS = {}


def register_agent(config: AgentConfig):
    AGENTS[config.name] = config


def get_agent(name: str) -> AgentConfig:
    if name not in AGENTS:
        raise ValueError(f"Unknown agent: {name}")

    return AGENTS[name]


def list_agents():
    return list(AGENTS.keys())

# REGISTER AGENTS


register_agent(
    AgentConfig(
        name="experiment-scientist",
        max_turns=150,
        description=(
            "Runs, monitors and analyses ML experiments on Kaggle with W&B: "
            "writes train.py with AgentRun, pushes, watches fit verdicts, "
            "stops and fixes bad runs, compares runs and reports the best."
        )
    )
)


register_agent(
    AgentConfig(
        name="researcher",
        max_turns=80,
        description=(
            "Reads the competition, the latest error analysis, the tried-ideas log and its "
            "research notes, proposes ranked hypotheses with cost tiers, and researches papers "
            "and docs only for the chosen ones. Never trains, pushes or submits."
        ),
        # No Kaggle push, W&B writes or Codabench: it cannot spend GPU quota or submissions.
        allowed_tools=[
            "read_file", "write_file", "execute_python", "web_search", "web_extract",
            "web_download", "web_browse", "read_skill", "write_todos", "idea_log", "experiment_history",
            "kaggle_list_available_dataset", "wandb_list_runs", "wandb_compare_runs",
        ],
    )
)


register_agent(
    AgentConfig(
        name="solution-scout",
        max_turns=60,
        description=(
            "Finds how earlier teams solved this task or similar ones (shared-task system papers, "
            "Kaggle/Codabench winning write-ups, dataset papers, code) and writes verified ranks, "
            "recipes and ablations to /deliverables/research/prior_solutions.md. Web and notes only."
        ),
        # Web, its own notes and read-only Codabench info: no code execution, idea log, Kaggle,
        # W&B or Codabench submissions.
        allowed_tools=[
            "read_file", "write_file", "web_search", "web_extract", "web_download",
            "web_browse", "read_skill", "write_todos", "codabench_competition_info", "codabench_leaderboard",
        ],
    )
)
