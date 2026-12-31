# AutoCompete/AutoModeling Harness

A from-scratch **LLM agent harness** in Python that works on ML competitions: it reads the task, analyses errors, researches ideas, trains on **Kaggle GPUs** (tracked in W&B), submits to **Codabench**, and learns from every result. No agent framework: the OpenAI SDK (any compatible endpoint, OpenRouter by default), a tool registry and a few small modules.

![System overview](assets/system-diagram.png)

## Agents

| Agent                  | Job                                                                                          | Tools | Max turns   |
| ---------------------- | -------------------------------------------------------------------------------------------- | ----- | ----------- |
| `main`                 | plans, analyses errors on CPU, delegates, verifies numbers                                   | 46    | set per run |
| `researcher`           | turns the error analysis into ranked, testable ideas                                         | 14    | 80          |
| `solution-scout`       | finds relevant research papers, best practices, how earlier teams solved the task (web only) | 10    | 60          |
| `experiment-scientist` | the only agent that write training scripts, pushes kernels and submits                       | 54    | 150         |

### main agent

![main agent](assets/agent-main.png)

### researcher

![researcher](assets/agent-researcher.png)

### solution-scout

![solution-scout](assets/agent-solution-scout.png)

### experiment-scientist

![experiment-scientist](assets/agent-experiment-scientist.png)

## Features

- **Research loop:** rounds of error analysis, ideas, then tests cheapest first (`cpu`, `proxy`, `full`). Every idea and result is kept in `ideas.json`, so nothing is repeated.
- **Kaggle training:** pre-flight checks on every push, live progress, W&B fit diagnosis and early stop, busy-queue and GPU quota checks, 12 h limit handling, and a code hash for every run so the best one can be restored.
- **Codabench:** read competitions and leaderboards; submit only when the run allows it, within a budget.
- **Sandbox:** agent code runs in a Docker container with no network, a read-only root filesystem, dropped capabilities, a non-root user, 1 CPU and 2 GB RAM.
- **Web research:** search (Tavily, Exa, Serper), page extraction and browsing, safe paper and code download.
- **Context management:** long tool results are summarised (full text kept on disk) and old history is compacted.
- **Resume:** history is saved after every message; a stopped run continues in the same folder.
- **Skills:** Markdown playbooks loaded on demand (see [Skills](#skills)).

## Agent loop

```mermaid
sequenceDiagram
    autonumber
    participant S as schedule.run_task
    participant H as harness._run_one
    participant C as compact
    participant L as LLM
    participant E as dispatch_tool
    participant T as Tool (sandbox / host / Kaggle)

    S->>T: sandbox.ensure(run_id, deliverables, kaggle_sandbox)
    S->>H: system_prompt, task, ToolContext
    loop each turn (≤ MAX_TURNS)
        alt history too large
            H->>C: compact(older messages)
            C-->>H: <compacted_context> summary
        end
        H->>L: messages + <env> todo reminder + agent's tool list (max_tokens)
        L-->>H: assistant message
        alt no tool calls
            H-->>S: final answer, stop (a cut-off answer gets "continue" instead)
        else tool calls
            loop each tool call
                alt tool not in this agent's list, or same failing call 5+ times
                    H-->>H: refuse with a message (stuck → user-role nudge)
                else
                    H->>E: name, args, context
                    E->>T: run tool (context injected if needed)
                    T-->>E: result dict / text
                    E-->>H: result
                end
                opt result > 4000 tokens (not read_file / delegate_task)
                    H->>H: save full output to tool_outputs/
                    H->>C: process_tool_result()
                    C-->>H: <compact_tool_result> summary + file path
                end
            end
        end
    end
    S->>T: sandbox.destroy(run_id)
    S->>S: write history.json, history_full.json + rollout trajectory
```

## Kaggle training

Experiments run on Kaggle's free GPUs, done by `experiment-scientist`.

Behaviour worth knowing:

- **Metadata writers are partial updates.** Only the arguments passed change. `*_sources` lists are kept unless given (`[]` clears one). `enable_gpu=true` sets `machine_shape: NvidiaTeslaT4`; `enable_gpu=false` removes it. `is_private` changes only when passed.
- **Real JSON booleans.** `kaggle * init` writes `"true"`/`"false"` strings; the init tools and every writer convert them.
- **`kaggle_download_output_files`**: `regex` is a regular expression (a glob like `*.csv` is converted). A full download (no `regex`) first moves the previous version's outputs to `output/archive/<time>/`. Any `*.env` file in the output is deleted. A failed log beautification is reported as `log_warning` and never turns a successful download into a failure. The log is found by the metadata slug.
- **`kaggle_get_output_log`**: logs over 6000 characters come back as head, key lines (errors, `WANDB_OFFLINE`, `STOPPED_BY_*`, metrics) and tail, with the full log's path.
- **`kaggle_training_progress`**: returns `status`, `progress` (`step`, `total_steps`, `percent`, `elapsed_seconds`, `remaining_seconds`, `epoch`, last log lines) and `suggested_wait_seconds`.
- **`nbtailee22/secret-keys`** is added to every kernel's `dataset_sources` on each metadata write and push; other sources are kept.
- **Deletes** need `confirm=True`; creating a public dataset needs `public=True`.

## Colab training (optional)

The same `train.py` and `kernel-metadata.json` also run on a Google Colab VM. When enabled, GPU jobs whose timeout is at most `max_job_hours` (default 2.5) run on Colab and longer ones on Kaggle, which keeps the Kaggle quota for long jobs; proxy runs always go to Colab, and other short jobs go back to Kaggle after 3 Colab VMs were reclaimed or refused in this run (code errors do not count). The harness drives the [`colab` CLI](https://github.com/googlecolab/google-colab-cli) on the host.

1. Install it on its own: `uv tool install google-colab-cli` (or set `COLAB_BIN` to the executable).
2. Sign in once:
   ```bash
   gcloud auth application-default login --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
   ```
   (`COLAB_AUTH=oauth2` uses the CLI's browser login instead.) Check with `colab --auth=adc sessions`.
3. Enable it for a run, since Colab VMs spend paid compute units:
   ```python
   run_task(..., colab={"gpus": ["T4"], "max_hours": 4, "wandb": True})
   ```
   `max_hours` is VM time for the whole run; `max_job_hours` (default 2.5) is the longest job sent to Colab. `wandb: True` copies your `WANDB_API_KEY` to the VM for live monitoring; without it runs log offline.

Only `experiment-scientist` uses it (`colab_push`, `colab_training_progress`, `colab_stop`). The VM is released when a job ends and when the run ends. If the harness process is killed, check `colab sessions` and stop what is left.

## Tools

| Tool                                                                                                      | Runs on                                        | Description                                                                                                                                                                                                                                                                                                                                                                          |
| --------------------------------------------------------------------------------------------------------- | ---------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `read_file`                                                                                               | Host (guarded)                                 | Read a text file; sandbox or host paths. Small files come back whole; long files one page at a time (`start_line`, `max_lines`) or one Markdown section (`section="method"`), with a footer pointing to the next section. A `.pdf` path reads the `.md` copy from `web_download`.                                                                                                    |
| `write_file`                                                                                              | Host (guarded)                                 | `operation` is required: `write` / `append` (need `content`) or `replace` (needs `old_text`, `new_text`), inside `/deliverables` or `/kaggle_sandbox`. Empty content and misplaced arguments are refused, so nothing is overwritten by accident.                                                                                                                                     |
| `delegate_task`                                                                                           | Main agent only                                | Run a sub-agent (`researcher`, `solution-scout`, `experiment-scientist`) on a self-contained brief; returns its final answer and transcript path.                                                                                                                                                                                                                                    |
| `idea_log`, `experiment_history`                                                                          | Host                                           | The research loop's memory: ideas with results, and past runs with scores.                                                                                                                                                                                                                                                                                                           |
| `write_todos`                                                                                             | Memory                                         | Replace the todo list (`pending` / `in_progress` / `done`, max one in progress).                                                                                                                                                                                                                                                                                                     |
| `read_skill`                                                                                              | Host                                           | Return a skill's instructions by name.                                                                                                                                                                                                                                                                                                                                               |
| `write_and_run_temp_file`                                                                                 | Host                                           | Runs Python on the host. Registered but **not given to agents** (`HOST_ONLY_TOOLS` in `tools/registry.py`): it would run with the host's API keys.                                                                                                                                                                                                                                   |
| `execute_python`                                                                                          | Docker                                         | Run Python code in the run's sandbox.                                                                                                                                                                                                                                                                                                                                                |
| `execute_bash`                                                                                            | Docker                                         | Run a Bash command in the run's sandbox.                                                                                                                                                                                                                                                                                                                                             |
| `web_search`                                                                                              | Host → Tavily / Exa / Serper                   | `strategy` (`fallback` or `parallel`) is required. Results are merged and deduplicated, list the `providers` that found them, and carry `published_date` as `YYYY-MM-DD`. Supports `time_range`, `start_date`/`end_date`, `include_domains`/`exclude_domains`.                                                                                                                       |
| `web_extract`                                                                                             | Host → Tavily, then Exa                        | Page text for up to 5 URLs (`query` focuses it). Each failed URL is listed with every provider's error.                                                                                                                                                                                                                                                                              |
| `web_browse`                                                                                              | Host → Tavily (renders JavaScript), Exa        | One page as text plus numbered links (`text [n]` in the body, same-site links first, max 60); navigate by calling it again with a link. `page=` for ~8k-char parts, `find=` for the paragraphs about a keyword. Cached per run (`web_cache/`), max 60 new pages per run, same address checks as `web_download`, warns when a page did not render.                                    |
| `web_download`                                                                                            | Host                                           | Download a `.pdf`/text/code file (allowlist) to `/deliverables/downloads/`. Blocks private addresses (also after DNS and redirects), checks the content matches the type, 50 MB limit, per-run limits. PDFs are converted to Markdown (`pymupdf4llm`, in a child process) and the result lists the outline. Downloaded code is never run.                                            |
| `kaggle_*` (27)                                                                                           | Host → Kaggle CLI                              | See [Kaggle tools](#kaggle-tools).                                                                                                                                                                                                                                                                                                                                                   |
| `wandb_training_metrics`, `wandb_stop_training`, `wandb_compare_runs`, `wandb_sync_kaggle_run`            | Host → W&B API                                 | Live fit check, early stop, leaderboard, offline upload. On when `WANDB_API_KEY` is set; `WANDB_ENABLED=0` turns it off.                                                                                                                                                                                                                                                             |
| `wandb_restore_run`                                                                                       | Host → W&B API (artifacts)                     | Gets back an earlier solution, by default the best run: writes its exact `train.py` to `/kaggle_sandbox/restored/<run>/` (W&B code artifact, else the local code store), returns score, hyperparameters, `code_sha`, Kaggle version and the `run.use_best("model-...:vN")` line to load its weights in the next kernel; `what=["code","model"]` also downloads weights under 500 MB. |
| `wandb_list_projects`, `wandb_create_project`, `wandb_use_project`, `wandb_list_runs`, `wandb_create_run` | Host → W&B API                                 | Browse and create projects, switch the active project, list runs, record a run from the host (`metrics` required; tagged `host`; may take a minute to appear in listings).                                                                                                                                                                                                           |
| `codabench_competition_info`                                                                              | Host → Codabench API                           | Phases (open or not, quota, whether you can submit now, your recent scores), terms, fact sheet, page list and this run's submission budget. `page="..."` returns one page, e.g. the submission format.                                                                                                                                                                               |
| `codabench_leaderboard`                                                                                   | Host → Codabench API                           | A phase's public leaderboard, read-only: rank, participant, team, scores, submission id and date; your own entries flagged `is_me`.                                                                                                                                                                                                                                                  |
| `codabench_download_data`                                                                                 | Host → Codabench, then the signed storage link | Downloads and unzips a phase's `public_data` or `starting_kit` into `deliverables/codabench_data/<id>-<phase>-<which>/` (approved participants only). The token is never sent to the storage host; 500 MB archive / 2 GB unpacked / 5000-file caps; every zip path checked before extracting; cached per run.                                                                        |
| `codabench_submit`                                                                                        | Host → Codabench API, sub-agent only           | Submit a zip to a phase. Refused unless the run allows it. Runs 7 checks before any upload; `dry_run=true` runs only the checks. The final upload steps are never retried, so nothing is submitted twice.                                                                                                                                                                            |
| `codabench_submission_status`                                                                             | Host → Codabench API                           | Status, scores (primary marked) and `suggested_wait_seconds`; log tails when a submission failed. Updates the ledger and, with `wandb_run`, writes the score into that W&B run.                                                                                                                                                                                                      |

Add a tool by writing a function in `tools/` and registering its schema in `tools/registry.py`. If the function has a `context` parameter, `dispatch_tool` injects the run's `ToolContext` automatically.

## Paths

The agent writes one path style everywhere. Host tools translate sandbox paths to the current run's folders:

```mermaid
flowchart LR
    subgraph AgentSees["Agent writes"]
        P1["/deliverables/report.md"]
        P2["/kaggle_sandbox/train.py"]
        P3["notes.md (relative)"]
    end
    subgraph Tools
        WF["write_file · read_file<br/>kaggle download output_path"]
        EX["execute_python · execute_bash"]
    end
    subgraph Host["Host: runs/&lt;run id&gt;/"]
        H1["deliverables/report.md"]
        H2["kaggle_sandbox/train.py"]
    end
    subgraph Container["Docker container"]
        C1["/deliverables"]
        C2["/kaggle_sandbox"]
    end
    P1 & P2 & P3 --> WF
    P1 & P2 --> EX
    WF -->|"_to_host_path()"| H1 & H2
    EX --> C1 & C2
    C1 <-->|bind mount| H1
    C2 <-->|bind mount| H2
```

| Path given                                 | `write_file`          | `read_file`                        | Kaggle `output_path`    |
| ------------------------------------------ | --------------------- | ---------------------------------- | ----------------------- |
| `/deliverables/...`, `/kaggle_sandbox/...` | matching host folder  | matching host folder               | matching host folder    |
| relative                                   | under `/deliverables` | `/deliverables`, then project root | under `/kaggle_sandbox` |
| outside allowed folders                    | denied                | denied                             | denied                  |

| Folder (sandbox)              | Holds                                                                                                                      |
| ----------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| `/deliverables`               | reports, docs, final files; the sandbox working directory                                                                  |
| `/kaggle_sandbox`             | `kernel-metadata.json`, `train.py`, read-only copies of `agent_run.py` and `agent_run_adapters.py`                         |
| `/kaggle_sandbox/.push_build` | what was actually pushed: metadata + `train.py` with `AgentRun` inlined                                                    |
| `/kaggle_sandbox/dataset`     | `dataset-metadata.json` and files to upload                                                                                |
| `/kaggle_sandbox/model`       | `model-metadata.json`                                                                                                      |
| `/kaggle_sandbox/output`      | kernel outputs, `<slug>.log`, `<slug>.pretty.log`, `wandb/`, `archive/<time>/` (previous versions), `datasets/`, `models/` |

## Context compaction

![Context compaction](assets/context-compaction.png)

This is the whole-history layer. Tool-side trimming and tool-result compaction (summary plus a saved full output) also apply.

- The first `protected_messages` (system prompt + task) are never compacted.
- An assistant message with `tool_calls` and all its `tool` results form one atomic group.
- Triggers at `COMPACT_AT_TOKENS` (default 60k). At least `n_messages` recent messages are kept; an earlier `<compacted_context>` is merged into the new summary.

## Sandbox security

```mermaid
flowchart LR
    subgraph Host["Windows host: runs/&lt;run id&gt;/"]
        D["deliverables/"]
        K["kaggle_sandbox/"]
    end
    subgraph C["Container (python:3.12-slim, user 10001)"]
        CD["/deliverables (rw)"]
        CK["/kaggle_sandbox (rw)"]
        Tmp["/tmp tmpfs 256m, noexec"]
        Root["/ read-only"]
    end
    D <--> CD
    K <--> CK
    Net["Network"] -. "--network none" .-x C
```

| Restriction              | Setting                                                                                                |
| ------------------------ | ------------------------------------------------------------------------------------------------------ |
| Network                  | `--network none` (pip and downloads do not work in the sandbox; training with internet runs on Kaggle) |
| Memory / CPU / processes | `2g`, `1` core, `--pids-limit 128`                                                                     |
| Filesystem               | `--read-only`, `/tmp` tmpfs `noexec,nosuid`                                                            |
| Privileges               | `--cap-drop ALL`, `no-new-privileges`, user `10001:10001`                                              |
| Per-call timeout         | `timeout --signal=TERM --kill-after=2s <n>s`                                                           |

Each run gets its own container, `agent-sandbox-<sha256(run_id)[:12]>`, created at the start of `run_task` and removed at the end.

## Setup

1. **Python packages**

   ```bash
   pip install -r requirements.txt
   pip install tiktoken pyyaml kaggle
   ```

2. **`.env`** in the project root (git-ignored; agents cannot read it)

   ```env
   BASE_URL=https://openrouter.ai/api/v1
   OPENROUTER_API_KEY=sk-or-...

   TAVILY_API_KEY=...        # web search; providers without a key are skipped
   EXA_API_KEY=...
   SERPER_API_KEY=...

   WANDB_API_KEY=...         # optional: turns W&B on
   CODABENCH_USERNAME=...    # optional (or CODABENCH_TOKEN)
   CODABENCH_PASSWORD=...
   ```

   The model is `MODEL` in `harness.py` and `context/compact.py`.

3. **Kaggle:** authenticate the `kaggle` CLI (`~/.kaggle/kaggle.json`) and set `KAGGLE_OWNER` in `tools/training_orchestrator/kaggle_executor.py`. The W&B entity is set in `tools/training_orchestrator/wandb_monitor.py`. For W&B inside kernels, create a **private** Kaggle dataset `<owner>/secret-keys` containing `keys/.env` with `WANDB_API_KEY`.

4. **Sandbox image** (the build needs a `requirements.txt` next to the Dockerfile; it may be empty)

   ```bash
   cd tools/sandbox
   docker build -t agent-harness-sandbox:latest .
   ```

## Usage

Run from the project root.

```python
from pathlib import Path
from prompt.registry import PromptRegistry
from tools.registry import list_tools
from tools.skills import skills_prompt
from schedule import run_task, NameSpace

root = Path.cwd()

run_task(
    MAX_TURNS=500,
    prompt_registry=PromptRegistry(template_dir=root / "prompt" / "templates"),
    prompt_name="agent",
    render_dict={"tools": list_tools(), "skills": skills_prompt()},
    task="Compete in Codabench competition <id> and improve the leaderboard score.",
    root=root,
    name_space=NameSpace(task_id="my-task", seed=0, tag=""),
    # Without this the agents can read scores but cannot submit.
    codabench={"competition_id": 1234, "phase_ids": [5678],
               "max_submissions": "daily", "max_total": 20},
)
```

- `max_submissions`: a number for the whole run, or `"daily"` for the phase's daily limit. `max_total` caps the run.
- Pass `resume=Path("runs/<run id>")` to continue a run; a new `task` text is added as a follow-up message.
- Allow only the phases you mean to use: leave out a final phase whose last submission sets the ranking.

## Run output

```
runs/
└── <task_id>-<dd-mm-yyyy_HH-MM-SS>/   # run id: also the W&B project name
    ├── task.md                        # The task text
    ├── deliverables/                  # Files written by the agents (/deliverables)
    │   ├── competition-brief.md       # Task, data, metric, rules
    │   ├── analysis/                  # data_profile.md and round_<r>.md error analysis
    │   ├── research/                  # state.md, proposal_<r>.md, prior_solutions.md, notes.md
    │   ├── downloads/                 # web_download files (+ .md text of PDFs)
    │   └── codabench_data/            # Unzipped public_data / starting_kit
    ├── kaggle_sandbox/                # Kaggle working folder (/kaggle_sandbox)
    │   ├── kernel-metadata.json
    │   ├── train.py                   # Imports AgentRun
    │   ├── agent_run.py  agent_run_adapters.py   # Read-only copies for the agent
    │   ├── .push_build/               # What was actually pushed (AgentRun inlined)
    │   ├── dataset/  model/
    │   └── output/                    # Latest kernel outputs, logs, wandb/, archive/<time>/
    ├── ideas.json                     # Every idea: hypothesis, tier, status, result, why
    ├── experiments.json               # One entry per push: Kaggle version, code_sha, W&B run, score
    ├── code/<kernel>-<code_sha>.py    # Every pushed train.py, never overwritten
    ├── codabench/submissions.json     # Every submission: id, phase, zip sha256, status, scores
    ├── tool_outputs/                  # Full outputs of compacted tool results
    ├── web_cache/                     # Pages read with web_browse
    ├── history/
    │   ├── history.json               # Main agent history as sent (used by resume)
    │   ├── history_full.json          # Every message, uncompacted
    │   └── subagent-<name>-<time>.json   # Transcript of each delegation
    └── rollouts/<task_id>.md          # Readable trajectory
```

## Project structure

```
agent-harness/
├── harness.py                  # Agent loop (_run_one), LLM client, limits, loop protections
├── schedule.py                 # run_task(): run folders, sandbox + Kaggle + W&B setup, resume, saving outputs
├── requirements.txt
├── assets/                     # README diagrams
├── context/
│   ├── compact.py              # Token counting, tool-result and history compaction
│   ├── context.py              # <env> reminder injected every turn (date, turn, todos)
│   └── trajectory.py           # Message history → readable trajectory text
├── prompt/
│   ├── registry.py             # PromptRegistry: loads templates/*.md
│   ├── render.py               # {{variable}} substitution
│   ├── snippets/               # AgentRun (inlined by kaggle_push) + framework adapters
│   └── templates/
│       ├── agent.md            # Main system prompt: environment, paths, delegation, research loop
│       ├── experiment-scientist.md  # Kaggle + W&B experiment workflow, proxy tests, submissions
│       ├── researcher.md       # Idea generation from error analysis
│       ├── solution-scout.md   # Search for prior solutions
│       ├── compact.md          # History compaction prompt
│       └── compact_tool.md     # Tool-result compaction prompt
├── tools/
│   ├── registry.py             # Tool schemas, MAIN_TOOL_SCHEMAS, EXPERIMENT_TOOLS, HOST_ONLY_TOOLS
│   ├── executor.py             # dispatch_tool(): parse args, inject context, return errors as text
│   ├── tools.py                # Tool functions, path translation, Kaggle wrappers
│   ├── codabench.py            # Codabench client, leaderboard, submission checks and ledger
│   ├── ideas.py                # idea_log: ideas, rounds, results (ideas.json)
│   ├── lineage.py              # Code hash and experiment history (experiments.json)
│   ├── todos.py                # write_todos / todos_prompt
│   ├── skills.py               # Skill discovery and read_skill
│   ├── agents/
│   │   ├── agent_registry.py   # AgentConfig + the three sub-agents
│   │   └── subagent.py         # run_subagent(): child loop, prompt, tools, sessions, transcript
│   ├── host/
│   │   └── file_system.py      # HostFilesystem: allowed read/write roots
│   ├── sandbox/
│   │   ├── Dockerfile          # Sandbox image
│   │   ├── docker_executor.py  # docker run / exec / rm
│   │   ├── manager.py          # SandboxManager: ensure / execute / destroy
│   │   └── model.py            # ToolContext, CodabenchPolicy, SandboxConfig
│   ├── training_orchestrator/
│   │   ├── kaggle_executor.py  # Kernel/Dataset/Model executors, validation, log and progress parsing
│   │   ├── kaggle_manager.py   # KaggleManager: bundles the executors + optional W&B monitor
│   │   └── wandb_monitor.py    # WandbMonitor, fit diagnosis (overfit / underfit / diverged)
│   └── web/
│       ├── search.py           # web_search: validation, router, dates, dedup
│       ├── extract.py          # web_extract: provider fallback per URL
│       ├── download.py         # web_download: safety checks, PDF → Markdown, outline
│       ├── browse.py           # web_browse: rendered page, numbered links, paging, find, cache
│       ├── router.py           # WebRouter: fallback / parallel (rank fusion) / single
│       ├── model.py            # Result data models
│       ├── providers/          # Tavily, Exa, Serper
│       └── utils/              # URL validation, normalization, deduplication
└── skills/<name>/SKILL.md      # competition-reading, create-report, data-analysis, decompose-task,
                                # ml-playbook, paper-reading, solution-search
```

## Skills

A skill is a folder under `skills/` with a `SKILL.md`:

```markdown
---
name: my-skill
description: When and why the agent should use this skill.
---

# Instructions

...
```

Names and descriptions go into the system prompt; the agent calls `read_skill("my-skill")` to load the full text when relevant.

`read_skill` results are never summarized (like `read_file`), so a skill is always read word for word.

Included skills:

| Skill                             | Use                                                                                                                                                                                                                                            |
| --------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `competition-reading`             | turn a competition link into `deliverables/competition-brief.md`                                                                                                                                                                               |
| `paper-reading`                   | read a paper section by section with notes on disk                                                                                                                                                                                             |
| `data-analysis`                   | data profile (target, duplicates, leakage, groups, shift, type-specific checks, fixed folds) and per-round error analysis, written to `deliverables/analysis/`. MAIN follows it in step 2 of the research loop.                                |
| `solution-search`                 | prior solutions: shared-task system papers, Kaggle/Codabench write-ups, dataset papers and code, with verified ranks, recipes and ablations, written to `deliverables/research/prior_solutions.md`. The `solution-scout` sub-agent follows it. |
| `ml-playbook`                     | what usually wins, by task type: text classification, NER/spans, text regression, retrieval/reranking, LLM tasks, generation, tabular, time series, images. The researcher loads it every round.                                               |
| `create-report`, `decompose-task` | report writing and task planning                                                                                                                                                                                                               |

## Adding a tool

Write a function in `tools/` and register its schema in `tools/registry.py`. A `context` parameter receives the run's `ToolContext` automatically. Tool errors are returned to the agent as text.

## Notes

- Kaggle runs the newest libraries (transformers 5.x, datasets 4.x): use namespaced Hub ids such as `nyu-mll/glue` and `Trainer(processing_class=...)`.
- Kaggle T4 machines have 2 GPUs; set `CUDA_VISIBLE_DEVICES=0` in `train.py` for an exact batch size.
