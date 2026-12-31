import json
import re
import time
from pathlib import Path

from tools.agents.agent_registry import get_agent

TEMPLATE_DIR = Path(__file__).resolve().parents[2] / "prompt" / "templates"


def _child_tools(config) -> list:
    from tools.registry import TOOL_SCHEMAS

    tools = [t for t in TOOL_SCHEMAS
             if t["function"]["name"] != "delegate_task"]  # no nested agents
    if config.allowed_tools is not None:
        tools = [t for t in tools
                 if t["function"]["name"] in config.allowed_tools]
    return tools


def _system_prompt(config, tools: list, context) -> str:
    from prompt.registry import PromptRegistry
    from prompt.render import render_prompt
    from tools.skills import skills_prompt
    from tools.codabench import codabench_status
    from tools.colab import colab_status_line

    registry = PromptRegistry(template_dir=str(TEMPLATE_DIR))
    role = config.system_prompt or registry.get(config.name) or (
        f"# Sub-agent: {config.name}\n\n{config.description}\n")

    monitor = getattr(context.kaggle_manager, "wandb_monitor", None)
    values = {
        "tools": "\n".join(f"- {t['function']['name']}" for t in tools),
        "skills": skills_prompt(),
        "deliverables_dir": str(context.deliverables_dir),
        "kaggle_sandbox_dir": str(context.kaggle_manager.kernel_executor.kernel_path),
        "wandb_status": "enabled" if monitor else "disabled",
        "wandb_project": monitor.project if monitor else "",
        "codabench_status": codabench_status(getattr(context, "codabench", None)),
        "colab_status": colab_status_line(getattr(context, "colab", None)),
    }
    # Drop the main agent's "delegate every experiment" block.
    base = re.sub(r"<!-- main-agent-only -->.*?<!-- /main-agent-only -->\n?",
                  "", registry.get("agent"), flags=re.S)
    base = render_prompt(base, values)
    role = render_prompt(role, values)
    return (
        f"{role}\n\nYou are a sub-agent. Finish the task you were given and "
        "end with a clear final answer: it is the only thing returned to the "
        f"main agent.\n\n---\n\n{base}"
    )


def _transcript_path(name: str, context) -> Path:
    folder = Path(context.deliverables_dir).parent / "history"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"subagent-{name}-{time.strftime('%Y%m%d-%H%M%S')}.json"


def _save_transcript(path: Path, messages: list) -> str | None:
    from harness import write_json_atomic
    try:
        write_json_atomic(path, messages)
        return str(path)
    except OSError:
        return None


MAX_SESSION_COMPACTIONS = 2  # a session compacted this often may have lost rules and details: start fresh


def _session_path(name: str, context) -> Path:
    return Path(context.deliverables_dir).parent / "history" / f"subagent-{name}-session.json"


def _load_session(name: str, context, round_: int):
    """Return (session, None) if it can be continued, else (None, reason)."""
    path = _session_path(name, context)
    if not path.exists():
        return None, "no previous session"
    try:
        session = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, "previous session file unreadable"
    if session.get("round") != round_:
        return None, f"previous session is from round {session.get('round')}, now round {round_}"
    if session.get("compactions", 0) >= MAX_SESSION_COMPACTIONS:
        return None, f"previous session was compacted {session['compactions']} times"
    if not session.get("messages"):
        return None, "previous session is empty"
    return session, None


def run_subagent(agent_name: str, task: str, session: str = "fresh", context=None) -> str:
    from harness import _run_one, write_json_atomic
    from tools.ideas import current_round
    from tools.todos import TODOS

    if session not in ("fresh", "continue"):
        raise ValueError("session must be 'fresh' or 'continue'")
    config = get_agent(agent_name)
    tools = _child_tools(config)
    round_ = current_round(context)

    previous, reason = (None, None)
    if session == "continue":
        previous, reason = _load_session(config.name, context, round_)
    mode = "continue" if previous else ("fresh" if session == "fresh" else f"fresh (fallback: {reason})")

    print(f"\n[SUBAGENT STARTED] {config.name} [{mode}]")
    print(f"[TASK] {task}")

    session_path = _session_path(config.name, context)
    session_path.parent.mkdir(parents=True, exist_ok=True)
    state = {"round": round_, "compactions": previous.get("compactions", 0) if previous else 0}
    resume = None
    if previous:
        resume = session_path.with_name(session_path.stem + ".resume.json")
        write_json_atomic(resume, previous["messages"])

    def save_session(msgs):
        write_json_atomic(session_path, {**state, "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                         "messages": msgs})

    def on_record(msgs, tr):
        _save_transcript(path, tr)
        try:
            save_session(msgs)
        except OSError:
            pass  # the session is a convenience; the transcript above is the record

    def on_compact():
        state["compactions"] += 1

    # The todo list is global; keep the parent's plan intact.
    parent_todos = [t.copy() for t in TODOS]
    TODOS.clear()
    full = []  # every message, even after context compaction
    path = _transcript_path(config.name, context)
    try:
        _run_one(
            MAX_TURNS=config.max_turns,
            system_prompt=_system_prompt(config, tools, context),
            task=task,
            resume=resume,
            context=context,
            tool_schemas=tools,
            transcript=full,
            on_record=on_record,
            on_compact=on_compact,
        )
    finally:
        TODOS[:] = parent_todos
        transcript = _save_transcript(path, full)  # also on interrupt or crash
        if resume:
            resume.unlink(missing_ok=True)
    print(f"[SUBAGENT FINISHED] {config.name}")

    # Only this delegation's messages: a continued session also holds earlier answers.
    start = max((i for i, m in enumerate(full) if m.get("role") == "user" and m.get("content") == task),
                default=0)
    for message in reversed(full[start:]):
        if (message.get("role") == "assistant" and message.get("content")
                and not message.get("tool_calls")):
            answer = message["content"]
            break
    else:
        answer = (f"Sub-agent stopped after {config.max_turns} turns without "
                  "a final answer.")

    answer = f"[session: {mode}]\n\n{answer}"
    if transcript:
        answer += f"\n\n[full sub-agent transcript: {transcript}]"
    return answer
