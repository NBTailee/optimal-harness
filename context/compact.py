import tiktoken
import json
import os
from typing import Any
from openai import OpenAI
from dotenv import load_dotenv
from context.trajectory import _construct_trajectory
from prompt.registry import PromptRegistry
from prompt.render import render_prompt

load_dotenv()

prompt_registry = PromptRegistry(
    template_dir=r"C:\Users\leduc\OneDrive\Desktop\NLP\agent-harness\prompt\templates")


client = OpenAI(
    base_url=os.environ.get("BASE_URL"),
    api_key=os.environ.get("OPENROUTER_API_KEY"),
)

MODEL = "deepseek/deepseek-v4.1-flash-1017"

encoder = tiktoken.get_encoding("cl100k_base")


def estimate_tokens(content: Any) -> int:
    text = (
        content
        if isinstance(content, str)
        else json.dumps(content, ensure_ascii=False, default=str)
    )
    return len(encoder.encode(text))


def serialize_tool_result(result: Any) -> str:
    if isinstance(result, str):
        return result

    return json.dumps(
        result,
        ensure_ascii=False,
        indent=2,
        default=str
    )


def compact_tool(
    current_task: str,
    tool_name: str,
    tool_arguments: Any,
    tool_result: str,
    max_output_tokens: int = 3000,
):
    instruction = prompt_registry.get("compact_tool")

    instruction = render_prompt(instruction, {
        "current_task": current_task,
        "tool_name": tool_name,
        "tool_arguments": json.dumps(
            tool_arguments,
            ensure_ascii=False,
            default=str
        ),
        "tool_result": tool_result,
        "max_output_tokens": max_output_tokens
    })

    response = client.responses.create(
        model=MODEL,
        input=instruction
    )

    return response.output_text


def head_tail(text: str, max_tokens: int) -> str:
    """Keep the start and end of text within max_tokens (errors often sit at the end)."""
    tokens = encoder.encode(text)
    if len(tokens) <= max_tokens:
        return text
    head, tail = max_tokens * 2 // 3, max_tokens // 3
    return (encoder.decode(tokens[:head])
            + f"\n\n[... {len(tokens) - head - tail} tokens omitted ...]\n\n"
            + encoder.decode(tokens[-tail:]))


def process_tool_result(
    current_task: str,
    tool_name: str,
    tool_arguments: Any,
    tool_result: Any,
    max_tokens: int = 4000,
    saved_to: str | None = None,
) -> str:
    """Shrink an oversized tool result to max_tokens: LLM summary, else head and tail."""
    raw_result = serialize_tool_result(tool_result)
    # Host-only file: the sandbox cannot see it, so spell out how to open it.
    pointer = (f"\n\n[Full output ({len(raw_result):,} characters) saved on the host at "
               f"{saved_to} . Open it with read_file using this exact path; it is not "
               f"visible inside the sandbox.]" if saved_to else "")

    try:
        compacted = compact_tool(
            current_task=current_task,
            tool_name=tool_name,
            tool_arguments=tool_arguments,
            tool_result=raw_result,
            max_output_tokens=max_tokens * 3 // 4,
        )
        count = estimate_tokens(compacted)
        if count > max_tokens:
            raise ValueError(f"summary too long ({count} > {max_tokens} tokens)")
        print(f"[Tool Middleware] {tool_name}: compacted to {count} tokens")
        return compacted + pointer

    except Exception as e:
        print(f"[Tool Middleware] Compaction failed: {e}")
        return (
            f"[Output too long and summarising failed ({type(e).__name__}: "
            f"{str(e)[:200]}). Showing the start and end only.]\n\n"
            + head_tail(raw_result, max_tokens) + pointer
        )


def compact(messages: list[dict]) -> str:
    # The slice starts mid-conversation: no [SYSTEM]/[TASK] header.
    text = _construct_trajectory(messages, include_all=False)

    instruction = prompt_registry.get("compact")

    summary = client.responses.create(
        model=MODEL,
        instructions=instruction,
        input=text
    )

    return summary.output_text


def prune_messages(
    full_context: list[dict],
    start_idx: int,
    end_idx: int,
    summary: str,
) -> list[dict]:

    summary_message = {
        "role": "assistant",
        "content": (
            f"<compacted_context>\n"
            f"{summary}\n"
            f"</compacted_context>"
        ),
    }

    return (
        full_context[:start_idx]
        + [summary_message]
        + full_context[end_idx:]
    )


def _get_prune_idx(
    full_context: list[dict],
    n_messages: int = 5,
    protected_messages: int = 2,
) -> tuple[int, int]:
    """
    Find a safe message range to compact.

    Returns:
        (start_idx, end_idx)

    The end index is exclusive, following Python slicing conventions.

    Guarantees:
        - Preserves the initial protected messages.
        - Never splits assistant tool calls from their tool results.
        - Preserves at least n_messages recent messages.
        - Preserves incomplete tool-call groups at the end.
        - Raises ValueError if no safe range can be pruned.
    """

    if not isinstance(full_context, list):
        raise TypeError("full_context must be a list.")

    if n_messages < 1:
        raise ValueError("n_messages must be at least 1.")

    if protected_messages < 0:
        raise ValueError("protected_messages cannot be negative.")

    context_len = len(full_context)

    if context_len <= protected_messages + n_messages:
        raise ValueError("Not enough messages to compact.")

    # Each group represents an atomic conversation unit:
    # (start_idx, end_idx), where end_idx is exclusive.
    groups = []

    i = protected_messages

    while i < context_len:
        message = full_context[i]

        if not isinstance(message, dict):
            raise TypeError(f"Invalid message at index {i}.")

        role = message.get("role")

        # Assistant message containing tool calls.
        if role == "assistant" and message.get("tool_calls"):
            tool_calls = message["tool_calls"]

            expected_ids = set()

            for call in tool_calls:
                call_id = call.get("id")

                if not call_id:
                    raise ValueError(
                        f"Missing tool call ID at message index {i}."
                    )

                if call_id in expected_ids:
                    raise ValueError(
                        f"Duplicate tool call ID: {call_id}"
                    )

                expected_ids.add(call_id)

            group_start = i
            received_ids = set()

            i += 1

            # Consume all corresponding tool results.
            while i < context_len:
                next_message = full_context[i]

                if next_message.get("role") != "tool":
                    break

                tool_call_id = next_message.get("tool_call_id")

                if tool_call_id not in expected_ids:
                    raise ValueError(
                        f"Unexpected tool_call_id at index {i}: "
                        f"{tool_call_id}"
                    )

                if tool_call_id in received_ids:
                    raise ValueError(
                        f"Duplicate tool result: {tool_call_id}"
                    )

                received_ids.add(tool_call_id)
                i += 1

            # A missing tool result is allowed only at the end
            # of the conversation. Keep this incomplete group.
            if received_ids != expected_ids:
                if i != context_len:
                    missing = expected_ids - received_ids

                    raise ValueError(
                        "Incomplete tool interaction before the end "
                        f"of history. Missing results: {missing}"
                    )

            groups.append((group_start, i))
            continue

        # A tool result without its preceding assistant tool call
        # indicates malformed conversation history.
        if role == "tool":
            raise ValueError(
                f"Orphan tool result at message index {i}."
            )

        # Ordinary user or assistant message.
        groups.append((i, i + 1))
        i += 1

    # Keep at least n_messages recent messages.
    target_cutoff = context_len - n_messages

    # Move cutoff backward if it falls inside an atomic group.
    safe_cutoff = target_cutoff

    for group_start, group_end in groups:
        if group_start < target_cutoff < group_end:
            safe_cutoff = group_start
            break

    # Ensure we have something meaningful to compact.
    if safe_cutoff <= protected_messages:
        raise ValueError(
            "No complete conversation groups available for pruning."
        )

    # An earlier <compacted_context> falls inside this range on purpose:
    # it is merged into the new summary instead of piling up.
    return protected_messages, safe_cutoff
