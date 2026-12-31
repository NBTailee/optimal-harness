from datetime import date

from tools.todos import todos_prompt


def reminder(turn: int = None, max_turns: int = None):
    plan = todos_prompt()
    today = f"Today: {date.today().isoformat()}"  # the model cannot know the date from training
    if turn is not None and max_turns:
        today += f"\nTurn {turn}/{max_turns} ({max_turns - turn} left)"  # lets the agent finish before the hard stop

    if not plan:
        return {
            "role": "user",
            "content": f"<env>\n{today}\nNo active todo list.\n</env>",
        }

    return {
        "role": "user",
        "content": f"<env>\n{today}\n<todos>\n{plan}\n</todos>\n</env>",
    }
