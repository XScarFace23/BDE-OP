"""Shared chat prompts, independent of the ML runtime."""
from typing import Optional

SYSTEM_PROMPT = (
    "You are a business-process anomaly detector. Classify the complete trace as "
    "normal or anomalous. When asked, explain the semantic cause using the activity "
    "names from the trace. Follow the requested answer format and do not invent activities."
)


def user_prompt(trace: str, ask_cause: bool = False) -> str:
    prompt = (
        "In the following business process trace, each executed activity is separated "
        f"by a comma: {trace}. Is this trace normal or anomalous?"
    )
    if ask_cause:
        prompt += " What makes this trace anomalous?"
    return prompt


def assistant_answer(label: str, cause: str = "") -> str:
    answer = f"The trace is {label}."
    if cause:
        answer += f"\n{cause}"
    return answer


def chat_messages(trace: str, label: Optional[str] = None, cause: str = "", training: bool = False):
    ask_cause = bool(cause) or (training and label == "anomalous" and bool(cause))
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt(trace, ask_cause=ask_cause)},
    ]
    if label is not None:
        messages.append({"role": "assistant", "content": assistant_answer(label, cause)})
    return messages
