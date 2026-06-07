"""ReAct-style action parser for agent completions."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

ACTION_PATTERN = re.compile(
    r"Thought:\s*(?P<thought>.*?)\s*Action:\s*(?P<action>[a-zA-Z_]+)\s*Action Input:\s*(?P<input>\{.*?\})(?=\s*(?:Thought:|Observation:|$))",
    re.DOTALL | re.IGNORECASE,
)

# Fallback: simpler line-by-line parser
STEP_HEADER = re.compile(r"^Thought:\s*(.*)$", re.IGNORECASE | re.MULTILINE)
ACTION_LINE = re.compile(r"^Action:\s*(\S+)\s*$", re.IGNORECASE | re.MULTILINE)
INPUT_LINE = re.compile(r"^Action Input:\s*(\{.*\})\s*$", re.IGNORECASE | re.MULTILINE)


@dataclass
class ParsedStep:
    thought: str
    action: str
    action_input: dict


@dataclass
class ParsedCompletion:
    steps: list[ParsedStep] = field(default_factory=list)
    error: str | None = None


def _parse_json_input(raw: str) -> dict:
    raw = raw.strip()
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
        return {"input": parsed}
    except json.JSONDecodeError:
        # bare string fallback
        return {"input": raw.strip('"')}


def parse_react_completion(text: str) -> ParsedCompletion:
    """Extract Thought/Action/Action Input steps from model output."""
    text = text.strip()
    if not text:
        return ParsedCompletion(error="empty completion")

    steps: list[ParsedStep] = []

    # Try block regex first
    for match in ACTION_PATTERN.finditer(text):
        try:
            action_input = _parse_json_input(match.group("input"))
        except Exception as exc:  # noqa: BLE001
            return ParsedCompletion(error=f"invalid action input JSON: {exc}")
        steps.append(
            ParsedStep(
                thought=match.group("thought").strip(),
                action=match.group("action").strip().lower(),
                action_input=action_input,
            )
        )

    if steps:
        return ParsedCompletion(steps=steps)

    # Line-oriented fallback
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        thought = ""
        action = ""
        action_input: dict | None = None

        while i < len(lines):
            m = STEP_HEADER.match(lines[i])
            if m:
                thought = m.group(1).strip()
                i += 1
                break
            i += 1

        while i < len(lines):
            m = ACTION_LINE.match(lines[i])
            if m:
                action = m.group(1).strip().lower()
                i += 1
                break
            if STEP_HEADER.match(lines[i]):
                break
            i += 1

        while i < len(lines):
            m = INPUT_LINE.match(lines[i])
            if m:
                action_input = _parse_json_input(m.group(1))
                i += 1
                break
            if STEP_HEADER.match(lines[i]) or ACTION_LINE.match(lines[i]):
                break
            i += 1

        if action and action_input is not None:
            steps.append(ParsedStep(thought=thought, action=action, action_input=action_input))
        elif action:
            return ParsedCompletion(error=f"missing Action Input for action '{action}'")
        else:
            break

    if not steps:
        return ParsedCompletion(error="no valid Thought/Action/Action Input steps found")

    return ParsedCompletion(steps=steps)
