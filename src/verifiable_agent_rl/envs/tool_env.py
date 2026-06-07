"""Knowledge base and tool execution for agent environments."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from verifiable_agent_rl.envs.sandbox import evaluate_expression, execute_python

KNOWLEDGE_BASE: dict[str, str] = {
    "water_formula": "H2O",
    "water_boiling_point_c": "100",
    "gold_atomic_number": "79",
    "carbon_atomic_number": "6",
    "oxygen_atomic_number": "8",
    "hydrogen_atomic_number": "1",
    "pi_digits": "3.141592653589793",
    "speed_of_light_m_s": "299792458",
    "earth_moon_distance_km": "384400",
    "python_creator": "Guido van Rossum",
    "python_first_release_year": "1991",
    "transformer_paper_year": "2017",
    "attention_paper_authors": "Vaswani et al.",
    "capital_france": "Paris",
    "capital_japan": "Tokyo",
    "capital_brazil": "Brasilia",
    "capital_canada": "Ottawa",
    "capital_australia": "Canberra",
    "largest_planet": "Jupiter",
    "smallest_planet": "Mercury",
    "fibonacci_10": "55",
    "prime_17": "17",
    "binary_1010_decimal": "10",
}


@dataclass
class ToolStep:
    thought: str
    action: str
    action_input: dict
    observation: str


@dataclass
class TrajectoryResult:
    steps: list[ToolStep] = field(default_factory=list)
    submitted_answer: str | None = None
    success: bool = False
    error: str | None = None
    tool_call_count: int = 0


class ToolEnvironment:
    """Execute agent tool calls against verifiable backends."""

    MAX_STEPS = 8

    def run_tool(self, action: str, action_input: dict) -> tuple[str, bool]:
        """Returns (observation, is_terminal)."""
        action = action.strip().lower()

        if action == "calculator":
            expr = action_input.get("expression") or action_input.get("expr") or action_input.get("input", "")
            return evaluate_expression(str(expr)), False

        if action == "python":
            code = action_input.get("code") or action_input.get("input", "")
            return execute_python(str(code)), False

        if action == "lookup":
            key = str(action_input.get("key") or action_input.get("query") or action_input.get("input", "")).strip()
            key_norm = re.sub(r"[\s-]+", "_", key.lower())
            if key_norm in KNOWLEDGE_BASE:
                return KNOWLEDGE_BASE[key_norm], False
            # fuzzy: substring match
            for kb_key, value in KNOWLEDGE_BASE.items():
                if key_norm in kb_key or kb_key in key_norm:
                    return value, False
            return f"Error: no entry for key '{key}'", False

        if action == "submit":
            answer = action_input.get("answer") or action_input.get("input", "")
            return f"Submitted: {answer}", True

        return f"Error: unknown tool '{action}'", False

    def replay_trajectory(self, completion_text: str) -> TrajectoryResult:
        """Parse a ReAct-style completion and execute tools to verify outcome."""
        from verifiable_agent_rl.rollouts.parser import parse_react_completion

        parsed = parse_react_completion(completion_text)
        result = TrajectoryResult()

        if parsed.error:
            result.error = parsed.error
            return result

        submitted = None
        for step in parsed.steps:
            observation, terminal = self.run_tool(step.action, step.action_input)
            result.steps.append(
                ToolStep(
                    thought=step.thought,
                    action=step.action,
                    action_input=step.action_input,
                    observation=observation,
                )
            )
            result.tool_call_count += 1
            if terminal:
                submitted = step.action_input.get("answer") or step.action_input.get("input")
                break
            if result.tool_call_count >= self.MAX_STEPS:
                result.error = "max steps exceeded"
                break

        result.submitted_answer = str(submitted) if submitted is not None else None
        return result


def normalize_answer(text: str) -> str:
    """Normalize answers for fuzzy matching."""
    text = text.strip().lower()
    text = re.sub(r"[,$]", "", text)
    text = re.sub(r"\s+", " ", text)
    # strip trailing period
    text = text.rstrip(".")
    return text


def answers_match(predicted: str | None, gold: str) -> bool:
    if predicted is None:
        return False
    pred_norm = normalize_answer(str(predicted))
    gold_norm = normalize_answer(str(gold))
    if pred_norm == gold_norm:
        return True
    # numeric tolerance
    try:
        pred_f = float(pred_norm)
        gold_f = float(gold_norm)
        return abs(pred_f - gold_f) < 1e-6 * max(1.0, abs(gold_f))
    except ValueError:
        return False
