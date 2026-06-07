"""Unit tests for core verifiable agent components."""

from verifiable_agent_rl.data.generate import _demo_for_task, generate_tasks
from verifiable_agent_rl.envs.agent_env import replay_task
from verifiable_agent_rl.envs.sandbox import evaluate_expression, execute_python
from verifiable_agent_rl.envs.tool_env import ToolEnvironment, answers_match
from verifiable_agent_rl.envs.world.engine import WorldConfig
from verifiable_agent_rl.envs.world.generator import generate_world_tasks
from verifiable_agent_rl.envs.world.solver import build_expert_trajectory, solve_world
from verifiable_agent_rl.rewards.verifiable import composite_verifiable_reward, task_success_reward
from verifiable_agent_rl.rollouts.parser import parse_react_completion


def test_calculator():
    assert evaluate_expression("2+3*4") == "14"


def test_python_fibonacci():
    code = "a,b=0,1\nfor _ in range(10): a,b=b,a+b\nprint(a)"
    assert execute_python(code).strip() == "55"


def test_parser_and_replay():
    text = """Thought: compute
Action: calculator
Action Input: {"expression": "2+2"}
Thought: done
Action: submit
Action Input: {"answer": "4"}"""
    parsed = parse_react_completion(text)
    assert not parsed.error
    assert len(parsed.steps) == 2

    env = ToolEnvironment()
    result = env.replay_trajectory(text)
    assert answers_match(result.submitted_answer, "4")


def test_tool_rewards():
    train, _ = generate_tasks(mode="tools", n_train=1, n_eval=0)
    task = train[0]
    demo = _demo_for_task(task)
    msgs = [[{"role": "assistant", "content": demo}]]
    assert task_success_reward(
        msgs,
        [task.answer],
        task_id=[task.id],
        task_type=[task.task_type],
        metadata=[task.metadata or {}],
    )[0] == 1.0


def test_world_generation_and_solver():
    train, _ = generate_world_tasks(n_train=4, n_eval=0, seed=7)
    for task in train:
        config = WorldConfig.from_dict(task.metadata["world"])
        assert solve_world(config) is not None


def test_world_expert_trajectory():
    train, _ = generate_world_tasks(n_train=1, n_eval=0, seed=99)
    task = train[0]
    demo = build_expert_trajectory(WorldConfig.from_dict(task.metadata["world"]))
    result = replay_task(task, demo, answer=task.answer)
    assert result.success, result.error


def test_answer_matching_numeric():
    assert answers_match("3.0", "3")
    assert answers_match("Paris", "paris")
    assert not answers_match("wrong", "right")
