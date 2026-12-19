from __future__ import annotations

from typing import Dict, List

from las_mbpp.telemetry import event, observe


CODING_SYSTEM_PROMPT = (
    "You are a precise Python coding assistant.\n"
    "Return exactly one Python code block with the complete function implementation.\n"
    "Use only Python standard library.\n"
    "Do not include explanations, markdown outside the code block, or test code."
)

CONSENSUS_SYSTEM_PROMPT = (
    "You are a senior code reviewer selecting the strongest candidate implementation.\n"
    "Return strict JSON only."
)


def worker_system(task):
    if "dataset" not in task or "evalplus" in task:
        return CODING_SYSTEM_PROMPT
    return "Solve the task using the available evidence. Follow its exact output instructions."


def consensus_system(task):
    if "dataset" not in task or "evalplus" in task:
        return CONSENSUS_SYSTEM_PROMPT
    return "Select the strongest candidate response. Return strict JSON only."


def evidence(task, agent, round_index):
    if "facts" not in task:
        return ""
    agents, facts = task["agents"], task["facts"]
    if len(agents) != len(facts) or len(set(agents)) != len(agents):
        raise ValueError("Expected one unique worker per evidence holder")
    indices = list(range(len(facts))) if task["dataset"] == "hiddenbench-full" else [agents.index(agent)]
    event("worker_access", agent=agent, round_index=round_index, fact_indices=indices)
    prefix = "- " if round_index else ""
    return "\n\nYour assigned evidence:\n" + "\n".join(prefix + facts[i] for i in indices)


def format_tests_for_prompt(tests: List[str], limit: int = 5) -> str:
    if not tests:
        return "# No tests provided."
    subset = tests if limit <= 0 else tests[:limit]
    lines = [f"{idx + 1}. {case}" for idx, case in enumerate(subset)]
    if limit > 0 and len(tests) > limit:
        lines.append(f"... ({len(tests) - limit} more tests omitted)")
    return "\n".join(lines)


@observe("prompt.debate_initial", "processing")
def build_debate_initial_prompt(
    *,
    task_description: str,
    function_stub: str,
    function_name_from_tests: str,
    tests: List[str],
    agent_name: str,
    tests_preview_limit: int = 5,
    include_official_test_examples: bool = True,
    benchmark_name: str = "MBPP",
    benchmark: dict | None = None,
) -> str:
    if benchmark is not None:
        return f"You are Debate Agent {agent_name}.\n\n{task_description}" + evidence(benchmark, agent_name, 1)
    tests_block = ""
    if include_official_test_examples:
        tests_text = format_tests_for_prompt(tests, limit=tests_preview_limit)
        tests_block = "Official test examples:\n" f"{tests_text}\n\n"
    return (
        f"You are Debate Agent {agent_name}.\n"
        f"Write a correct implementation for the {benchmark_name} task.\n"
        f"Required function name from official tests: {function_name_from_tests}\n\n"
        f"Problem:\n{task_description}\n\n"
        f"Function stub:\n{function_stub}\n\n"
        f"{tests_block}"
        "Return only one Python code block."
    )


@observe("prompt.debate_revision", "processing")
def build_debate_revision_prompt(
    *,
    task_description: str,
    function_stub: str,
    function_name_from_tests: str,
    tests: List[str],
    agent_name: str,
    own_code: str,
    peer_codes: Dict[str, str],
    tests_preview_limit: int = 5,
    include_official_test_examples: bool = True,
    benchmark: dict | None = None,
) -> str:
    if benchmark is not None:
        peers = "\n\n".join(f"Agent {agent}:\n{answer}" for agent, answer in peer_codes.items())
        return (f"You are Debate Agent {agent_name}. Revise your answer after comparing peer responses.\n\n"
                f"{task_description}\n\nYour previous answer:\n{own_code}\n\n{peers}"
                + evidence(benchmark, agent_name, 2))
    tests_block = ""
    if include_official_test_examples:
        tests_text = format_tests_for_prompt(tests, limit=tests_preview_limit)
        tests_block = "Official test examples:\n" f"{tests_text}\n\n"
    peer_chunks = []
    for peer_name in sorted(peer_codes):
        peer_chunks.append(f"Agent {peer_name} code:\n{peer_codes[peer_name]}")
    peers_text = "\n\n".join(peer_chunks) if peer_chunks else "No peer code provided."
    return (
        f"You are Debate Agent {agent_name} in the final debate round.\n"
        "Revise your implementation after reading peer implementations.\n"
        f"Required function name from official tests: {function_name_from_tests}\n\n"
        f"Problem:\n{task_description}\n\n"
        f"Function stub:\n{function_stub}\n\n"
        "Your previous code:\n"
        f"{own_code}\n\n"
        "Peer implementations:\n"
        f"{peers_text}\n\n"
        f"{tests_block}"
        "Return only one Python code block."
    )


@observe("prompt.consensus", "processing")
def build_consensus_prompt(
    *,
    task_description: str,
    function_stub: str,
    function_name_from_tests: str,
    tests: List[str],
    candidate_codes: Dict[str, str],
    tests_preview_limit: int = 5,
    include_official_test_examples: bool = True,
    benchmark: dict | None = None,
) -> str:
    if benchmark is not None:
        candidates = "\n\n".join(f"Candidate {k}:\n{v}" for k, v in candidate_codes.items())
        return (f"{task_description}\n\n{candidates}\n\nSelect the best candidate. Return only JSON of the form "
                '{"selected_agent": "' + "|".join(candidate_codes) + '", "reason": "short reason"}')
    tests_block = ""
    if include_official_test_examples:
        tests_text = format_tests_for_prompt(tests, limit=tests_preview_limit)
        tests_block = "Official test examples:\n" f"{tests_text}\n\n"
    candidates_text = []
    for name in sorted(candidate_codes):
        candidates_text.append(f"Candidate {name}:\n{candidate_codes[name]}")
    joined_candidates = "\n\n".join(candidates_text)
    return (
        "Select the single best implementation from candidates A, B, and C.\n"
        f"Required function name from official tests: {function_name_from_tests}\n\n"
        f"Problem:\n{task_description}\n\n"
        f"Function stub:\n{function_stub}\n\n"
        f"{tests_block}"
        "Candidate implementations:\n"
        f"{joined_candidates}\n\n"
        "Return strict JSON with this schema only:\n"
        '{"selected_agent": "A|B|C", "reason": "short reason"}'
    )


@observe("prompt.reflection", "processing")
def build_reflection_prompt(
    *,
    task_description: str,
    function_stub: str,
    function_name_from_tests: str,
    selected_code: str,
    benchmark: dict | None = None,
) -> str:
    if benchmark is not None:
        return f"Reflect on the selected answer and improve it if needed.\n\n{task_description}\n\nSelected answer:\n{selected_code}"
    return (
        "Reflect on the selected code and improve it if needed.\n"
        f"Required function name from official tests: {function_name_from_tests}\n\n"
        f"Problem:\n{task_description}\n\n"
        f"Function stub:\n{function_stub}\n\n"
        "Selected code:\n"
        f"{selected_code}\n\n"
        "Return only one Python code block."
    )


@observe("prompt.verification", "processing")
def build_verification_prompt(
    *,
    task_description: str,
    function_stub: str,
    function_name_from_tests: str,
    reflected_code: str,
    tests: List[str],
    tests_preview_limit: int = 5,
    include_official_test_examples: bool = True,
    benchmark: dict | None = None,
) -> str:
    if benchmark is not None:
        return f"Check the answer for errors and revise it if needed.\n\n{task_description}\n\nAnswer:\n{reflected_code}"
    tests_block = ""
    if include_official_test_examples:
        tests_text = format_tests_for_prompt(tests, limit=tests_preview_limit)
        tests_block = "Official test examples:\n" f"{tests_text}\n\n"
    return (
        "Verify this implementation against the task and likely edge cases.\n"
        "If you find issues, fix them.\n"
        f"Required function name from official tests: {function_name_from_tests}\n\n"
        f"Problem:\n{task_description}\n\n"
        f"Function stub:\n{function_stub}\n\n"
        "Current code:\n"
        f"{reflected_code}\n\n"
        f"{tests_block}"
        "Return only one Python code block."
    )


@observe("prompt.error_correction", "processing")
def build_error_correction_prompt(
    *,
    task_description: str,
    function_stub: str,
    function_name_from_tests: str,
    verified_code: str,
    test_feedback: str,
    tests: List[str],
    tests_preview_limit: int = 5,
    benchmark: dict | None = None,
) -> str:
    if benchmark is not None:
        return (f"Return the final answer, correcting any errors.\n\n{task_description}\n\n"
                f"Previous answer:\n{verified_code}\n\nPublic format check:\n{test_feedback}")
    tests_text = format_tests_for_prompt(tests, limit=tests_preview_limit)
    return (
        "The verified code was tested. And might have passed or failed.\n"
        "If it passed all test cases, you don't need to do any modifications and just return the previous code.\n"
        "If it failed on some cases, fix it based on the test feedback. Focus on the specific test cases that failed.\n"
        f"Required function name from official tests: {function_name_from_tests}\n\n"
        f"Problem:\n{task_description}\n\n"
        f"Function stub:\n{function_stub}\n\n"
        "Code to fix:\n"
        f"{verified_code}\n\n"
        "Official test examples:\n"
        f"{tests_text}\n\n"
        "Test feedback:\n"
        f"{test_feedback}\n\n"
        "Return only one Python code block."
    )
