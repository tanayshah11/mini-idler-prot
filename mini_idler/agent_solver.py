# mini_idler/agent_solver.py

from pathlib import Path
import json
import re
from typing import Any, Callable, Tuple

MULTI_STEP_SYSTEM_PROMPT = """
You are an expert software engineer working on a coding task iteratively.

You can take two types of actions:
1. "run_tests" - Run the pytest test suite to see which tests pass/fail
2. "edit_file" - Edit the starter.py file with new code

Your goal is to make ALL tests pass by iteratively editing the code and running tests.
"""


def _extract_code_from_markdown(text: str) -> str:
    """
    Extract the first Python code block from an LLM response.
    If none found, return the whole text.
    """
    match = re.search(r"```python(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    match = re.search(r"```(.*?)```", text, flags=re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


def _extract_json_from_response(text: str) -> dict[str, Any]:
    """
    Extract JSON from an LLM response.
    Handles both raw JSON and JSON in code blocks.
    """
    original_text = text

    # Try to find JSON in code blocks first
    json_match = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL)
    if json_match:
        text = json_match.group(1).strip()

    # Try to parse as JSON
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try to find JSON object in the text using greedy matching for outermost braces
    # Find the first { and last } to get the full JSON object
    first_brace = text.find("{")
    last_brace = text.rfind("}")

    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        potential_json = text[first_brace : last_brace + 1]
        try:
            return json.loads(potential_json)
        except json.JSONDecodeError:
            pass

    # Try to extract Python code directly if this looks like an edit attempt
    # Look for Python code patterns in the response
    if "def " in original_text or "class " in original_text:
        code = _extract_code_from_markdown(original_text)
        if code and ("def " in code or "class " in code):
            return {
                "type": "edit_file",
                "new_code": code,
                "reasoning": "Extracted code directly from response",
            }

    # Default to run_tests if parsing fails
    return {
        "type": "run_tests",
        "reasoning": "Failed to parse response, defaulting to run_tests",
    }


def _validate_python_code(code: str) -> bool:
    """
    Check if the code is valid Python syntax.
    """
    try:
        compile(code, "<string>", "exec")
        return True
    except SyntaxError:
        return False


def _clean_code(code: str) -> str:
    """
    Clean up code that may have garbage at the beginning or end.
    """
    # Remove any non-ASCII garbage at the start (common LLM issue)
    # Find the first Python-like content
    lines = code.split("\n")
    start_idx = 0

    for i, line in enumerate(lines):
        stripped = line.strip()
        # Look for typical Python file starts
        if (
            stripped.startswith('"""')
            or stripped.startswith("'''")
            or stripped.startswith("#")
            or stripped.startswith("def ")
            or stripped.startswith("class ")
            or stripped.startswith("import ")
            or stripped.startswith("from ")
            or stripped == ""
        ):
            start_idx = i
            break
        # Skip lines that are clearly garbage (non-ASCII heavy or very short nonsense)
        if stripped and not stripped.isascii():
            continue
        # If we find something that looks like code structure, use it
        if "def " in stripped or "class " in stripped or "import " in stripped:
            start_idx = i
            break

    cleaned = "\n".join(lines[start_idx:])

    # Also remove trailing garbage after the last meaningful Python construct
    # Find the last line that looks like Python
    lines = cleaned.split("\n")
    end_idx = len(lines)

    for i in range(len(lines) - 1, -1, -1):
        stripped = lines[i].strip()
        if stripped == "" or stripped.isascii():
            end_idx = i + 1
            if stripped:  # Non-empty ASCII line, this is likely the end
                break

    return "\n".join(lines[:end_idx])


def build_prompt(env_path: Path) -> str:
    instructions = (env_path / "instructions.md").read_text(encoding="utf-8")
    tests = (env_path / "tests" / "test_task.py").read_text(encoding="utf-8")

    return f"""
Here is the Task and the Tests. Write the complete contents of starter.py so that ALL tests pass, while keeping the code clean and idiomatic.

--- TASK (from instructions.md) ---
{instructions}

--- TESTS (tests/test_task.py) ---
{tests}

IMPORTANT:
- Only output the Python code that should go inside starter.py.
- Do NOT include comments about what you are doing.
- Do NOT include ```python fences in your final answer.
- Make sure function/class names and signatures match what the tests expect.
"""


def build_step_prompt(
    env_path: Path, observation: dict[str, Any], history: list[dict[str, Any]]
) -> str:
    """
    Build a prompt for a single step of the multi-step agent.

    Args:
        env_path: Path to the generated environment directory.
        observation: Current observation from the environment.
        history: List of previous steps (action, reward, etc.)

    Returns:
        Prompt string for the LLM.
    """
    env_path = Path(env_path).resolve()

    # Read task instructions
    instructions = (env_path / "instructions.md").read_text(encoding="utf-8")
    tests = (env_path / "tests" / "test_task.py").read_text(encoding="utf-8")

    # Build history summary (last 2 steps)
    history_summary = ""
    if history:
        recent = history[-2:] if len(history) > 2 else history
        history_lines = []
        for h in recent:
            action = h.get("action", {})
            action_type = action.get("type", "unknown")
            reward = h.get("reward", 0)
            obs = h.get("observation", {})
            fail_count = obs.get("num_failing_tests", "N/A")
            history_lines.append(
                f"  - Action: {action_type}, Reward: {reward:.3f}, Failing tests: {fail_count}"
            )
        history_summary = "\n".join(history_lines)
    else:
        history_summary = "  (No previous steps)"

    # Current state
    current_code = observation.get("starter_code", "")
    num_failing = observation.get("num_failing_tests", "Not yet run")
    test_output = observation.get("last_test_output", "")
    step_num = observation.get("step", 0)

    prompt = f"""
You are solving a coding task step by step.

=== TASK INSTRUCTIONS ===
{instructions}

=== TEST FILE (tests/test_task.py) ===
{tests}

=== CURRENT STATE ===
Step: {step_num}
Failing tests: {num_failing}

=== CURRENT starter.py ===
{current_code}

=== LAST TEST OUTPUT ===
{test_output if test_output else "(No tests run yet)"}

=== RECENT HISTORY ===
{history_summary}

=== YOUR TASK ===
Decide what to do next. You can either:
1. Run tests to see current status: {{"type": "run_tests"}}
2. Edit the code: {{"type": "edit_file", "new_code": "<complete new starter.py code>"}}

IMPORTANT:
- If tests haven't been run yet, consider running them first to see what's failing.
- If tests are failing, analyze the output and edit the code to fix the issues.
- When editing, provide the COMPLETE new starter.py content, not just a diff.
- Respond with ONLY a JSON object, no other text.

Your response (JSON only):
"""
    return prompt


def choose_action_with_llm(
    env_path: Path,
    observation: dict[str, Any],
    history: list[dict[str, Any]],
    call_llm: Callable[[str], str],
) -> dict[str, Any]:
    """
    Use the LLM to decide the next action.

    Args:
        env_path: Path to the generated environment directory.
        observation: Current observation from the environment.
        history: List of previous steps.
        call_llm: Callback function to call the LLM.

    Returns:
        Action dictionary with "type" and optionally "new_code".
    """
    prompt = build_step_prompt(env_path, observation, history)
    response = call_llm(prompt)

    action = _extract_json_from_response(response)

    # Validate action
    action_type = action.get("type", "run_tests")
    if action_type not in ["run_tests", "edit_file"]:
        action_type = "run_tests"

    result = {"type": action_type}

    if action_type == "edit_file":
        new_code = action.get("new_code", "")

        # If new_code looks like it has markdown fences, extract the code
        if "```" in new_code:
            new_code = _extract_code_from_markdown(new_code)

        # Clean up any garbage characters
        new_code = _clean_code(new_code)

        # Validate that the code is syntactically valid Python
        if not new_code.strip():
            # Empty code, fall back to run_tests
            return {
                "type": "run_tests",
                "reasoning": "Empty code provided, running tests instead",
            }

        if not _validate_python_code(new_code):
            # Try one more time to extract just the Python parts
            # Look for def or class and take from there
            match = re.search(
                r'((?:"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|#.*\n)*\s*(?:def |class |import |from )[\s\S]*)',
                new_code,
            )
            if match:
                new_code = match.group(1).strip()
                new_code = _clean_code(new_code)

            if not _validate_python_code(new_code):
                # Still invalid, fall back to run_tests
                return {
                    "type": "run_tests",
                    "reasoning": "Generated code has syntax errors, running tests instead",
                }

        result["new_code"] = new_code

    if "reasoning" in action:
        result["reasoning"] = action["reasoning"]

    return result


def solve_environment_with_llm(
    env_path: Path,
    call_llm: Callable[[str], str],
) -> Tuple[Path, str]:
    """
    Use an LLM to generate starter.py for the environment.

    Parameters:
        env_path: Path to the generated environment directory.
        call_llm: A callback function: (prompt: str) -> str
            that will be used to fill up code in the starter.py file.

    Returns:
        (starter_path, raw_model_output)
    """
    env_path = env_path.resolve()
    starter_path = env_path / "starter.py"

    prompt = build_prompt(env_path)
    raw_output = call_llm(prompt)

    code = _extract_code_from_markdown(raw_output)
    starter_path.write_text(code, encoding="utf-8")

    return starter_path, raw_output
