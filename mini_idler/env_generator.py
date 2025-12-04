"""
Environment Generator for Mini-Idler.

This module handles the generation of coding environments from task specifications.
Each generated environment includes:
- instructions.md: Task description and requirements
- starter.py: Skeleton code for the solution
- tests/test_task.py: Pytest test cases
- meta.json: Metadata about the environment
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class EnvironmentGenerator:
    """Generates coding environments from task specifications."""

    def __init__(self, tasks_file: str | Path | None = None):
        """
        Initialize the generator with a tasks file.

        Args:
            tasks_file: Path to the JSON file containing task specifications.
                       Defaults to example_tasks/builtin_tasks.json
        """
        if tasks_file is None:
            # Find the package root directory
            package_dir = Path(__file__).parent.parent
            self.tasks_file = package_dir / "example_tasks" / "builtin_tasks.json"
        else:
            self.tasks_file = Path(tasks_file)
        self.tasks = self._load_tasks()

    def _load_tasks(self) -> dict[str, dict[str, Any]]:
        """Load tasks from the JSON file."""
        if not self.tasks_file.exists():
            raise FileNotFoundError(f"Tasks file not found: {self.tasks_file}")

        with open(self.tasks_file, "r", encoding="utf-8") as f:
            tasks_list = json.load(f)

        # Convert list to dict keyed by task_id
        return {task["task_id"]: task for task in tasks_list}

    def list_tasks(self) -> list[dict[str, Any]]:
        """
        List all available tasks.

        Returns:
            List of task summaries with id, title, and difficulty.
        """
        return [
            {
                "task_id": task["task_id"],
                "title": task["title"],
                "difficulty": task["difficulty"],
            }
            for task in self.tasks.values()
        ]

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        """
        Get a specific task by ID.

        Args:
            task_id: The unique identifier of the task.

        Returns:
            The task specification or None if not found.
        """
        return self.tasks.get(task_id)

    def generate_environment(
        self, task_id: str, output_dir: str | Path | None = None
    ) -> Path:
        """
        Generate a complete coding environment for a task.

        Args:
            task_id: The unique identifier of the task.
            output_dir: Directory where the environment will be created.
                       Defaults to generated/<task_id>

        Returns:
            Path to the generated environment directory.

        Raises:
            ValueError: If the task_id is not found.
        """
        task = self.get_task(task_id)
        if task is None:
            raise ValueError(f"Task not found: {task_id}")

        # Determine output directory
        if output_dir is None:
            package_dir = Path(__file__).parent.parent
            output_path = package_dir / "generated" / task_id
        else:
            output_path = Path(output_dir)

        # Create directory structure
        output_path.mkdir(parents=True, exist_ok=True)
        tests_dir = output_path / "tests"
        tests_dir.mkdir(exist_ok=True)

        # Generate all files
        self._generate_instructions(task, output_path)
        self._generate_starter(task, output_path)
        self._generate_tests(task, tests_dir)
        self._generate_meta(task, output_path)

        return output_path

    def _generate_instructions(self, task: dict[str, Any], output_dir: Path) -> None:
        """Generate the instructions.md file."""
        instructions = f"""# {task["title"]}

## Difficulty
{task["difficulty"].capitalize()}

## Description
{task["description"]}

## Function Signature
```python
{task["function_signature"]}
```

## Requirements
{self._format_requirements(task.get("requirements", []))}

## Examples
{self._format_examples(task.get("examples", []))}

## Constraints
{self._format_constraints(task.get("constraints", []))}

## Hints
{self._format_hints(task.get("hints", []))}
"""

        instructions_path = output_dir / "instructions.md"
        with open(instructions_path, "w", encoding="utf-8") as f:
            f.write(instructions)

    def _generate_starter(self, task: dict[str, Any], output_dir: Path) -> None:
        """Generate the starter.py file."""
        function_name = task["function_name"]
        function_signature = task["function_signature"]

        # Check if task has pre-generated starter_code (from LLM ingestion)
        if "starter_code" in task and task["starter_code"]:
            starter_code = f'''"""
{task["title"]}

Implement the {function_name} function/class according to the instructions.
"""


{task["starter_code"]}
'''
        else:
            # Extract parameters from signature for docstring
            params_hint = task.get("params_hint", "See instructions.md for parameter details.")
            return_hint = task.get("return_hint", "See instructions.md for return value details.")

            # Detect if this is a class-based task
            is_class = function_signature.strip().startswith("class ")

            if is_class:
                # For class-based tasks, generate a proper class skeleton
                starter_code = f'''"""
{task["title"]}

Implement the {function_name} class according to the instructions.
"""


{function_signature}
        """
        {task["description"][:100]}{"..." if len(task["description"]) > 100 else ""}

        Args:
            {params_hint}
        """
        # TODO: Initialize your data structures here
        pass

    def get(self, key: int) -> int:
        """
        Retrieve a value from the cache.

        Args:
            key: The key to look up.

        Returns:
            The value if found, -1 otherwise.
        """
        # TODO: Implement this method
        raise NotImplementedError("Please implement the get method")

    def put(self, key: int, value: int) -> None:
        """
        Insert or update a value in the cache.

        Args:
            key: The key to insert/update.
            value: The value to store.
        """
        # TODO: Implement this method
        raise NotImplementedError("Please implement the put method")
'''
            else:
                # For function-based tasks
                starter_code = f'''"""
{task["title"]}

Implement the {function_name} function according to the instructions.
"""


{function_signature}
    """
    {task["description"][:100]}{"..." if len(task["description"]) > 100 else ""}

    Args:
        {params_hint}

    Returns:
        {return_hint}
    """
    # TODO: Implement this function
    raise NotImplementedError("Please implement the {function_name} function")
'''

        starter_path = output_dir / "starter.py"
        with open(starter_path, "w", encoding="utf-8") as f:
            f.write(starter_code)

    def _generate_tests(self, task: dict[str, Any], tests_dir: Path) -> None:
        """Generate the tests/test_task.py file."""
        function_name = task["function_name"]
        function_signature = task["function_signature"]
        test_cases = task.get("test_cases", [])

        # Detect if this is a class-based task
        is_class = function_signature.strip().startswith("class ")

        if is_class:
            # Generate class-based tests
            test_code = self._generate_class_tests(task, function_name)
        else:
            # Generate function-based tests
            test_code = self._generate_function_tests(task, function_name)

        test_path = tests_dir / "test_task.py"
        with open(test_path, "w", encoding="utf-8") as f:
            f.write(test_code)

        # Create __init__.py in tests directory
        init_path = tests_dir / "__init__.py"
        with open(init_path, "w", encoding="utf-8") as f:
            f.write('"""Test package for the coding environment."""\n')

    def _generate_function_tests(self, task: dict[str, Any], function_name: str) -> str:
        """Generate tests for function-based tasks."""
        test_cases = task.get("test_cases", [])
        edge_cases = task.get("edge_cases", [])

        # Generate test functions
        test_functions = []
        for i, test_case in enumerate(test_cases):
            input_args = test_case["input"]
            expected = test_case["expected"]
            description = test_case.get("description", f"Test case {i + 1}")

            # Format the input arguments
            if isinstance(input_args, list):
                args_str = ", ".join(repr(arg) for arg in input_args)
            else:
                args_str = repr(input_args)

            test_func = f'''
def test_{function_name}_case_{i + 1}():
    """{description}"""
    result = {function_name}({args_str})
    assert result == {repr(expected)}, f"Expected {repr(expected)}, got {{result}}"
'''
            test_functions.append(test_func)

        # Add edge case tests if specified
        for i, edge_case in enumerate(edge_cases):
            input_args = edge_case["input"]
            expected = edge_case["expected"]
            description = edge_case.get("description", f"Edge case {i + 1}")

            if isinstance(input_args, list):
                args_str = ", ".join(repr(arg) for arg in input_args)
            else:
                args_str = repr(input_args)

            test_func = f'''
def test_{function_name}_edge_case_{i + 1}():
    """{description}"""
    result = {function_name}({args_str})
    assert result == {repr(expected)}, f"Expected {repr(expected)}, got {{result}}"
'''
            test_functions.append(test_func)

        return f'''"""
Test suite for {task["title"]}

Run with: pytest tests/test_task.py -v
"""

import sys
from pathlib import Path

# Add parent directory to path to import starter module
sys.path.insert(0, str(Path(__file__).parent.parent))

from starter import {function_name}

{"".join(test_functions)}

if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
'''

    def _generate_class_tests(self, task: dict[str, Any], class_name: str) -> str:
        """Generate tests for class-based tasks (like LRU Cache)."""
        return f'''"""
Test suite for {task["title"]}

Run with: pytest tests/test_task.py -v
"""

import sys
from pathlib import Path

# Add parent directory to path to import starter module
sys.path.insert(0, str(Path(__file__).parent.parent))

from starter import {class_name}


def test_{class_name.lower()}_basic_operations():
    """Test basic put and get operations."""
    cache = {class_name}(2)
    cache.put(1, 1)
    cache.put(2, 2)
    assert cache.get(1) == 1, "Expected 1 for key 1"
    assert cache.get(2) == 2, "Expected 2 for key 2"


def test_{class_name.lower()}_missing_key():
    """Test get on missing key returns -1."""
    cache = {class_name}(2)
    assert cache.get(1) == -1, "Expected -1 for missing key"


def test_{class_name.lower()}_eviction():
    """Test LRU eviction when capacity exceeded."""
    cache = {class_name}(2)
    cache.put(1, 1)
    cache.put(2, 2)
    cache.put(3, 3)  # This should evict key 1
    assert cache.get(1) == -1, "Key 1 should be evicted"
    assert cache.get(2) == 2, "Key 2 should still exist"
    assert cache.get(3) == 3, "Key 3 should exist"


def test_{class_name.lower()}_update_existing():
    """Test updating existing key."""
    cache = {class_name}(2)
    cache.put(1, 1)
    cache.put(1, 10)  # Update value
    assert cache.get(1) == 10, "Expected updated value 10"


def test_{class_name.lower()}_access_updates_recency():
    """Test that get operation updates recency."""
    cache = {class_name}(2)
    cache.put(1, 1)
    cache.put(2, 2)
    cache.get(1)  # Access key 1, making key 2 the LRU
    cache.put(3, 3)  # This should evict key 2
    assert cache.get(2) == -1, "Key 2 should be evicted"
    assert cache.get(1) == 1, "Key 1 should still exist"


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
'''

    def _generate_meta(self, task: dict[str, Any], output_dir: Path) -> None:
        """Generate the meta.json file."""
        meta = {
            "task_id": task["task_id"],
            "title": task["title"],
            "difficulty": task["difficulty"],
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "version": "1.0.0",
            "files": [
                "instructions.md",
                "starter.py",
                "tests/test_task.py",
                "tests/__init__.py",
                "meta.json",
            ],
            "test_count": len(task.get("test_cases", [])) + len(task.get("edge_cases", [])),
        }

        meta_path = output_dir / "meta.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    def _format_requirements(self, requirements: list[str]) -> str:
        """Format requirements as a markdown list."""
        if not requirements:
            return "- Implement the function according to the signature above."
        return "\n".join(f"- {req}" for req in requirements)

    def _format_examples(self, examples: list[dict[str, Any]]) -> str:
        """Format examples as markdown code blocks."""
        if not examples:
            return "See test cases for examples."

        formatted = []
        for i, example in enumerate(examples, 1):
            formatted.append(f"### Example {i}")
            formatted.append(f"```python")
            formatted.append(f"Input: {example.get('input', 'N/A')}")
            formatted.append(f"Output: {example.get('output', 'N/A')}")
            if "explanation" in example:
                formatted.append(f"Explanation: {example['explanation']}")
            formatted.append("```")

        return "\n".join(formatted)

    def _format_constraints(self, constraints: list[str]) -> str:
        """Format constraints as a markdown list."""
        if not constraints:
            return "- No specific constraints."
        return "\n".join(f"- {constraint}" for constraint in constraints)

    def _format_hints(self, hints: list[str]) -> str:
        """Format hints as a markdown list."""
        if not hints:
            return "- Think about the problem step by step."
        return "\n".join(f"- {hint}" for hint in hints)
