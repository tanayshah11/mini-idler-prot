"""
Environment Runtime for Mini-Idler.

This module provides an RL-style CodingEnv that supports step-based
interaction with coding environments. It enables multi-step solving
where an agent can run tests, observe failures, edit code, and repeat.
"""

import json
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class PytestResult:
    """Result from running pytest."""

    passed: int = 0
    failed: int = 0
    errors: int = 0
    output: str = ""

    @property
    def total(self) -> int:
        return self.passed + self.failed + self.errors

    @property
    def num_failing(self) -> int:
        return self.failed + self.errors


class TrajectoryLogger:
    """Simple JSONL logger for episode trajectories."""

    def __init__(self, env_path: Path):
        """
        Initialize the trajectory logger.

        Args:
            env_path: Path to the generated environment directory.
                      Trajectories will be saved inside env_path/trajectories/
        """
        self.trajectories_dir = Path(env_path).resolve() / "trajectories"
        self.trajectories_dir.mkdir(parents=True, exist_ok=True)

        # Create a unique filename using timestamp
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.filepath = self.trajectories_dir / f"episode_{timestamp}.jsonl"
        self._file = None

    def __enter__(self):
        self._file = open(self.filepath, "w", encoding="utf-8")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._file:
            self._file.close()
        return False

    def log(self, event: dict[str, Any]) -> None:
        """Log a single event to the trajectory file."""
        if self._file:
            self._file.write(json.dumps(event) + "\n")
            self._file.flush()


class CodingEnv:
    """
    RL-style environment for coding tasks.

    Supports reset/step interface with observations, rewards, and done flags.
    """

    def __init__(self, env_path: Path, max_steps: int = 10):
        """
        Initialize the coding environment.

        Args:
            env_path: Path to the generated environment directory.
            max_steps: Maximum number of steps before episode terminates.
        """
        self.env_path = Path(env_path).resolve()
        self.max_steps = max_steps

        # Bookkeeping
        self.step_count = 0
        self.last_fail_count: int | None = None
        self.last_test_output = ""
        self.done = False

        # Store initial starter.py content for potential resets
        self._initial_starter: str | None = None

    def reset(self) -> dict[str, Any]:
        """
        Reset the environment to a clean initial state.

        Returns:
            Initial observation dictionary.
        """
        self.step_count = 0
        self.last_fail_count = None
        self.last_test_output = ""
        self.done = False

        # Read and store initial starter.py
        starter_code = self._read_starter()
        if self._initial_starter is None:
            self._initial_starter = starter_code

        return {
            "step": 0,
            "num_failing_tests": None,
            "last_test_output": "",
            "starter_code": starter_code,
        }

    def step(
        self, action: dict[str, Any]
    ) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        """
        Apply an action and return (observation, reward, done, info).

        Supported actions:
            - {"type": "run_tests"}: Run pytest and observe results
            - {"type": "edit_file", "new_code": "..."}: Overwrite starter.py

        Returns:
            Tuple of (observation, reward, done, info).
        """
        self.step_count += 1
        reward = 0.0
        info: dict[str, Any] = {}

        action_type = action.get("type", "")

        if action_type == "run_tests":
            reward, info = self._handle_run_tests()
        elif action_type == "edit_file":
            new_code = action.get("new_code", "")
            reward, info = self._handle_edit_file(new_code)
        else:
            # Unknown action - small penalty
            reward = -0.01
            info = {"error": f"Unknown action type: {action_type}"}

        # Check if we've exceeded max steps
        if self.step_count >= self.max_steps and not self.done:
            self.done = True
            info["termination_reason"] = "max_steps_reached"

        observation = {
            "step": self.step_count,
            "num_failing_tests": self.last_fail_count,
            "last_test_output": self._truncate_output(self.last_test_output),
            "starter_code": self._read_starter(),
        }

        return observation, reward, self.done, info

    def _handle_run_tests(self) -> tuple[float, dict[str, Any]]:
        """Handle the run_tests action."""
        result = self._run_pytest()
        current_fail_count = result.num_failing
        self.last_test_output = result.output

        reward = 0.0
        info: dict[str, Any] = {
            "action": "run_tests",
            "passed": result.passed,
            "failed": result.failed,
            "errors": result.errors,
        }

        if self.last_fail_count is None:
            # First test run - small step penalty
            reward = -0.01
        else:
            # Compute delta-based reward
            delta = self.last_fail_count - current_fail_count
            reward = 0.1 * delta  # Positive if failing tests reduced

        # Bonus for all tests passing
        if current_fail_count == 0 and result.total > 0:
            reward += 1.0
            self.done = True
            info["termination_reason"] = "all_tests_passed"

        self.last_fail_count = current_fail_count
        return reward, info

    def _handle_edit_file(self, new_code: str) -> tuple[float, dict[str, Any]]:
        """Handle the edit_file action."""
        info: dict[str, Any] = {"action": "edit_file"}

        if not new_code.strip():
            # Empty code - penalty
            return -0.05, {**info, "error": "Empty code provided"}

        # Write new code to starter.py
        starter_path = self.env_path / "starter.py"
        starter_path.write_text(new_code, encoding="utf-8")

        # Small step penalty for editing
        return -0.005, info

    def _run_pytest(self) -> PytestResult:
        """Run pytest on the test files and capture results."""
        test_path = self.env_path / "tests" / "test_task.py"

        if not test_path.exists():
            return PytestResult(output="No test file found")

        try:
            result = subprocess.run(
                [sys.executable, "-m", "pytest", str(test_path), "-v", "--tb=short"],
                capture_output=True,
                text=True,
                timeout=30,
                cwd=str(self.env_path),
            )

            output = result.stdout + result.stderr

            # Parse test results
            passed_match = re.search(r"(\d+) passed", output)
            failed_match = re.search(r"(\d+) failed", output)
            error_match = re.search(r"(\d+) error", output)

            return PytestResult(
                passed=int(passed_match.group(1)) if passed_match else 0,
                failed=int(failed_match.group(1)) if failed_match else 0,
                errors=int(error_match.group(1)) if error_match else 0,
                output=output,
            )

        except subprocess.TimeoutExpired:
            return PytestResult(output="Timeout: Tests took too long to execute")
        except Exception as e:
            return PytestResult(output=f"Error: {str(e)}")

    def _read_starter(self) -> str:
        """Read the current contents of starter.py."""
        starter_path = self.env_path / "starter.py"
        if starter_path.exists():
            return starter_path.read_text(encoding="utf-8")
        return ""

    def _truncate_output(self, output: str, max_chars: int = 800) -> str:
        """Truncate output to a reasonable length."""
        if len(output) <= max_chars:
            return output
        return output[:max_chars] + "\n... (truncated)"
