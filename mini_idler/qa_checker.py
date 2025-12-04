"""
QA Checker for Mini-Idler.

This module handles quality assurance checks on generated coding environments.
It performs both static analysis and dynamic testing to compute a quality score.
"""

import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class QAIssue:
    """Represents a single QA issue found during checking."""

    category: str
    severity: str  # "error", "warning", "info"
    message: str
    file: str | None = None
    line: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "category": self.category,
            "severity": self.severity,
            "message": self.message,
            "file": self.file,
            "line": self.line,
        }


@dataclass
class QAResult:
    """Represents the complete QA check result."""

    env_path: str
    score: float
    issues: list[QAIssue] = field(default_factory=list)
    checks_passed: dict[str, bool] = field(default_factory=dict)
    pytest_output: str = ""
    checked_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "env_path": self.env_path,
            "score": self.score,
            "issues": [issue.to_dict() for issue in self.issues],
            "checks_passed": self.checks_passed,
            "pytest_output": self.pytest_output,
            "checked_at": self.checked_at,
        }


class QAChecker:
    """Performs quality assurance checks on generated environments."""

    # Required files in a valid environment
    REQUIRED_FILES = [
        "instructions.md",
        "starter.py",
        "tests/test_task.py",
        "meta.json",
    ]

    # Vague phrases that indicate poor instruction quality
    VAGUE_PHRASES = [
        r"\betc\.?\b",
        r"\band so on\b",
        r"\bsomething like\b",
        r"\bmaybe\b",
        r"\bprobably\b",
        r"\bsomehow\b",
        r"\bwhatever\b",
        r"\bstuff\b",
        r"\bthings?\b(?!\s+like)",
        r"\bbasically\b",
        r"\bkind of\b",
        r"\bsort of\b",
    ]

    # Minimum content thresholds
    MIN_INSTRUCTION_LENGTH = 100
    MIN_STARTER_LENGTH = 50
    MIN_TEST_COUNT = 1

    def __init__(self, env_path: str | Path):
        """
        Initialize the QA checker with an environment path.

        Args:
            env_path: Path to the generated environment directory.
        """
        self.env_path = Path(env_path).resolve()  # Use absolute path
        self.issues: list[QAIssue] = []
        self.checks_passed: dict[str, bool] = {}

    def run_all_checks(self) -> QAResult:
        """
        Run all QA checks and compute the final score.

        Returns:
            QAResult containing score, issues, and detailed results.
        """
        self.issues = []
        self.checks_passed = {}

        # Run individual checks
        file_score = self._check_files()
        instruction_score = self._check_instructions()
        test_score = self._check_tests()
        pytest_output, execution_score = self._run_pytest()

        # Compute weighted average score
        weights = {
            "files": 0.25,
            "instructions": 0.25,
            "tests": 0.25,
            "execution": 0.25,
        }

        final_score = (
            file_score * weights["files"]
            + instruction_score * weights["instructions"]
            + test_score * weights["tests"]
            + execution_score * weights["execution"]
        )

        return QAResult(
            env_path=str(self.env_path),
            score=round(final_score, 3),
            issues=self.issues,
            checks_passed=self.checks_passed,
            pytest_output=pytest_output,
        )

    def _check_files(self) -> float:
        """
        Check for presence of required files.

        Returns:
            Score between 0 and 1 based on file completeness.
        """
        found_files = 0
        total_files = len(self.REQUIRED_FILES)

        for file_path in self.REQUIRED_FILES:
            full_path = self.env_path / file_path
            if full_path.exists():
                found_files += 1
                self.checks_passed[f"file:{file_path}"] = True
            else:
                self.checks_passed[f"file:{file_path}"] = False
                self.issues.append(
                    QAIssue(
                        category="missing_file",
                        severity="error",
                        message=f"Required file missing: {file_path}",
                        file=file_path,
                    )
                )

        score = found_files / total_files if total_files > 0 else 0
        return score

    def _check_instructions(self) -> float:
        """
        Check instruction quality using heuristics.

        Returns:
            Score between 0 and 1 based on instruction quality.
        """
        instructions_path = self.env_path / "instructions.md"

        if not instructions_path.exists():
            self.checks_passed["instructions:exists"] = False
            return 0.0

        self.checks_passed["instructions:exists"] = True

        with open(instructions_path, "r", encoding="utf-8") as f:
            content = f.read()

        score = 1.0
        deductions = []

        # Check minimum length
        if len(content) < self.MIN_INSTRUCTION_LENGTH:
            deduction = 0.3
            score -= deduction
            deductions.append(("length", deduction))
            self.issues.append(
                QAIssue(
                    category="instruction_quality",
                    severity="warning",
                    message=f"Instructions too short ({len(content)} chars, minimum {self.MIN_INSTRUCTION_LENGTH})",
                    file="instructions.md",
                )
            )

        # Check for vague phrases
        vague_count = 0
        for pattern in self.VAGUE_PHRASES:
            matches = re.findall(pattern, content, re.IGNORECASE)
            vague_count += len(matches)
            for match in matches:
                self.issues.append(
                    QAIssue(
                        category="instruction_quality",
                        severity="info",
                        message=f"Vague phrase detected: '{match}'",
                        file="instructions.md",
                    )
                )

        if vague_count > 0:
            deduction = min(0.1 * vague_count, 0.3)
            score -= deduction
            deductions.append(("vague_phrases", deduction))

        # Check for required sections
        required_sections = ["Description", "Function Signature", "Examples"]
        for section in required_sections:
            if section.lower() not in content.lower():
                deduction = 0.1
                score -= deduction
                deductions.append((f"missing_{section}", deduction))
                self.issues.append(
                    QAIssue(
                        category="instruction_quality",
                        severity="warning",
                        message=f"Missing section: {section}",
                        file="instructions.md",
                    )
                )

        self.checks_passed["instructions:quality"] = score >= 0.7
        return max(0.0, score)

    def _check_tests(self) -> float:
        """
        Check test file quality.

        Returns:
            Score between 0 and 1 based on test quality.
        """
        test_path = self.env_path / "tests" / "test_task.py"

        if not test_path.exists():
            self.checks_passed["tests:exists"] = False
            return 0.0

        self.checks_passed["tests:exists"] = True

        with open(test_path, "r", encoding="utf-8") as f:
            content = f.read()

        score = 1.0

        # Count test functions
        test_functions = re.findall(r"def (test_\w+)\(", content)
        test_count = len(test_functions)

        if test_count < self.MIN_TEST_COUNT:
            score -= 0.4
            self.issues.append(
                QAIssue(
                    category="test_quality",
                    severity="error",
                    message=f"Insufficient test coverage ({test_count} tests, minimum {self.MIN_TEST_COUNT})",
                    file="tests/test_task.py",
                )
            )

        # Check for assertions
        assertion_count = len(re.findall(r"\bassert\b", content))
        if assertion_count < test_count:
            score -= 0.2
            self.issues.append(
                QAIssue(
                    category="test_quality",
                    severity="warning",
                    message="Some test functions may be missing assertions",
                    file="tests/test_task.py",
                )
            )

        # Check for meaningful test names
        generic_names = [name for name in test_functions if name in ["test_1", "test_2", "test_a", "test_b"]]
        if generic_names:
            score -= 0.1
            self.issues.append(
                QAIssue(
                    category="test_quality",
                    severity="info",
                    message=f"Generic test names detected: {', '.join(generic_names)}",
                    file="tests/test_task.py",
                )
            )

        self.checks_passed["tests:quality"] = score >= 0.7
        self.checks_passed["tests:count"] = test_count >= self.MIN_TEST_COUNT
        return max(0.0, score)

    def _run_pytest(self) -> tuple[str, float]:
        """
        Run pytest on the test files and capture results.

        Returns:
            Tuple of (pytest output string, score between 0 and 1).
        """
        test_path = self.env_path / "tests" / "test_task.py"

        if not test_path.exists():
            self.checks_passed["pytest:run"] = False
            return "No test file found", 0.0

        try:
            # Run pytest with verbose output
            result = subprocess.run(
                [sys.executable, "-m", "pytest", str(test_path), "-v", "--tb=short"],
                capture_output=True,
                text=True,
                timeout=30,
                cwd=str(self.env_path),
            )

            output = result.stdout + result.stderr
            self.checks_passed["pytest:run"] = True

            # Parse test results
            # Look for the summary line like "1 passed" or "2 failed, 1 passed"
            passed_match = re.search(r"(\d+) passed", output)
            failed_match = re.search(r"(\d+) failed", output)
            error_match = re.search(r"(\d+) error", output)

            passed = int(passed_match.group(1)) if passed_match else 0
            failed = int(failed_match.group(1)) if failed_match else 0
            errors = int(error_match.group(1)) if error_match else 0

            total = passed + failed + errors

            if total == 0:
                # No tests collected or run
                self.issues.append(
                    QAIssue(
                        category="test_execution",
                        severity="error",
                        message="No tests were collected or executed",
                        file="tests/test_task.py",
                    )
                )
                score = 0.0
            else:
                score = passed / total

                if failed > 0:
                    self.issues.append(
                        QAIssue(
                            category="test_execution",
                            severity="warning",
                            message=f"{failed} test(s) failed",
                            file="tests/test_task.py",
                        )
                    )

                if errors > 0:
                    self.issues.append(
                        QAIssue(
                            category="test_execution",
                            severity="error",
                            message=f"{errors} test(s) had errors",
                            file="tests/test_task.py",
                        )
                    )

            self.checks_passed["pytest:passed"] = failed == 0 and errors == 0
            return output, score

        except subprocess.TimeoutExpired:
            self.checks_passed["pytest:run"] = False
            self.issues.append(
                QAIssue(
                    category="test_execution",
                    severity="error",
                    message="Pytest execution timed out (30s limit)",
                )
            )
            return "Timeout: Tests took too long to execute", 0.0

        except Exception as e:
            self.checks_passed["pytest:run"] = False
            self.issues.append(
                QAIssue(
                    category="test_execution",
                    severity="error",
                    message=f"Failed to run pytest: {str(e)}",
                )
            )
            return f"Error: {str(e)}", 0.0

    def save_report(self, result: QAResult, output_path: str | Path | None = None) -> Path:
        """
        Save the QA report to a JSON file.

        Args:
            result: The QAResult to save.
            output_path: Path for the report file. Defaults to qa_report.json in env_path.

        Returns:
            Path to the saved report file.
        """
        if output_path is None:
            output_path = self.env_path / "qa_report.json"
        else:
            output_path = Path(output_path)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result.to_dict(), f, indent=2)

        return output_path
