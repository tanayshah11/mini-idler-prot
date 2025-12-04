"""
Mini-Idler: A prototype for generating coding environments and running QA checks.

This package provides tools to:
- Generate coding environments from task specifications
- Run quality assurance checks on generated environments
- RL-style multi-step environment for iterative solving
- Provide a CLI interface for all operations
"""

__version__ = "0.1.0"
__author__ = "Mini-Idler Team"

from .env_generator import EnvironmentGenerator
from .qa_checker import QAChecker
from .env_runtime import CodingEnv, TrajectoryLogger

__all__ = ["EnvironmentGenerator", "QAChecker", "CodingEnv", "TrajectoryLogger"]
