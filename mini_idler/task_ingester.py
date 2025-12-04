"""
Task Ingester for Mini-Idler.

This module provides functionality to ingest problem descriptions (text + images)
and convert them into structured task metadata using an LLM with vision capabilities.
"""

import base64
import json
import os
import urllib.request
from pathlib import Path
from collections.abc import Sequence
from typing import Any
from urllib.parse import urlparse

from google.genai import Client
from google.genai.types import GenerateContentConfig, Part
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()


# Schema for task metadata
class TaskExample(BaseModel):
    input: str
    output: str
    explanation: str


class TaskTestCase(BaseModel):
    input: list[Any]
    expected: Any
    description: str


class TaskMetadata(BaseModel):
    task_id: str
    title: str
    description: str
    difficulty: str  # easy, medium, hard
    function_name: str
    function_signature: str
    starter_code: str  # Full starter code template (class or function with pass/NotImplementedError)
    params_hint: str
    return_hint: str
    requirements: list[str]
    examples: list[TaskExample]
    constraints: list[str]
    hints: list[str]
    test_cases: list[TaskTestCase]
    edge_cases: list[TaskTestCase]


INGESTION_SYSTEM_PROMPT = """You are an expert at analyzing coding problem descriptions and converting them into structured task metadata.

Given a problem description (which may include text, images, and/or starter code), extract and generate:

1. task_id: A snake_case identifier (e.g., "two_sum", "lru_cache", "max_substrings_distinct_start")
2. title: The problem title
3. description: A clear description of the problem
4. difficulty: "easy", "medium", or "hard"
5. function_name: The main function/class name to implement
6. function_signature: Just the function/method signature line with type hints
7. starter_code: Complete Python starter code template that users will fill in. This should be:
   - For LeetCode-style class problems: Convert to a standalone function (not a class method)
   - Include proper type hints
   - Include `pass` or `raise NotImplementedError()` as placeholder
   - Example: `def max_distinct(s: str) -> int:\\n    pass`
8. params_hint: Description of input parameters
9. return_hint: Description of what to return
10. requirements: List of specific requirements
11. examples: At least 2-3 examples with input, output, explanation
12. constraints: Input constraints (size limits, value ranges)
13. hints: 2-4 hints for solving the problem
14. test_cases: At least 3 test cases with input arrays and expected outputs
15. edge_cases: At least 2 edge cases

IMPORTANT for starter_code:
- Convert LeetCode class-based solutions to standalone functions
- For `class Solution: def maxDistinct(self, s: str) -> int:` create `def max_distinct(s: str) -> int:`
- Use snake_case for function names (maxDistinct -> max_distinct)
- Include full function body with pass placeholder
- For multi-method problems (like LRUCache), keep as a class

For test_cases and edge_cases:
- The "input" field should be a list of arguments that can be passed to the function
- For functions like `def two_sum(nums, target)`, use [[2,7,11,15], 9]
- For single-argument functions, use [["abab"]] (still a list)
- The expected field should be the exact return value

Be thorough and accurate. If images contain examples or constraints, extract them carefully."""


def is_url(path: str) -> bool:
    """Check if a path is a URL."""
    try:
        result = urlparse(path)
        return result.scheme in ('http', 'https')
    except Exception:
        return False


def fetch_image_from_url(url: str) -> tuple[bytes, str]:
    """Fetch an image from a URL and return raw bytes with mime type."""
    # Set up request with headers to avoid being blocked
    headers = {
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'
    }
    request = urllib.request.Request(url, headers=headers)

    with urllib.request.urlopen(request, timeout=30) as response:
        data = response.read()
        content_type = response.headers.get('Content-Type', 'image/png')
        # Extract just the mime type (remove charset etc.)
        mime_type = content_type.split(';')[0].strip()

    return data, mime_type


def load_image_as_base64(image_path: str | Path) -> tuple[str, str]:
    """
    Load an image from file path or URL and return base64 encoded data with mime type.

    Args:
        image_path: Local file path or URL to the image

    Returns:
        Tuple of (base64_data, mime_type)
    """
    image_path_str = str(image_path)

    if is_url(image_path_str):
        # Fetch from URL
        raw_data, mime_type = fetch_image_from_url(image_path_str)
        data = base64.standard_b64encode(raw_data).decode("utf-8")
        return data, mime_type
    else:
        # Load from local file
        path = Path(image_path)
        suffix = path.suffix.lower()
        mime_types = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".gif": "image/gif",
            ".webp": "image/webp",
        }
        mime_type = mime_types.get(suffix, "image/png")

        with open(path, "rb") as f:
            data = base64.standard_b64encode(f.read()).decode("utf-8")

        return data, mime_type


def ingest_task(
    description: str | None = None,
    image_paths: Sequence[str | Path] | None = None,
    starter_code: str | None = None,
) -> TaskMetadata:
    """
    Ingest a problem description and/or images and return structured task metadata.

    Args:
        description: Text description of the problem (optional if images provided)
        image_paths: List of paths or URLs to images containing problem description
        starter_code: Starter code from LeetCode or similar (optional)

    Returns:
        TaskMetadata object with all required fields populated
    """
    if not description and not image_paths:
        raise ValueError("Must provide either description or image_paths")

    client = Client(api_key=os.getenv("GEMINI_API_KEY"))

    # Build the content parts
    contents = []

    # Add text description if provided
    if description:
        contents.append(Part.from_text(text=f"Problem Description:\n\n{description}"))

    # Add starter code if provided
    if starter_code:
        contents.append(Part.from_text(
            text=f"\n\nStarter Code (from LeetCode):\n```python\n{starter_code}\n```\n\n"
            "Use this starter code to determine the exact function/class signature."
        ))

    # Add images if provided
    if image_paths:
        for img_path in image_paths:
            img_path_str = str(img_path)

            # Check if it's a URL or local file
            if is_url(img_path_str):
                # Fetch from URL
                data, mime_type = load_image_as_base64(img_path_str)
                contents.append(
                    Part.from_bytes(data=base64.standard_b64decode(data), mime_type=mime_type)
                )
                contents.append(Part.from_text(text=f"[Image from URL: {img_path_str[:50]}...]"))
            else:
                # Local file
                path = Path(img_path)
                if not path.exists():
                    raise FileNotFoundError(f"Image not found: {path}")

                data, mime_type = load_image_as_base64(path)
                contents.append(
                    Part.from_bytes(data=base64.standard_b64decode(data), mime_type=mime_type)
                )
                contents.append(Part.from_text(text=f"[Image: {path.name}]"))

    # Add instruction
    contents.append(Part.from_text(
        text="\n\nBased on the above problem description, starter code, and any images, "
        "generate complete task metadata in the specified JSON format."
    ))

    # Configure for structured output
    config = GenerateContentConfig(
        response_mime_type="application/json",
        system_instruction=INGESTION_SYSTEM_PROMPT,
        response_schema=TaskMetadata.model_json_schema(),
    )

    response = client.models.generate_content(
        model="gemini-2.5-flash",  # Use full flash for vision
        contents=contents,
        config=config,
    )

    # Parse response
    result_text = response.text
    if not result_text:
        raise ValueError("LLM returned empty response")
    result_dict = json.loads(result_text)

    return TaskMetadata(**result_dict)


def add_task_to_builtin(task: TaskMetadata, tasks_file: Path | None = None) -> Path:
    """
    Add a task to the builtin_tasks.json file.

    Args:
        task: TaskMetadata to add
        tasks_file: Path to tasks file (defaults to example_tasks/builtin_tasks.json)

    Returns:
        Path to the updated tasks file
    """
    if tasks_file is None:
        # Find the builtin_tasks.json relative to this module
        module_dir = Path(__file__).parent.parent
        tasks_file = module_dir / "example_tasks" / "builtin_tasks.json"

    tasks_file = Path(tasks_file)

    # Load existing tasks
    if tasks_file.exists():
        with open(tasks_file, "r", encoding="utf-8") as f:
            tasks = json.load(f)
    else:
        tasks = []

    # Check for duplicate task_id
    existing_ids = {t["task_id"] for t in tasks}
    if task.task_id in existing_ids:
        raise ValueError(f"Task with id '{task.task_id}' already exists")

    # Convert task to dict and add
    task_dict = task.model_dump()

    # Convert Pydantic models to dicts for examples, test_cases, edge_cases
    task_dict["examples"] = [
        {"input": e["input"], "output": e["output"], "explanation": e["explanation"]}
        for e in task_dict["examples"]
    ]
    task_dict["test_cases"] = [
        {"input": tc["input"], "expected": tc["expected"], "description": tc["description"]}
        for tc in task_dict["test_cases"]
    ]
    task_dict["edge_cases"] = [
        {"input": ec["input"], "expected": ec["expected"], "description": ec["description"]}
        for ec in task_dict["edge_cases"]
    ]

    tasks.append(task_dict)

    # Write back
    with open(tasks_file, "w", encoding="utf-8") as f:
        json.dump(tasks, f, indent=2)
        f.write("\n")  # Trailing newline

    return tasks_file
