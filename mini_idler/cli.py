"""
CLI for Mini-Idler.

This module provides the command-line interface for the mini-idler tool.
It supports the following commands:
- list-tasks: List all available tasks
- generate: Generate an environment for a specific task
- multi-step-solve: Generate and iteratively solve using RL-style environment (includes QA)
- add-task: Add a new task from description/images
- help: Show detailed help for commands
"""

import argparse
import os
import sys
from pathlib import Path

from google.genai.types import GenerateContentConfig
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn

from .env_generator import EnvironmentGenerator
from .qa_checker import QAChecker, QAResult
from .task_ingester import ingest_task, add_task_to_builtin

from .agent_solver import MULTI_STEP_SYSTEM_PROMPT

from google.genai import Client
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()


# Schema for multi-step actions
class ActionResponse(BaseModel):
    type: str  # "run_tests" or "edit_file"
    new_code: str | None = None
    reasoning: str | None = None


client = Client(api_key=os.getenv("GEMINI_API_KEY"))

# Config for multi-step actions (structured JSON output)
MULTI_STEP_CONFIG = GenerateContentConfig(
    response_mime_type="application/json",
    system_instruction=MULTI_STEP_SYSTEM_PROMPT,
    response_schema=ActionResponse.model_json_schema(),
)

console = Console()


def create_parser() -> argparse.ArgumentParser:
    """Create and configure the argument parser."""
    parser = argparse.ArgumentParser(
        prog="mini-idler",
        description="Generate coding environments and run QA checks",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # list-tasks command
    subparsers.add_parser(
        "list-tasks",
        help="List all available tasks",
    )

    # generate command
    generate_parser = subparsers.add_parser(
        "generate",
        help="Generate an environment for a specific task",
    )
    generate_parser.add_argument(
        "--task-id",
        required=True,
        help="The ID of the task to generate",
    )
    generate_parser.add_argument(
        "--output-dir",
        help="Output directory (defaults to generated/<task-id>)",
    )

    # multi-step-solve command
    multi_parser = subparsers.add_parser(
        "multi-step-solve",
        help="Generate an environment, then use an LLM to iteratively edit and test code over multiple steps",
    )
    multi_parser.add_argument(
        "--task-id",
        required=True,
        help="The ID of the task to solve",
    )
    multi_parser.add_argument(
        "--output-dir",
        help="Output directory (defaults to generated/<task-id>)",
    )
    multi_parser.add_argument(
        "--max-steps",
        type=int,
        default=8,
        help="Maximum number of interaction steps (default: 8)",
    )

    # add-task command
    add_task_parser = subparsers.add_parser(
        "add-task",
        help="Add a new task interactively or from arguments",
    )
    add_task_parser.add_argument(
        "-i",
        "--image",
        type=int,
        choices=[0, 1],
        default=None,
        help="Image mode: 0 for no image (text only), 1 for image input",
    )
    add_task_parser.add_argument(
        "--description",
        "-d",
        help="Text description of the problem (can be a file path or inline text)",
    )
    add_task_parser.add_argument(
        "--images",
        nargs="+",
        help="Path(s) or URL(s) to image file(s) containing problem description",
    )
    add_task_parser.add_argument(
        "--starter-code",
        "-s",
        help="Starter code from LeetCode (can be a file path or inline code)",
    )
    add_task_parser.add_argument(
        "--tasks-file",
        help="Path to tasks JSON file (defaults to example_tasks/builtin_tasks.json)",
    )

    # help command
    help_parser = subparsers.add_parser(
        "help",
        help="Show detailed help and usage examples",
    )
    help_parser.add_argument(
        "topic",
        nargs="?",
        default=None,
        help="Specific command or topic to get help on",
    )

    return parser


def cmd_list_tasks() -> int:
    """Execute the list-tasks command."""
    try:
        generator = EnvironmentGenerator()
        tasks = generator.list_tasks()

        if not tasks:
            console.print("[yellow]No tasks available.[/yellow]")
            return 0

        table = Table(
            title="Available Tasks", show_header=True, header_style="bold magenta"
        )
        table.add_column("Task ID", style="cyan")
        table.add_column("Title", style="green")
        table.add_column("Difficulty", style="yellow")

        for task in tasks:
            difficulty_color = {
                "easy": "green",
                "medium": "yellow",
                "hard": "red",
            }.get(task["difficulty"], "white")

            table.add_row(
                task["task_id"],
                task["title"],
                f"[{difficulty_color}]{task['difficulty']}[/{difficulty_color}]",
            )

        console.print(table)
        return 0

    except FileNotFoundError as e:
        console.print(f"[red]Error: {e}[/red]")
        return 1


def cmd_generate(
    task_id: str, output_dir: str | None = None
) -> tuple[int, Path | None]:
    """
    Execute the generate command.

    Returns:
        Tuple of (exit code, generated path or None on error).
    """
    try:
        generator = EnvironmentGenerator()

        # Check if task exists
        task = generator.get_task(task_id)
        if task is None:
            console.print(f"[red]Error: Task '{task_id}' not found.[/red]")
            console.print("\nAvailable tasks:")
            for t in generator.list_tasks():
                console.print(f"  - {t['task_id']}")
            return 1, None

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            progress.add_task(
                description=f"Generating environment for '{task_id}'...", total=None
            )
            env_path = generator.generate_environment(task_id, output_dir)

        console.print(
            Panel(
                f"[green]Environment generated successfully![/green]\n\n"
                f"[bold]Location:[/bold] {env_path}\n\n"
                f"[bold]Files created:[/bold]\n"
                f"  - instructions.md\n"
                f"  - starter.py\n"
                f"  - tests/test_task.py\n"
                f"  - meta.json",
                title="Generation Complete",
                border_style="green",
            )
        )
        return 0, env_path

    except ValueError as e:
        console.print(f"[red]Error: {e}[/red]")
        return 1, None
    except Exception as e:
        console.print(f"[red]Unexpected error: {e}[/red]")
        return 1, None


def cmd_qa(env_path: str | Path) -> tuple[int, QAResult | None]:
    """
    Execute the qa command.

    Returns:
        Tuple of (exit code, QAResult or None on error).
    """
    env_path_obj = Path(env_path)

    if not env_path_obj.exists():
        console.print(
            f"[red]Error: Environment path does not exist: {env_path_obj}[/red]"
        )
        return 1, None

    if not env_path_obj.is_dir():
        console.print(
            f"[red]Error: Environment path is not a directory: {env_path_obj}[/red]"
        )
        return 1, None

    try:
        checker = QAChecker(env_path_obj)

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            progress.add_task(description="Running QA checks...", total=None)
            result = checker.run_all_checks()

        # Save the report
        report_path = checker.save_report(result)

        # Display results
        display_qa_result(result, report_path)

        return 0, result

    except Exception as e:
        console.print(f"[red]Unexpected error during QA: {e}[/red]")
        return 1, None


def display_qa_result(result: QAResult, report_path: Path) -> None:
    """Display QA results in a formatted way."""
    # Score panel
    score = result.score
    if score >= 0.8:
        score_color = "green"
        score_emoji = "PASS"
    elif score >= 0.5:
        score_color = "yellow"
        score_emoji = "WARN"
    else:
        score_color = "red"
        score_emoji = "FAIL"

    console.print(
        Panel(
            f"[bold {score_color}]{score_emoji}[/bold {score_color}]\n\n"
            f"[bold]Score:[/bold] [{score_color}]{score:.1%}[/{score_color}]",
            title="QA Result",
            border_style=score_color,
        )
    )

    # Checks table
    if result.checks_passed:
        checks_table = Table(
            title="Check Results", show_header=True, header_style="bold"
        )
        checks_table.add_column("Check", style="cyan")
        checks_table.add_column("Status")

        for check, passed in result.checks_passed.items():
            status = "[green]PASS[/green]" if passed else "[red]FAIL[/red]"
            checks_table.add_row(check, status)

        console.print(checks_table)

    # Issues table
    if result.issues:
        issues_table = Table(
            title="Issues Found", show_header=True, header_style="bold"
        )
        issues_table.add_column("Severity")
        issues_table.add_column("Category", style="cyan")
        issues_table.add_column("Message")
        issues_table.add_column("File")

        for issue in result.issues:
            severity_color = {
                "error": "red",
                "warning": "yellow",
                "info": "blue",
            }.get(issue.severity, "white")

            issues_table.add_row(
                f"[{severity_color}]{issue.severity.upper()}[/{severity_color}]",
                issue.category,
                issue.message,
                issue.file or "-",
            )

        console.print(issues_table)
    else:
        console.print("[green]No issues found![/green]")

    # Pytest output (truncated)
    if result.pytest_output:
        console.print("\n[bold]Pytest Output:[/bold]")
        # Truncate if too long
        output = result.pytest_output
        if len(output) > 1000:
            output = output[:1000] + "\n... (truncated)"
        console.print(Panel(output, border_style="dim"))

    console.print(f"\n[dim]Full report saved to: {report_path}[/dim]")


def call_llm(prompt: str) -> str:
    """
    LLM call for multi-step solving with structured JSON output.
    Uses MULTI_STEP_CONFIG to enforce ActionResponse schema.
    """
    response = client.models.generate_content(
        model="gemini-2.5-flash-lite",
        contents=prompt,
        config=MULTI_STEP_CONFIG,
    )
    return response.text or ""


def cmd_multi_step_solve(
    task_id: str, output_dir: str | None = None, max_steps: int = 8
) -> int:
    """
    Generate an environment and iteratively solve it using RL-style stepping.

    1) Generate environment
    2) Wrap it in CodingEnv
    3) Run a multi-step loop where LLM chooses actions
    4) Log trajectory and display final QA results
    """
    from .env_runtime import CodingEnv, TrajectoryLogger
    from .agent_solver import choose_action_with_llm

    console.print(f"[bold]Step 1: Generating environment for '{task_id}'[/bold]\n")

    exit_code, env_path = cmd_generate(task_id, output_dir)
    if exit_code != 0 or env_path is None:
        return exit_code

    console.print("\n" + "=" * 50 + "\n")
    console.print(
        f"[bold]Step 2: Running multi-step agent loop (max {max_steps} steps)[/bold]\n"
    )

    env = CodingEnv(Path(env_path), max_steps=max_steps)
    obs = env.reset()
    history: list[dict] = []
    done = False
    total_reward = 0.0

    # Set up trajectory logging (inside the generated env folder)
    with TrajectoryLogger(env_path) as trajectory:
        # Log initial state
        trajectory.log(
            {
                "step": 0,
                "observation": _sanitize_observation(obs),
                "action": None,
                "reward": 0.0,
                "done": False,
                "type": "reset",
            }
        )

        step_idx = 0
        while not done and step_idx < max_steps:
            # Get action from LLM
            console.print(f"[cyan]Step {step_idx + 1}:[/cyan] ", end="")

            try:
                action = choose_action_with_llm(Path(env_path), obs, history, call_llm)
            except Exception as e:
                console.print(f"[red]LLM error: {e}[/red]")
                action = {"type": "run_tests"}

            action_type = action.get("type", "unknown")
            reasoning = action.get("reasoning", "")

            # Execute action
            obs, reward, done, info = env.step(action)
            total_reward += reward

            # Display step info
            fail_count = obs.get("num_failing_tests", "N/A")
            reward_color = "green" if reward > 0 else "red" if reward < 0 else "white"

            if action_type == "run_tests":
                console.print(
                    f"[yellow]run_tests[/yellow] -> "
                    f"failing: {fail_count}, "
                    f"reward: [{reward_color}]{reward:+.3f}[/{reward_color}]"
                )
            else:
                code_len = len(action.get("new_code", ""))
                console.print(
                    f"[yellow]edit_file[/yellow] ({code_len} chars) -> "
                    f"reward: [{reward_color}]{reward:+.3f}[/{reward_color}]"
                )

            if reasoning:
                console.print(
                    f"  [dim]Reasoning: {reasoning[:80]}{'...' if len(reasoning) > 80 else ''}[/dim]"
                )

            # Record in history
            event = {
                "step": step_idx + 1,
                "observation": _sanitize_observation(obs),
                "action": _sanitize_action(action),
                "reward": reward,
                "done": done,
                "info": info,
            }
            history.append(event)
            trajectory.log(event)

            step_idx += 1

            # Check termination
            if done:
                term_reason = info.get("termination_reason", "unknown")
                if term_reason == "all_tests_passed":
                    console.print(f"\n[green bold]All tests passed![/green bold]")
                elif term_reason == "max_steps_reached":
                    console.print(f"\n[yellow]Max steps reached.[/yellow]")

        trajectory_path = trajectory.filepath

    # Display summary
    console.print("\n" + "=" * 50 + "\n")
    console.print(
        Panel(
            f"[bold]Total Steps:[/bold] {step_idx}\n"
            f"[bold]Total Reward:[/bold] {total_reward:+.3f}\n"
            f"[bold]Final Failing Tests:[/bold] {obs.get('num_failing_tests', 'N/A')}",
            title="Multi-Step Solve Summary",
            border_style="cyan",
        )
    )

    console.print("\n" + "=" * 50 + "\n")
    console.print(f"[bold]Step 3: Final QA after multi-step solve[/bold]\n")

    exit_code, _ = cmd_qa(str(env_path))

    console.print(f"\n[dim]Trajectory saved to: {trajectory_path}[/dim]")
    return exit_code


def _read_multiline_input(prompt: str, end_marker: str = "END") -> str:
    """
    Read multiline input from stdin until end marker or EOF.

    Args:
        prompt: The prompt to display
        end_marker: Text to type on its own line to finish (default: END)

    Returns:
        The collected multiline input
    """
    console.print(f"[bold cyan]{prompt}[/bold cyan]")
    console.print(
        f"[dim](Paste your text. Type '{end_marker}' on a new line or press Ctrl+D when done)[/dim]"
    )

    lines = []

    while True:
        try:
            line = input()
            if line.strip().upper() == end_marker:
                break
            lines.append(line)
        except EOFError:
            break

    return "\n".join(lines).strip()


def cmd_add_task(
    image_mode: int | None = None,
    description: str | None = None,
    image_paths: list[str] | None = None,
    starter_code: str | None = None,
    tasks_file: str | None = None,
) -> int:
    """
    Add a new task from description text and/or images.

    Supports two modes:
    1. Interactive mode: Use -i 0 (no image) or -i 1 (with image) for stdin input
    2. Argument mode: Pass --description, --images, --starter-code directly

    Args:
        image_mode: 0 for text-only interactive, 1 for image interactive
        description: Text description (file path or inline text)
        image_paths: List of image file paths or URLs
        starter_code: Starter code from LeetCode (file path or inline code)
        tasks_file: Path to tasks JSON file

    Returns:
        Exit code (0 for success)
    """
    from .task_ingester import is_url

    desc_text = None
    starter_text = None
    img_paths = None

    # Interactive mode
    if image_mode is not None:
        console.print()
        console.print(
            Panel(
                "[bold]Interactive Task Input Mode[/bold]\n\n"
                "Paste your problem description and starter code below.",
                title="Add Task",
                border_style="cyan",
            )
        )
        console.print()

        # Get problem description
        desc_text = _read_multiline_input("Problem Description:")
        if not desc_text:
            console.print("[red]Error: Problem description cannot be empty[/red]")
            return 1
        console.print(f"[green]Got description ({len(desc_text)} chars)[/green]\n")

        # Get starter code
        starter_text = _read_multiline_input("Starter Code:")
        if starter_text:
            console.print(
                f"[green]Got starter code ({len(starter_text)} chars)[/green]\n"
            )
        else:
            console.print("[yellow]No starter code provided (optional)[/yellow]\n")

        # Get image if image_mode == 1
        if image_mode == 1:
            console.print("[bold cyan]Image Path/URL:[/bold cyan]")
            console.print(
                "[dim](Enter local file path or URL, leave empty to skip)[/dim]"
            )
            try:
                img_input = input().strip()
                if img_input:
                    img_paths = [img_input]
                    if is_url(img_input):
                        console.print(f"[green]Will fetch image from URL[/green]\n")
                    else:
                        if not Path(img_input).exists():
                            console.print(
                                f"[red]Error: Image not found: {img_input}[/red]"
                            )
                            return 1
                        console.print(
                            f"[green]Will use local image: {img_input}[/green]\n"
                        )
            except EOFError:
                pass

    else:
        # Argument mode (original behavior)
        if not description and not image_paths:
            console.print(
                "[yellow]No arguments provided. Use interactive mode:[/yellow]\n"
                "  [cyan]python -m mini_idler.cli add-task -i 0[/cyan]  (text only)\n"
                "  [cyan]python -m mini_idler.cli add-task -i 1[/cyan]  (with image)\n\n"
                "Or provide arguments directly:\n"
                '  [cyan]python -m mini_idler.cli add-task -d "description" -s "starter code"[/cyan]'
            )
            return 1

        # Handle description - could be a file path or inline text
        if description:
            desc_path = Path(description)
            if desc_path.exists() and desc_path.is_file():
                console.print(f"[dim]Reading description from file: {desc_path}[/dim]")
                desc_text = desc_path.read_text(encoding="utf-8")
            else:
                desc_text = description

        # Handle starter code - could be a file path or inline code
        if starter_code:
            starter_path = Path(starter_code)
            if starter_path.exists() and starter_path.is_file():
                console.print(
                    f"[dim]Reading starter code from file: {starter_path}[/dim]"
                )
                starter_text = starter_path.read_text(encoding="utf-8")
            else:
                starter_text = starter_code

        # Handle image paths (can be local paths or URLs)
        if image_paths:
            img_paths = []
            for p in image_paths:
                if is_url(p):
                    console.print(f"[dim]Will fetch image from URL: {p[:50]}...[/dim]")
                    img_paths.append(p)
                else:
                    path = Path(p)
                    if not path.exists():
                        console.print(f"[red]Error: Image not found: {p}[/red]")
                        return 1
                    img_paths.append(p)
            console.print(f"[dim]Processing {len(img_paths)} image(s)[/dim]")

    # Convert tasks_file to Path if provided
    tasks_path = Path(tasks_file) if tasks_file else None

    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            progress.add_task(
                description="Analyzing problem description with LLM...", total=None
            )
            task = ingest_task(
                description=desc_text, image_paths=img_paths, starter_code=starter_text
            )

        # Show extracted task info for confirmation
        console.print(
            Panel(
                f"[bold]Task ID:[/bold] {task.task_id}\n"
                f"[bold]Title:[/bold] {task.title}\n"
                f"[bold]Difficulty:[/bold] {task.difficulty}\n"
                f"[bold]Function:[/bold] {task.function_name}\n\n"
                f"[bold]Description:[/bold]\n{task.description[:200]}{'...' if len(task.description) > 200 else ''}\n\n"
                f"[bold]Examples:[/bold] {len(task.examples)}\n"
                f"[bold]Test Cases:[/bold] {len(task.test_cases)}\n"
                f"[bold]Edge Cases:[/bold] {len(task.edge_cases)}",
                title="Extracted Task Metadata",
                border_style="cyan",
            )
        )

        # Add to tasks file
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            progress.add_task(
                description="Adding task to builtin_tasks.json...", total=None
            )
            updated_path = add_task_to_builtin(task, tasks_path)

        console.print(
            Panel(
                f"[green]Task '{task.task_id}' added successfully![/green]\n\n"
                f"[bold]Tasks file:[/bold] {updated_path}\n\n"
                f"You can now generate an environment with:\n"
                f"  [cyan]python -m mini_idler.cli generate --task-id {task.task_id}[/cyan]",
                title="Success",
                border_style="green",
            )
        )
        return 0

    except ValueError as e:
        console.print(f"[red]Error: {e}[/red]")
        return 1
    except Exception as e:
        console.print(f"[red]Unexpected error: {e}[/red]")
        import traceback

        console.print(f"[dim]{traceback.format_exc()}[/dim]")
        return 1


def cmd_help(topic: str | None = None) -> int:
    """
    Display comprehensive help information.

    Args:
        topic: Specific command or topic to get help on

    Returns:
        Exit code (0 for success)
    """
    from rich.markdown import Markdown
    from rich.syntax import Syntax

    # Command details with examples
    COMMAND_HELP = {
        "list-tasks": {
            "description": "List all available coding tasks in the task library.",
            "usage": "python -m mini_idler.cli list-tasks",
            "examples": [
                ("List all tasks", "python -m mini_idler.cli list-tasks"),
            ],
            "output": "Displays a table with Task ID, Title, and Difficulty for each task.",
        },
        "generate": {
            "description": "Generate a complete coding environment for a specific task. Creates instructions.md, starter.py, tests/, and meta.json.",
            "usage": "python -m mini_idler.cli generate --task-id <TASK_ID> [--output-dir <DIR>]",
            "args": {
                "--task-id, -t": "Required. The ID of the task to generate (e.g., 'two_sum', 'lru_cache')",
                "--output-dir": "Optional. Output directory (defaults to generated/<task-id>)",
            },
            "examples": [
                (
                    "Generate two_sum environment",
                    "python -m mini_idler.cli generate --task-id two_sum",
                ),
                (
                    "Generate to custom directory",
                    "python -m mini_idler.cli generate --task-id lru_cache --output-dir ./my_tasks/lru",
                ),
            ],
        },
        "multi-step-solve": {
            "description": "Generate an environment and iteratively solve it using an RL-style agent loop. The LLM can run tests, observe failures, edit code, and repeat.",
            "usage": "python -m mini_idler.cli multi-step-solve --task-id <TASK_ID> [--output-dir <DIR>] [--max-steps <N>]",
            "args": {
                "--task-id": "Required. The ID of the task to solve",
                "--output-dir": "Optional. Output directory",
                "--max-steps": "Optional. Maximum interaction steps (default: 8)",
            },
            "examples": [
                (
                    "Multi-step solve",
                    "python -m mini_idler.cli multi-step-solve --task-id lru_cache",
                ),
                (
                    "With more steps",
                    "python -m mini_idler.cli multi-step-solve --task-id min_operations_equalize_subarrays --max-steps 12",
                ),
            ],
            "output": "Shows step-by-step progress with actions, rewards, and final QA results. Saves trajectory to JSONL file.",
        },
        "add-task": {
            "description": "Add a new coding task from a problem description. Supports interactive mode or direct arguments.",
            "usage": "python -m mini_idler.cli add-task -i <0|1>",
            "args": {
                "-i, --image": "Interactive mode: 0 = text only, 1 = with image input",
                "-d, --description": "Problem description (text string or path to file)",
                "--images": "Path(s) or URL(s) to screenshot images",
                "-s, --starter-code": "Starter code template from LeetCode",
                "--tasks-file": "Custom path to tasks JSON file",
            },
            "examples": [
                ("Interactive (text only)", "python -m mini_idler.cli add-task -i 0"),
                ("Interactive (with image)", "python -m mini_idler.cli add-task -i 1"),
                (
                    "Direct with args",
                    'python -m mini_idler.cli add-task -d "Given an array..." -s "def solve(x): pass"',
                ),
                (
                    "With image URL",
                    "python -m mini_idler.cli add-task -d problem.txt --images https://example.com/img.png",
                ),
            ],
            "notes": "Interactive mode prompts for description and starter code via stdin. Supports both local files and URLs for images.",
        },
    }

    TOPICS = {
        "workflow": {
            "title": "Typical Workflow",
            "content": """
## Typical Mini-Idler Workflow

### 1. Add a New Task (from LeetCode)
```bash
# Use interactive mode to paste problem description:
python -m mini_idler.cli add-task -i 0  # text only
python -m mini_idler.cli add-task -i 1  # with image
```

### 2. List Available Tasks
```bash
python -m mini_idler.cli list-tasks
```

### 3. Solve with LLM (includes generate + QA)
```bash
# Multi-step solve (recommended) - generates env, solves iteratively, runs QA:
python -m mini_idler.cli multi-step-solve --task-id <task_id>

# With more steps for harder problems:
python -m mini_idler.cli multi-step-solve --task-id <task_id> --max-steps 12
```

### 4. (Optional) Generate Environment Only
```bash
# If you want to manually implement the solution:
python -m mini_idler.cli generate --task-id <task_id>
```
""",
        },
        "environment": {
            "title": "Environment Variables",
            "content": """
## Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `GEMINI_API_KEY` | Google Gemini API key for LLM features | Yes (for solve/add-task) |

### Setup
```bash
# Add to your .env file or export directly:
export GEMINI_API_KEY="your-api-key-here"

# Or create a .env file in the project root:
echo 'GEMINI_API_KEY=your-api-key' > .env
```
""",
        },
        "files": {
            "title": "Generated Files",
            "content": """
## Generated Environment Structure

When you run `generate`, the following files are created:

```
generated/<task_id>/
├── instructions.md      # Problem description, examples, constraints
├── starter.py           # Skeleton code to implement
├── meta.json            # Metadata (task_id, difficulty, timestamps)
├── tests/
│   ├── __init__.py
│   └── test_task.py     # Pytest test cases
├── trajectories/        # Created by multi-step-solve
│   └── episode_*.jsonl  # Step-by-step agent logs
└── qa_report.json       # Created by qa command
```
""",
        },
        "rewards": {
            "title": "Reward System",
            "content": """
## Multi-Step Solve Reward System

The RL-style environment uses the following reward structure:

| Action | Condition | Reward |
|--------|-----------|--------|
| `run_tests` | First test run | -0.01 |
| `run_tests` | Tests fixed | +0.1 per test |
| `run_tests` | Tests broken | -0.1 per test |
| `run_tests` | All tests pass | +1.0 bonus |
| `edit_file` | Any edit | -0.005 |
| Unknown action | - | -0.01 |

**Goal**: Maximize total reward by efficiently fixing all tests.
""",
        },
    }

    if topic is None:
        # Show main help overview
        console.print()
        console.print(
            Panel(
                "[bold cyan]Mini-Idler[/bold cyan] - AI-Powered Coding Environment Generator\n\n"
                "Generate coding challenges, run QA checks, and solve problems with LLM agents.",
                title="Welcome",
                border_style="cyan",
            )
        )

        # Commands table
        table = Table(
            title="Available Commands",
            show_header=True,
            header_style="bold magenta",
            box=None,
        )
        table.add_column("Command", style="cyan", width=20)
        table.add_column("Description", style="white")

        commands = [
            ("list-tasks", "List all available coding tasks"),
            ("generate", "Generate a coding environment for a task"),
            ("multi-step-solve", "Iterative RL-style solving with QA"),
            ("add-task", "Add a new task from description/images"),
            ("help", "Show this help message"),
        ]

        for cmd, desc in commands:
            table.add_row(cmd, desc)

        console.print(table)
        console.print()

        # Quick start
        console.print(
            Panel(
                "[bold]Quick Start:[/bold]\n\n"
                "  [cyan]1.[/cyan] python -m mini_idler.cli list-tasks\n"
                "  [cyan]2.[/cyan] python -m mini_idler.cli generate --task-id two_sum\n"
                "  [cyan]3.[/cyan] python -m mini_idler.cli multi-step-solve --task-id two_sum\n",
                title="Getting Started",
                border_style="green",
            )
        )

        # Topics table
        topics_table = Table(
            title="Help Topics", show_header=True, header_style="bold yellow", box=None
        )
        topics_table.add_column("Topic", style="yellow", width=15)
        topics_table.add_column("Description", style="white")

        topics_list = [
            ("workflow", "Typical usage workflow"),
            ("environment", "Environment variables setup"),
            ("files", "Generated file structure"),
            ("rewards", "Multi-step reward system"),
        ]

        for t, desc in topics_list:
            topics_table.add_row(t, desc)

        console.print(topics_table)
        console.print()
        console.print(
            "[dim]Use [cyan]python -m mini_idler.cli help <command>[/cyan] for detailed command help[/dim]"
        )
        console.print(
            "[dim]Use [cyan]python -m mini_idler.cli help <topic>[/cyan] for topic guides[/dim]"
        )
        console.print()

    elif topic in COMMAND_HELP:
        # Show command-specific help
        cmd_info = COMMAND_HELP[topic]
        console.print()
        console.print(
            Panel(
                f"[bold]{cmd_info['description']}[/bold]",
                title=f"Command: {topic}",
                border_style="cyan",
            )
        )

        # Usage
        console.print(f"\n[bold yellow]Usage:[/bold yellow]")
        console.print(
            Syntax(
                cmd_info["usage"], "bash", theme="monokai", background_color="default"
            )
        )

        # Arguments
        if "args" in cmd_info:
            console.print(f"\n[bold yellow]Arguments:[/bold yellow]")
            args_table = Table(show_header=False, box=None, padding=(0, 2))
            args_table.add_column("Arg", style="green")
            args_table.add_column("Description")
            for arg, desc in cmd_info["args"].items():
                args_table.add_row(arg, desc)
            console.print(args_table)

        # Examples
        if "examples" in cmd_info:
            console.print(f"\n[bold yellow]Examples:[/bold yellow]")
            for desc, example in cmd_info["examples"]:
                console.print(f"  [dim]# {desc}[/dim]")
                console.print(
                    Syntax(
                        f"  {example}",
                        "bash",
                        theme="monokai",
                        background_color="default",
                    )
                )

        # Output
        if "output" in cmd_info:
            console.print(f"\n[bold yellow]Output:[/bold yellow]")
            console.print(f"  {cmd_info['output']}")

        # Notes
        if "notes" in cmd_info:
            console.print(f"\n[bold yellow]Notes:[/bold yellow]")
            console.print(f"  [dim]{cmd_info['notes']}[/dim]")

        console.print()

    elif topic in TOPICS:
        # Show topic guide
        topic_info = TOPICS[topic]
        console.print()
        console.print(Markdown(topic_info["content"]))
        console.print()

    else:
        # Unknown topic
        console.print(f"\n[red]Unknown help topic: '{topic}'[/red]")
        console.print("\nAvailable commands: " + ", ".join(COMMAND_HELP.keys()))
        console.print("Available topics: " + ", ".join(TOPICS.keys()))
        console.print(
            "\nUse [cyan]python -m mini_idler.cli help[/cyan] for overview.\n"
        )
        return 1

    return 0


def _sanitize_observation(obs: dict) -> dict:
    """Sanitize observation for JSON serialization (truncate long strings)."""
    result = dict(obs)
    if "starter_code" in result and len(result["starter_code"]) > 500:
        result["starter_code"] = result["starter_code"][:500] + "... (truncated)"
    if "last_test_output" in result and len(result["last_test_output"]) > 500:
        result["last_test_output"] = (
            result["last_test_output"][:500] + "... (truncated)"
        )
    return result


def _sanitize_action(action: dict) -> dict:
    """Sanitize action for JSON serialization (truncate long code)."""
    result = dict(action)
    if "new_code" in result and len(result["new_code"]) > 500:
        result["new_code"] = result["new_code"][:500] + "... (truncated)"
    return result


def main() -> int:
    """Main entry point for the CLI."""
    parser = create_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return 0

    if args.command == "list-tasks":
        return cmd_list_tasks()

    elif args.command == "generate":
        exit_code, _ = cmd_generate(args.task_id, args.output_dir)
        return exit_code

    elif args.command == "multi-step-solve":
        return cmd_multi_step_solve(args.task_id, args.output_dir, args.max_steps)

    elif args.command == "add-task":
        return cmd_add_task(
            image_mode=args.image,
            description=args.description,
            image_paths=args.images,
            starter_code=args.starter_code,
            tasks_file=args.tasks_file,
        )

    elif args.command == "help":
        return cmd_help(args.topic)

    else:
        console.print(f"[red]Unknown command: {args.command}[/red]")
        return 1


if __name__ == "__main__":
    sys.exit(main())
