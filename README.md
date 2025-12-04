# Mini-Idler

> A prototype RL coding environment system inspired by [Idler.ai](https://idler.ai) — demonstrating the core mechanics of generating training environments for coding agents.

**Built in <3 days** to explore the observation-action-reward loop that powers RL-based code generation.

---

## What This Is

Mini-Idler is a working prototype that implements the core components of an RL coding environment:

1. **Task Ingestion** — Convert natural language (or LeetCode screenshots) into structured task metadata using Gemini vision
2. **Environment Generation** — Create complete coding environments with instructions, starter code, and pytest-based tests
3. **RL Runtime** — A Gym-like `CodingEnv` with `reset()`/`step()` that returns observations, rewards, and done signals
4. **Agent Loop** — Multi-step LLM policy that iteratively edits code based on test feedback
5. **Trajectory Logging** — JSONL logs in the format needed for offline RL training
6. **QA System** — Weighted scoring for environment quality (file completeness, instruction clarity, test coverage, execution)

---

## Architecture

```
                              MINI-IDLER SYSTEM
================================================================================

   +----------------+    +------------------+    +----------------------+
   |  Task Source   |--->|  Task Ingester   |--->|  Environment         |
   |  (text/image)  |    |  (Gemini Vision) |    |  Generator           |
   +----------------+    +------------------+    +----------+-----------+
                                                            |
                                                            v
   +---------------------------------------------------------------------+
   |                      Generated Environment                          |
   |  +---------------+ +------------+ +----------------+ +-----------+  |
   |  | instructions  | | starter.py | | tests/         | | meta.json |  |
   |  | .md           | |            | | test_task.py   | |           |  |
   |  +---------------+ +------------+ +----------------+ +-----------+  |
   +---------------------------------------------------------------------+
                                       |
                                       v
   +---------------------------------------------------------------------+
   |                            CodingEnv                                |
   |                                                                     |
   |     reset() --> Observation                                         |
   |                      |                                              |
   |                      v                                              |
   |     +-----------------------------------------------------------+   |
   |     |                     AGENT LOOP                            |   |
   |     |                                                           |   |
   |     |    Observation --> LLM Policy --> Action --> step()       |   |
   |     |         ^                                     |           |   |
   |     |         +-------- (obs, reward, done) <-------+           |   |
   |     |                                                           |   |
   |     +-----------------------------------------------------------+   |
   |                                                                     |
   +---------------------------------------------------------------------+
                                       |
                     +-----------------+-----------------+
                     v                                   v
            +----------------+                  +----------------+
            | Trajectory     |                  | QA Checker     |
            | Logger (.jsonl)|                  | (Scoring)      |
            +----------------+                  +----------------+
```

---

## The RL Interface

### Observation Space
```python
{
    "step": int,                    # Current step number
    "num_failing_tests": int|None,  # Number of failing tests (None if not yet run)
    "last_test_output": str,        # Truncated pytest output (800 chars)
    "starter_code": str             # Current contents of starter.py
}
```

### Action Space
```python
{"type": "run_tests"}                           # Execute pytest, observe results
{"type": "edit_file", "new_code": "..."}        # Overwrite starter.py
```

### Reward Function
| Event | Reward |
|-------|--------|
| First test run | -0.01 |
| Each test fixed | +0.1 |
| Each test broken | -0.1 |
| All tests pass | +1.0 (bonus) |
| Code edit | -0.005 |

---

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/tanayshah11/mini-idler-prot.git
cd mini-idler-prot

# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -e .

# Set up environment
cp .env.example .env
# Add your GEMINI_API_KEY to .env
```

### Usage

```bash
# List available tasks
python -m mini_idler.cli list-tasks

# Generate an environment
python -m mini_idler.cli generate --task-id two_sum

# Multi-step solve with LLM agent (includes QA)
python -m mini_idler.cli multi-step-solve --task-id two_sum

# Add a new task from description
python -m mini_idler.cli add-task -i 0  # Interactive text mode
python -m mini_idler.cli add-task -i 1  # Interactive with image

# Get help
python -m mini_idler.cli help
python -m mini_idler.cli help multi-step-solve
```

---

## Example: Multi-Step Solve

```bash
$ python -m mini_idler.cli multi-step-solve --task-id two_sum --max-steps 8
```

Output:
```
Step 1: Generating environment for 'two_sum'
+----------------------- Generation Complete -----------------------+
| Environment generated successfully!                               |
| Location: generated/two_sum                                       |
+-------------------------------------------------------------------+

Step 2: Running multi-step agent loop (max 8 steps)

Step 1: run_tests -> failing: 5, reward: -0.010
Step 2: edit_file (245 chars) -> reward: -0.005
Step 3: run_tests -> failing: 0, reward: +1.500

All tests passed!

+------------------- Multi-Step Solve Summary ---------------------+
| Total Steps: 3                                                    |
| Total Reward: +1.485                                              |
| Final Failing Tests: 0                                            |
+-------------------------------------------------------------------+

Step 3: Final QA after multi-step solve
+--------------------------- QA Result -----------------------------+
| PASS                                                              |
| Score: 100.0%                                                     |
+-------------------------------------------------------------------+
```

---

## Trajectory Format

Each episode produces a JSONL file in `generated/<task>/trajectories/`:

```jsonl
{"step": 0, "observation": {...}, "action": null, "reward": 0.0, "done": false, "type": "reset"}
{"step": 1, "observation": {...}, "action": {"type": "run_tests"}, "reward": -0.01, "done": false}
{"step": 2, "observation": {...}, "action": {"type": "edit_file", "new_code": "..."}, "reward": -0.005, "done": false}
{"step": 3, "observation": {...}, "action": {"type": "run_tests"}, "reward": 1.5, "done": true}
```

This format is ready for offline RL training (PPO, DPO, etc.).

---

## QA Scoring System

The QA checker evaluates generated environments on four dimensions:

| Check | Weight | What It Measures |
|-------|--------|------------------|
| **File Completeness** | 25% | All required files present (instructions.md, starter.py, tests/, meta.json) |
| **Instruction Quality** | 25% | No vague phrases, has required sections, sufficient length |
| **Test Quality** | 25% | Has assertions, meaningful test names, adequate coverage |
| **Test Execution** | 25% | Tests run without errors, pass rate |

---

## Project Structure

```
mini-idler-prot/
├── mini_idler/
│   ├── __init__.py          # Package exports
│   ├── cli.py               # Command-line interface
│   ├── task_ingester.py     # LLM-based task extraction
│   ├── env_generator.py     # Environment generation
│   ├── env_runtime.py       # RL environment runtime (CodingEnv)
│   ├── qa_checker.py        # Quality assurance checks
│   └── agent_solver.py      # LLM policy agent
├── example_tasks/
│   └── builtin_tasks.json   # Task library (6 problems)
├── generated/               # Generated environments (gitignored)
├── tests/
├── flow.md                  # Mermaid architecture diagrams
├── pyproject.toml
└── README.md
```

---

## Key Design Decisions

### Why Delta-Based Rewards?
Sparse rewards (only +1 at the end) provide no gradient signal during the episode. Delta-based rewards (+0.1 per test fixed) give the agent feedback at every step, making learning tractable.

### Why Separate `run_tests` and `edit_file` Actions?
This minimal action space forces the agent to explicitly choose between observing and acting. More complex action spaces (e.g., line-level edits) would require more training data.

### Why Truncate Observations?
LLM context windows are finite. Truncating pytest output to 800 chars and code to 500 chars keeps prompts manageable while preserving the most relevant information.

### Why JSONL for Trajectories?
Append-only format that's easy to stream, filter, and process. Each line is a complete JSON object—no parsing state needed.

---

## What's Not Implemented (Yet)

This is a prototype. Missing pieces for production:

- **Docker sandboxing** — Currently uses `subprocess.run()` with no isolation
- **Actual RL training** — Trajectories are logged but no training loop
- **Multi-file environments** — Only single `starter.py` editing
- **Rollback mechanism** — No way to undo edits that break tests
- **Parallel rollouts** — Single-threaded agent loop
- **Model abstraction** — Hardcoded to Gemini

---

## Task Library

Includes 6 built-in tasks with varying difficulty:

| Task ID | Title | Difficulty |
|---------|-------|------------|
| `two_sum` | Two Sum | Easy |
| `lru_cache` | LRU Cache Implementation | Medium |
| `maximum_substrings_with_distinct_start` | Maximum Substrings With Distinct Start | Medium |
| `count_elements_with_at_least_k_greater_values` | Count Elements With K Greater Values | Medium |
| `minimum_absolute_distance_between_mirror_pairs` | Minimum Mirror Pair Distance | Medium |
| `min_operations_equalize_subarrays` | Minimum Operations to Equalize Subarrays | Hard |

---

## Built With

- **Python 3.12**
- **Google Gemini** (2.5-flash for vision, 2.5-flash-lite for agent)
- **Pydantic** for structured output schemas
- **pytest** for test execution
- **Rich** for terminal UI

---

## Why I Built This

I built this to demonstrate understanding of the problem space: **RL training environments for coding agents**. This prototype shows:

1. I understand the **observation-action-reward loop**
2. I can build **end-to-end systems** (ingestion → generation → runtime → logging)
3. I think carefully about **reward shaping** and **trajectory format**
4. I know where the **hard problems** are (sandboxing, determinism, test quality)

---

## License

MIT

---

## Author

**Tanay Shah** — [GitHub](https://github.com/tanayshah11)
