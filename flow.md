# Mini-Idler System Architecture

This document provides visual diagrams of how the Mini-Idler system works.

---

## 1. High-Level System Overview

```mermaid
flowchart TB
    subgraph Input["Input Sources"]
        A1[Text Description]
        A2[LeetCode Screenshot]
        A3[Starter Code]
        A4[builtin_tasks.json]
    end

    subgraph TaskIngestion["Task Ingestion (task_ingester.py)"]
        B1[Gemini Vision LLM]
        B2[TaskMetadata Schema]
    end

    subgraph EnvGen["Environment Generation (env_generator.py)"]
        C1[instructions.md]
        C2[starter.py]
        C3[tests/test_task.py]
        C4[meta.json]
    end

    subgraph Runtime["RL Runtime (env_runtime.py)"]
        D1[CodingEnv]
        D2[reset/step API]
        D3[Reward Calculator]
    end

    subgraph Agent["Agent Solver (agent_solver.py)"]
        E1[LLM Policy]
        E2[Action Selection]
        E3[Code Generation]
    end

    subgraph QA["QA System (qa_checker.py)"]
        F1[File Checks]
        F2[Instruction Quality]
        F3[Test Quality]
        F4[Pytest Execution]
    end

    subgraph Output["Outputs"]
        G1[Solved Code]
        G2[Trajectory JSONL]
        G3[QA Report]
    end

    A1 & A2 & A3 --> B1
    B1 --> B2
    B2 --> A4
    A4 --> EnvGen
    EnvGen --> D1
    D1 <--> E1
    E1 --> E2
    E2 --> D2
    D2 --> D3
    D3 --> E1
    D1 --> F1 & F2 & F3 & F4
    E1 --> G1
    D1 --> G2
    F1 & F2 & F3 & F4 --> G3
```

---

## 2. Task Ingestion Flow

```mermaid
flowchart LR
    subgraph Input
        A[Problem Description<br/>Text/Image/Code]
    end

    subgraph Processing["Gemini LLM Processing"]
        B[Vision Model<br/>gemini-2.5-flash]
        C[Structured Output<br/>JSON Schema]
    end

    subgraph Schema["TaskMetadata Fields"]
        D1[task_id]
        D2[title]
        D3[description]
        D4[difficulty]
        D5[function_signature]
        D6[starter_code]
        D7[test_cases]
        D8[edge_cases]
        D9[hints/constraints]
    end

    subgraph Output
        E[builtin_tasks.json]
    end

    A --> B
    B --> C
    C --> D1 & D2 & D3 & D4 & D5 & D6 & D7 & D8 & D9
    D1 & D2 & D3 & D4 & D5 & D6 & D7 & D8 & D9 --> E
```

---

## 3. Environment Generation Flow

```mermaid
flowchart TD
    A[Task from JSON] --> B{Is Class-based?}

    B -->|Yes| C1[Generate Class Skeleton]
    B -->|No| C2[Generate Function Skeleton]

    C1 --> D[starter.py]
    C2 --> D

    A --> E[Format Description<br/>Examples, Constraints]
    E --> F[instructions.md]

    A --> G{Task Type}
    G -->|Class| H1[Generate Class Tests<br/>LRU Cache style]
    G -->|Function| H2[Generate Function Tests<br/>Input/Expected pairs]

    H1 --> I[tests/test_task.py]
    H2 --> I

    A --> J[Add Timestamps<br/>File List]
    J --> K[meta.json]

    subgraph "Generated Environment"
        D
        F
        I
        K
    end
```

---

## 4. RL Environment Step Loop (CodingEnv)

```mermaid
stateDiagram-v2
    [*] --> Reset

    Reset --> Observing: Initial Observation

    Observing --> ActionChoice: Agent Decides

    ActionChoice --> RunTests: type="run_tests"
    ActionChoice --> EditFile: type="edit_file"

    RunTests --> PytestExec: subprocess.run pytest
    PytestExec --> ParseResults: Extract pass/fail counts
    ParseResults --> ComputeReward: Delta-based reward

    EditFile --> WriteCode: Overwrite starter.py
    WriteCode --> SmallPenalty: reward = -0.005

    ComputeReward --> CheckDone
    SmallPenalty --> CheckDone

    CheckDone --> AllPassed: num_failing == 0
    CheckDone --> MaxSteps: step >= max_steps
    CheckDone --> Observing: Continue

    AllPassed --> [*]: done=True, +1.0 bonus
    MaxSteps --> [*]: done=True
```

---

## 5. Reward Structure

```mermaid
flowchart TD
    subgraph Actions
        A1[run_tests]
        A2[edit_file]
        A3[unknown]
    end

    subgraph "run_tests Rewards"
        B1[First Run] --> R1["-0.01"]
        B2[Tests Fixed] --> R2["+0.1 × num_fixed"]
        B3[Tests Broken] --> R3["-0.1 × num_broken"]
        B4[All Pass] --> R4["+1.0 bonus"]
    end

    subgraph "edit_file Rewards"
        C1[Any Edit] --> R5["-0.005"]
        C2[Empty Code] --> R6["-0.05"]
    end

    subgraph "unknown Rewards"
        D1[Unknown Action] --> R7["-0.01"]
    end

    A1 --> B1 & B2 & B3 & B4
    A2 --> C1 & C2
    A3 --> D1
```

---

## 6. Multi-Step Solve Flow (cmd_multi_step_solve)

```mermaid
sequenceDiagram
    participant CLI
    participant Generator as EnvironmentGenerator
    participant Env as CodingEnv
    participant Agent as LLM Agent
    participant Logger as TrajectoryLogger
    participant QA as QAChecker

    CLI->>Generator: generate_environment(task_id)
    Generator-->>CLI: env_path

    CLI->>Env: CodingEnv(env_path)
    CLI->>Logger: TrajectoryLogger(env_path)

    CLI->>Env: reset()
    Env-->>CLI: initial_observation
    Logger->>Logger: log(step=0, obs)

    loop Until done or max_steps
        CLI->>Agent: build_step_prompt(obs, history)
        Agent-->>CLI: action JSON
        CLI->>Env: step(action)
        Env-->>CLI: (obs, reward, done, info)
        Logger->>Logger: log(step, obs, action, reward)

        alt action.type == "run_tests"
            Env->>Env: subprocess pytest
            Env->>Env: compute delta reward
        else action.type == "edit_file"
            Env->>Env: write starter.py
        end
    end

    CLI->>QA: run_all_checks()
    QA-->>CLI: QAResult

    CLI->>Logger: close()
    Logger-->>CLI: trajectory.jsonl saved
```

---

## 7. QA Scoring System

```mermaid
pie title QA Score Weights
    "File Completeness" : 25
    "Instruction Quality" : 25
    "Test Quality" : 25
    "Test Execution" : 25
```

```mermaid
flowchart TD
    subgraph FileChecks["File Completeness (25%)"]
        F1[instructions.md exists?]
        F2[starter.py exists?]
        F3[tests/test_task.py exists?]
        F4[meta.json exists?]
    end

    subgraph InstructionChecks["Instruction Quality (25%)"]
        I1[Min length > 100 chars?]
        I2[No vague phrases?<br/>etc, somehow, stuff]
        I3[Has Description section?]
        I4[Has Examples section?]
        I5[Has Function Signature?]
    end

    subgraph TestChecks["Test Quality (25%)"]
        T1[Has test functions?]
        T2[Has assertions?]
        T3[No generic names?<br/>test_1, test_a]
    end

    subgraph ExecutionChecks["Execution (25%)"]
        E1[pytest runs?]
        E2[Tests collected?]
        E3[Pass rate]
    end

    F1 & F2 & F3 & F4 --> S1[File Score]
    I1 & I2 & I3 & I4 & I5 --> S2[Instruction Score]
    T1 & T2 & T3 --> S3[Test Score]
    E1 & E2 & E3 --> S4[Execution Score]

    S1 & S2 & S3 & S4 --> Final[Final Score<br/>0.0 - 1.0]
```

---

## 8. Observation & Action Space

```mermaid
classDiagram
    class Observation {
        +int step
        +int|None num_failing_tests
        +str last_test_output
        +str starter_code
    }

    class Action {
        +str type
        +str|None new_code
        +str|None reasoning
    }

    class RunTestsAction {
        +type = "run_tests"
    }

    class EditFileAction {
        +type = "edit_file"
        +str new_code
    }

    Action <|-- RunTestsAction
    Action <|-- EditFileAction

    class CodingEnv {
        +Path env_path
        +int max_steps
        +int step_count
        +int|None last_fail_count
        +reset() Observation
        +step(Action) tuple[Observation, float, bool, dict]
    }

    CodingEnv --> Observation : returns
    CodingEnv --> Action : accepts
```

---

## 9. Agent Decision Flow

```mermaid
flowchart TD
    A[Receive Observation] --> B{Tests run yet?}

    B -->|No| C[run_tests first]
    B -->|Yes| D{All tests passing?}

    D -->|Yes| E[Done - Success]
    D -->|No| F[Analyze test output]

    F --> G[Build prompt with:<br/>- Instructions<br/>- Test file<br/>- Current code<br/>- Test output<br/>- History]

    G --> H[LLM generates action]

    H --> I{Valid JSON?}
    I -->|No| J[Fallback: run_tests]
    I -->|Yes| K{Valid Python?}

    K -->|No| L[Fallback: run_tests]
    K -->|Yes| M[Execute action]

    J --> M
    L --> M

    M --> N[Return to Observation]
    N --> B
```

---

## 10. Trajectory Data Format

```mermaid
erDiagram
    EPISODE ||--o{ STEP : contains

    EPISODE {
        string filepath
        datetime created_at
    }

    STEP {
        int step_number
        string type
        json observation
        json action
        float reward
        boolean done
        json info
    }

    OBSERVATION {
        int step
        int num_failing_tests
        string last_test_output
        string starter_code
    }

    ACTION {
        string type
        string new_code
        string reasoning
    }

    STEP ||--|| OBSERVATION : has
    STEP ||--o| ACTION : has
```

**Sample JSONL Entry:**
```json
{"step": 1, "observation": {"step": 1, "num_failing_tests": 3, "last_test_output": "...", "starter_code": "..."}, "action": {"type": "edit_file", "new_code": "def two_sum(nums, target):\n    seen = {}\n    for i, n in enumerate(nums):\n        if target - n in seen:\n            return [seen[target-n], i]\n        seen[n] = i"}, "reward": -0.005, "done": false, "info": {"action": "edit_file"}}
```

---

## 11. CLI Command Flow

```mermaid
flowchart LR
    subgraph Commands
        C1[list-tasks]
        C2[generate]
        C3[multi-step-solve]
        C4[add-task]
        C5[help]
    end

    C1 --> L1[Load tasks JSON]
    L1 --> L2[Display table]

    C2 --> G1[Load task]
    G1 --> G2[Generate env]
    G2 --> G3[Create files]

    C3 --> M1[Generate env]
    M1 --> M2[Create CodingEnv]
    M2 --> M3[Agent loop]
    M3 --> M4[Run QA]
    M4 --> M5[Save trajectory]

    C4 --> A1[Read input]
    A1 --> A2[Call Gemini]
    A2 --> A3[Add to JSON]

    C5 --> H1[Show help text]
```

---

## Quick Reference: Key Files

| File | Purpose | Key Classes/Functions |
|------|---------|----------------------|
| `cli.py` | Command-line interface | `cmd_multi_step_solve()`, `cmd_generate()` |
| `env_generator.py` | Creates environments | `EnvironmentGenerator` |
| `env_runtime.py` | RL environment | `CodingEnv`, `TrajectoryLogger` |
| `qa_checker.py` | Quality assurance | `QAChecker`, `QAResult` |
| `agent_solver.py` | LLM policy | `choose_action_with_llm()` |
| `task_ingester.py` | Task extraction | `ingest_task()`, `TaskMetadata` |

---

## The Core RL Loop (Memorize This)

```
┌─────────────────────────────────────────────────────────────┐
│                                                             │
│   OBSERVATION ──► AGENT ──► ACTION ──► ENVIRONMENT ──►     │
│        ▲                                      │             │
│        │                                      │             │
│        └────────── REWARD + NEXT OBS ◄────────┘             │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

This is what Idler's training loop optimizes. Your trajectories capture this loop.
