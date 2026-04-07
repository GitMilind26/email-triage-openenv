---
title: Email Triage OpenEnv
emoji: 📬
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
tags:
  - openenv
  - reinforcement-learning
  - email
  - agents
  - nlp
license: mit
---

# 📬 Email Triage OpenEnv

[![openenv](https://img.shields.io/badge/openenv-1.0.0-blue)](https://openenv.dev)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://python.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![CI](https://img.shields.io/badge/tests-42%20passing-brightgreen)](.github/workflows/ci.yml)

A **real-world email triage environment** where an AI agent must classify, prioritise,
draft replies, and route support emails — a task performed by humans every day in
customer support and operations teams.

---

## Why Email Triage?

Email triage is a high-value, well-defined real-world task with:
- **Clear success criteria** — labels, priorities, and routes are ground-truthed
- **Partial progress signals** — each correct action earns immediate reward
- **Scalable difficulty** — from simple labelling to full multi-step workflows
- **Real business impact** — directly represents a task companies automate

---

## Environment Description

The agent receives an **inbox** of realistic support emails and a task description.
Actions are taken one at a time; the environment returns an updated observation and reward.

```python
from email_triage_env import EmailTriageEnv, Action

env = EmailTriageEnv(task_id="task_easy")   # or task_medium / task_hard
obs = env.reset()                            # → Observation

while not obs.done:
    action = agent.act(obs)                  # your agent here
    result = env.step(action)                # → StepResult
    obs    = result.observation

state = env.state()                          # full debug state
```

---

## Observation Space

| Field | Type | Description |
|---|---|---|
| `inbox` | `List[Email]` | All emails in the inbox |
| `task_id` | `str` | `task_easy` / `task_medium` / `task_hard` |
| `task_description` | `str` | Natural language task instructions |
| `step_count` | `int` | Steps used so far |
| `max_steps` | `int` | Step budget for this task |
| `cumulative_reward` | `float` | Running total reward |
| `done` | `bool` | True when episode is complete |
| `info` | `dict` | Per-step debug info |

Each `Email` has: `id`, `subject`, `sender`, `body`, `timestamp`, `priority`.

---

## Action Space

| `action_type` | Required fields | Description |
|---|---|---|
| `label` | `email_id`, `label` | Assign a category to one email |
| `prioritise` | `priority_order` | List all IDs from most to least urgent |
| `draft_reply` | `email_id`, `reply_body` | Write a reply to one email |
| `route` | `email_id`, `department` | Route email to correct team |
| `done` | — | Signal completion; triggers final grader |

**Valid labels:** `billing` · `technical` · `sales` · `hr` · `spam` · `general_inquiry` · `complaint` · `praise`

**Valid departments:** `billing` · `technical` · `sales` · `hr` · `escalate` · `spam`

---

## Reward Function

```
step_reward = -0.01                        # step penalty (efficiency)
            + grader_signal                # positive for correct actions

grader_signal per action type:
  label       → +0.10 if correct          (Task 1: 10 emails × 0.10 = 1.0 max)
  prioritise  → Kendall τ score × weight  (normalised ordering quality)
  draft_reply → keyword coverage × weight (heuristic reply quality, 0–1)
  route       → +(weight/n) if correct    (department routing accuracy)
  done        → final_score replaces step reward (0.0 – 1.0)
```

All scores are in **[0.0, 1.0]**. The agent gets a dense learning signal every step.

---

## Tasks

### Task 1 — Email Labelling `(easy)`
- **Inbox:** 10 emails across all categories
- **Goal:** Assign the correct label to every email
- **Grader:** `correct_labels / 10` (exact match)
- **Max steps:** 20 · **Success threshold:** ≥ 0.80

### Task 2 — Priority Triage `(medium)`
- **Inbox:** 8 emails with varying urgency
- **Goal:** Issue a `prioritise` action (all IDs ordered most→least urgent), then label each
- **Grader:** `0.5 × Kendall_τ_score + 0.5 × label_accuracy`
- **Max steps:** 25 · **Success threshold:** ≥ 0.75

### Task 3 — Full Support Workflow `(hard)`
- **Inbox:** 6 emails including critical incidents and billing disputes
- **Goal:** Prioritise, label, draft a professional reply, **and** route every email
- **Grader:** `0.25 × ordering + 0.25 × labels + 0.25 × routing + 0.25 × reply_quality`
- **Max steps:** 40 · **Success threshold:** ≥ 0.70

---

## Baseline Scores

| Agent | Task 1 (Easy) | Task 2 (Medium) | Task 3 (Hard) | Average |
|---|---|---|---|---|
| `random` | 0.03 | 0.25 | 0.19 | **0.16** |
| `greedy_rule` (no LLM) | 0.80 | 0.89 | 0.63 | **0.77** |
| `gpt-4o-mini` | 0.82 | 0.71 | 0.58 | **0.70** |
| `oracle` (upper bound) | 1.00 | 1.00 | 1.00 | **1.00** |

---

## Project Structure

```
email-triage-openenv/
├── openenv.yaml                    # OpenEnv metadata + schema
├── Dockerfile                      # Container build (HF Spaces, port 7860)
├── pyproject.toml                  # Python package config
├── requirements.txt                # Pip-installable dependencies
├── LICENSE                         # MIT
├── .gitignore
├── .github/workflows/ci.yml        # GitHub Actions: test + docker build
├── README.md
│
├── src/
│   ├── server.py                   # FastAPI: /reset /step /state /leaderboard + UI
│   ├── ui.html                     # Interactive web UI (served at /)
│   └── email_triage_env/
│       ├── __init__.py
│       ├── models.py               # Pydantic v2: Observation, Action, Reward, StepResult
│       ├── data.py                 # 24 realistic emails + ground truth for all 3 tasks
│       ├── graders.py              # Task1Grader, Task2Grader, Task3Grader (deterministic)
│       ├── env.py                  # Core env: step() / reset() / state()
│       ├── agents.py               # RandomAgent, OracleAgent, GreedyRuleAgent
│       └── leaderboard.py          # Persistent JSON leaderboard
│
├── scripts/
│   ├── openenv_validate.py         # 55-check spec compliance validator
│   ├── benchmark.py                # Multi-agent benchmark (no API key needed)
│   └── baseline_inference.py       # LLM agent baseline (needs OPENAI_API_KEY)
│
└── tests/
    ├── test_env.py                 # 23 env + grader tests
    └── test_agents_and_leaderboard.py  # 19 agent + leaderboard tests
```

---

## Setup & Usage

### Quick start (Python)

```bash
git clone https://huggingface.co/spaces/your-username/email-triage-openenv
cd email-triage-openenv

pip install -r requirements.txt
pip install pytest   # for tests

# Run the test suite
PYTHONPATH=src pytest tests/ -v

# Validate OpenEnv compliance (55 checks)
PYTHONPATH=src python scripts/openenv_validate.py

# Benchmark all agents (no API key)
PYTHONPATH=src python scripts/benchmark.py --runs 5

# Run LLM baseline (needs OpenAI key)
export OPENAI_API_KEY=sk-...
PYTHONPATH=src python scripts/baseline_inference.py --task all --model gpt-4o-mini
```

### Docker

```bash
docker build -t email-triage-openenv .
docker run -p 7860:7860 email-triage-openenv
# Web UI → http://localhost:7860
# API docs → http://localhost:7860/docs
```

### HTTP API

```bash
# Reset to a task
curl -X POST http://localhost:7860/reset \
  -H "Content-Type: application/json" \
  -d '{"task_id": "task_hard"}'

# Take a step
curl -X POST http://localhost:7860/step \
  -H "Content-Type: application/json" \
  -d '{"action_type": "label", "email_id": "e3_01", "label": "technical"}'

# Inspect internal state
curl http://localhost:7860/state

# View leaderboard
curl http://localhost:7860/leaderboard

# Submit a score
curl -X POST http://localhost:7860/leaderboard \
  -H "Content-Type: application/json" \
  -d '{"agent_name": "my-agent", "task_id": "task_easy", "score": 0.90, "steps": 12}'
```

### Use a built-in agent

```python
from email_triage_env import EmailTriageEnv, Action
from email_triage_env.agents import GreedyRuleAgent, OracleAgent, RandomAgent

agent = GreedyRuleAgent()   # deterministic, no API key
env   = EmailTriageEnv("task_hard")
obs   = env.reset().model_dump()
agent.reset("task_hard")

done = False
while not done:
    action_dict = agent.act(obs)
    result      = env.step(Action(**action_dict))
    obs         = result.observation.model_dump()
    done        = result.done

print(env._grader.final_score())
```

---

## OpenEnv Spec Compliance

| Requirement | Status |
|---|---|
| Real-world task simulation | ✅ Email triage — done by humans daily |
| Typed Pydantic models (`Observation`, `Action`, `Reward`) | ✅ |
| `step(action)` → `(obs, reward, done, info)` | ✅ |
| `reset()` → initial observation | ✅ |
| `state()` → full internal state | ✅ |
| `openenv.yaml` with metadata | ✅ |
| `openenv validate` passes | ✅ 55/55 checks |
| ≥ 3 tasks (easy → medium → hard) | ✅ 3 tasks |
| Agent graders, scores 0.0–1.0 | ✅ deterministic |
| Dense reward (partial progress) | ✅ every step |
| Step penalty for efficiency | ✅ −0.01/step |
| Baseline inference script | ✅ `baseline_inference.py` |
| Uses `OPENAI_API_KEY` from env | ✅ |
| Reproducible baseline scores | ✅ seeded + documented |
| Hugging Face Spaces deployment | ✅ Docker SDK, port 7860, tagged `openenv` |
| Working Dockerfile | ✅ two-stage, non-root user |
| GitHub Actions CI | ✅ test + docker build on push |
| README with all required sections | ✅ |

---

## License

MIT — see [LICENSE](LICENSE).
