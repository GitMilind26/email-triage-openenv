"""
Typed Pydantic v2 models for the Email Triage OpenEnv environment.
Implements the full OpenEnv spec: Observation, Action, Reward.
"""
from __future__ import annotations

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class EmailPriority(str, Enum):
    LOW    = "low"
    MEDIUM = "medium"
    HIGH   = "high"
    URGENT = "urgent"


class EmailLabel(str, Enum):
    BILLING         = "billing"
    TECHNICAL       = "technical"
    SALES           = "sales"
    HR              = "hr"
    SPAM            = "spam"
    GENERAL_INQUIRY = "general_inquiry"
    COMPLAINT       = "complaint"
    PRAISE          = "praise"


class Department(str, Enum):
    BILLING   = "billing"
    TECHNICAL = "technical"
    SALES     = "sales"
    HR        = "hr"
    ESCALATE  = "escalate"
    SPAM      = "spam"


class ActionType(str, Enum):
    LABEL       = "label"
    PRIORITISE  = "prioritise"
    DRAFT_REPLY = "draft_reply"
    ROUTE       = "route"
    DONE        = "done"


# ---------------------------------------------------------------------------
# Email object
# ---------------------------------------------------------------------------

class Email(BaseModel):
    model_config = ConfigDict(use_enum_values=True)

    id:        str
    subject:   str
    sender:    str
    body:      str
    timestamp: str
    priority:  EmailPriority = EmailPriority.MEDIUM


# ---------------------------------------------------------------------------
# Observation  (what the agent sees each step)
# ---------------------------------------------------------------------------

class Observation(BaseModel):
    inbox:              List[Email]
    task_id:            str
    task_description:   str
    step_count:         int   = 0
    max_steps:          int   = 30
    cumulative_reward:  float = 0.0
    done:               bool  = False
    info:               dict  = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Action  (what the agent sends each step)
# ---------------------------------------------------------------------------

class Action(BaseModel):
    model_config = ConfigDict(use_enum_values=True)

    action_type:    ActionType
    email_id:       Optional[str]       = None
    label:          Optional[str]       = None
    priority_order: Optional[List[str]] = None
    reply_body:     Optional[str]       = None
    department:     Optional[str]       = None


# ---------------------------------------------------------------------------
# Reward  (returned alongside observation)
# ---------------------------------------------------------------------------

class Reward(BaseModel):
    step_reward:       float = 0.0
    cumulative_reward: float = 0.0
    grader_score:      float = 0.0
    breakdown:         dict  = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Step result
# ---------------------------------------------------------------------------

class StepResult(BaseModel):
    observation: Observation
    reward:      Reward
    done:        bool
    info:        dict = Field(default_factory=dict)
