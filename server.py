import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List

app = FastAPI(title="Email Triage OpenEnv")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_env = None

class ResetRequest(BaseModel):
    task_id: str = "task_easy"

class StepRequest(BaseModel):
    action_type: str
    email_id: Optional[str] = None
    label: Optional[str] = None
    priority_order: Optional[List[str]] = None
    reply_body: Optional[str] = None
    department: Optional[str] = None

@app.get("/", response_class=HTMLResponse)
def root():
    return HTMLResponse("<h1>Email Triage OpenEnv is running!</h1><p>Visit <a href='/docs'>/docs</a> to use the API.</p>")

@app.get("/health")
def health():
    return {"status": "ok", "env_initialised": _env is not None}

@app.get("/tasks")
def list_tasks():
    return {"tasks": [
        {"id": "task_easy",   "difficulty": "easy",   "name": "Email Labelling"},
        {"id": "task_medium", "difficulty": "medium",  "name": "Priority Triage"},
        {"id": "task_hard",   "difficulty": "hard",    "name": "Full Support Workflow"},
    ]}

@app.post("/reset")
def reset(req: ResetRequest):
    global _env
    from email_triage_env import EmailTriageEnv
    _env = EmailTriageEnv(task_id=req.task_id)
    obs = _env.reset()
    return obs.model_dump()

@app.post("/step")
def step(req: StepRequest):
    if _env is None:
        raise HTTPException(status_code=400, detail="Call /reset first.")
    from email_triage_env import Action
    try:
        result = _env.step(Action(action_type=req.action_type, email_id=req.email_id,
                                   label=req.label, priority_order=req.priority_order,
                                   reply_body=req.reply_body, department=req.department))
        return result.model_dump()
    except Exception as e:
        raise HTTPException(status_code=422, detail=str(e))

@app.get("/state")
def state():
    if _env is None:
        raise HTTPException(status_code=400, detail="Call /reset first.")
    return _env.state()