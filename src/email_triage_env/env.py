from __future__ import annotations
import copy
from .data import TASK1_EMAILS, TASK2_EMAILS, TASK3_EMAILS
from .graders import Task1Grader, Task2Grader, Task3Grader
from .models import Action, ActionType, Observation, Reward, StepResult

STEP_PENALTY = -0.01
TASK_CONFIGS = {
    'task_easy':   {'name':'Email Labelling','max_steps':20,'emails':TASK1_EMAILS,'grader_cls':Task1Grader,
                    'description':'Label each of the 10 emails. Valid labels: billing, technical, sales, hr, spam, general_inquiry, complaint, praise.'},
    'task_medium': {'name':'Priority Triage','max_steps':25,'emails':TASK2_EMAILS,'grader_cls':Task2Grader,
                    'description':'First prioritise all 8 email IDs most to least urgent, then label each email.'},
    'task_hard':   {'name':'Full Support Workflow','max_steps':40,'emails':TASK3_EMAILS,'grader_cls':Task3Grader,
                    'description':'For all 6 emails: prioritise, label, draft a reply, and route to correct department.'},
}

class EmailTriageEnv:
    def __init__(self, task_id='task_easy'):
        if task_id not in TASK_CONFIGS: raise ValueError(f'Unknown task: {task_id}')
        self.task_id=task_id; self._config=TASK_CONFIGS[task_id]
        self._grader=self._obs=None
        self._step_count=0; self._cumulative_reward=0.0; self._done=False; self._history=[]

    def reset(self):
        cfg=self._config; self._grader=cfg['grader_cls']()
        self._step_count=0; self._cumulative_reward=0.0; self._done=False; self._history=[]
        self._obs=Observation(inbox=copy.deepcopy(cfg['emails']),task_id=self.task_id,
                              task_description=cfg['description'],max_steps=cfg['max_steps'],
                              info={'task_name':cfg['name']})
        return self._obs

    def step(self, action: Action):
        if self._obs is None: raise RuntimeError('Call reset() before step().')
        if self._done: raise RuntimeError('Episode done. Call reset().')
        self._step_count+=1; step_reward=STEP_PENALTY; grader_score=0.0
        info={'action_type': action.action_type}; atype=action.action_type
        if atype==ActionType.LABEL:
            r=self._grader.record_label(action.email_id, action.label or '')
            step_reward+=r; grader_score=r
        elif atype==ActionType.PRIORITISE:
            r=self._grader.record_priority_order(action.priority_order or [])
            step_reward+=r; grader_score=r
        elif atype==ActionType.DRAFT_REPLY and hasattr(self._grader,'record_reply'):
            r=self._grader.record_reply(action.email_id, action.reply_body or '')
            step_reward+=r; grader_score=r
        elif atype==ActionType.ROUTE and hasattr(self._grader,'record_route'):
            r=self._grader.record_route(action.email_id, action.department or '')
            step_reward+=r; grader_score=r
        elif atype==ActionType.DONE:
            final=self._grader.final_score(); step_reward=final['score']
            grader_score=final['score']; self._done=True; info['final_grader']=final
        if self._step_count>=self._config['max_steps']:
            self._done=True
            if 'final_grader' not in info: info['final_grader']=self._grader.final_score()
        self._cumulative_reward+=step_reward
        self._history.append({'step':self._step_count,'action':action.model_dump(),
                              'step_reward':round(step_reward,4),'cumulative':round(self._cumulative_reward,4)})
        self._obs=Observation(inbox=self._obs.inbox,task_id=self.task_id,
                              task_description=self._config['description'],
                              step_count=self._step_count,max_steps=self._config['max_steps'],
                              cumulative_reward=round(self._cumulative_reward,4),
                              done=self._done,info=info)
        return StepResult(observation=self._obs,
                         reward=Reward(step_reward=round(step_reward,4),
                                       cumulative_reward=round(self._cumulative_reward,4),
                                       grader_score=round(grader_score,4),breakdown=info),
                         done=self._done,info=info)

    def state(self):
        return {'task_id':self.task_id,'step_count':self._step_count,
                'max_steps':self._config['max_steps'],'cumulative_reward':round(self._cumulative_reward,4),
                'done':self._done,'history':self._history,
                'grader_state':self._grader.final_score() if self._grader and self._done else {}}