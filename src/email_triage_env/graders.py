from .data import TASK1_GROUND_TRUTH, TASK2_GROUND_TRUTH, TASK3_GROUND_TRUTH

def _kendall_tau(predicted, reference):
    ids = [i for i in reference if i in predicted]
    n = len(ids)
    if n < 2: return 1.0
    pos = {e: i for i, e in enumerate(predicted)}
    c = d = 0
    for i in range(n):
        for j in range(i+1, n):
            pr = pos.get(ids[i], n) - pos.get(ids[j], n)
            rr = i - j
            if pr * rr > 0: c += 1
            elif pr * rr < 0: d += 1
    return round((c - d) / (n*(n-1)/2) / 2 + 0.5, 4)

class Task1Grader:
    def __init__(self): self.labels = {}; self.gt = TASK1_GROUND_TRUTH
    def record_label(self, eid, label):
        self.labels[eid] = label
        return 0.1 if self.gt.get(eid, {}).get('label') == label else 0.0
    def final_score(self):
        correct = sum(1 for e,l in self.labels.items() if self.gt.get(e,{}).get('label')==l)
        return {'score': round(correct/len(self.gt), 3), 'correct': correct, 'total': len(self.gt),
                'breakdown': {e: {'assigned': self.labels.get(e,'—'), 'expected': v['label'],
                                  'correct': self.labels.get(e)==v['label']}
                              for e,v in self.gt.items()}}

class Task2Grader:
    def __init__(self): self.order=[]; self.labels={}; self.gt=TASK2_GROUND_TRUTH
    def record_priority_order(self, order):
        self.order=order; return _kendall_tau(order, self.gt['priority_order']) * 0.5
    def record_label(self, eid, label):
        self.labels[eid]=label
        return (1/len(self.gt['labels']))*0.5 if self.gt['labels'].get(eid)==label else 0.0
    def final_score(self):
        os = _kendall_tau(self.order, self.gt['priority_order']) if self.order else 0.0
        correct = sum(1 for e,l in self.labels.items() if self.gt['labels'].get(e)==l)
        ls = correct / len(self.gt['labels'])
        return {'score': round(0.5*os+0.5*ls,3), 'ordering_score': round(os,3), 'label_score': round(ls,3)}

def _reply_quality(eid, body):
    if not body: return 0.0
    kws = TASK3_GROUND_TRUTH['reply_keywords'].get(eid, [])
    return round(sum(1 for k in kws if k.lower() in body.lower())/len(kws), 3) if kws else 0.5

class Task3Grader:
    def __init__(self): self.order=[]; self.labels={}; self.routes={}; self.replies={}; self.gt=TASK3_GROUND_TRUTH
    def record_priority_order(self, order):
        self.order=order; return _kendall_tau(order, self.gt['priority_order'])*0.25
    def record_label(self, eid, label):
        self.labels[eid]=label
        return (0.25/len(self.gt['labels'])) if self.gt['labels'].get(eid)==label else 0.0
    def record_route(self, eid, dept):
        self.routes[eid]=dept
        return (0.25/len(self.gt['routes'])) if self.gt['routes'].get(eid)==dept else 0.0
    def record_reply(self, eid, body):
        self.replies[eid]=body
        return (0.25/len(self.gt['reply_keywords']))*_reply_quality(eid,body)
    def final_score(self):
        os = _kendall_tau(self.order, self.gt['priority_order']) if self.order else 0.0
        ls = sum(1 for e,l in self.labels.items() if self.gt['labels'].get(e)==l)/len(self.gt['labels'])
        rs = sum(1 for e,d in self.routes.items() if self.gt['routes'].get(e)==d)/len(self.gt['routes'])
        rq = (sum(_reply_quality(e,b) for e,b in self.replies.items())/len(self.replies)) if self.replies else 0.0
        return {'score': round(0.25*os+0.25*ls+0.25*rs+0.25*rq,3),
                'ordering_score':round(os,3),'label_score':round(ls,3),
                'routing_score':round(rs,3),'reply_score':round(rq,3)}