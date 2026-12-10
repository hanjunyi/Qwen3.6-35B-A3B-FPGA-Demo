# Created by hanjunyi
"""Transactional per-layer Top8 policy; no I/O or device state in this module."""
from collections import deque
from copy import deepcopy
from dataclasses import dataclass


@dataclass
class Miss:
    expert: int
    slot: int
    temporary: bool


@dataclass
class Plan:
    layer: int
    ids: tuple
    slots: dict
    misses: list
    hits: int
    evictions: int
    bypasses: int
    candidate: dict


class ExpertPolicy:
    def __init__(self, slots=24, kind='decay_lfu', horizon=16, layers=40, experts=256):
        # slots may be a scalar (uniform) or a per-layer pool plan (list).
        plan=[int(slots)]*layers if isinstance(slots,int) else [int(x) for x in slots]
        if len(plan)!=layers or any(not 8<=x<=experts for x in plan) or \
           kind not in ('lru','lfu','window_lfu','decay_lfu') or horizon < 1:
            raise ValueError('Invalid expert policy configuration')
        # Staging/bypass slot numbers start at the configured slot budget so the
        # cache can distinguish them even when a layer has fewer slots.
        self.slots=int(slots) if isinstance(slots,int) else max(plan)
        self.slots_by_layer=plan
        self.kind,self.horizon,self.experts=kind,horizon,experts
        self.layers=[dict(tags=[-1]*plan[layer], ages=[0]*plan[layer], freq=[0]*experts,
                          requests=0, clock=0, history=deque()) for layer in range(layers)]
        self.pending=None

    def begin(self, layer, ids):
        ids=tuple(int(i) for i in ids)
        if self.pending is not None or not 0 <= layer < len(self.layers):
            raise ValueError('Pending transaction or invalid layer')
        if len(ids)!=8 or len(set(ids))!=8 or any(not 0<=i<self.experts for i in ids):
            raise ValueError('Expected eight distinct routed experts')
        c=deepcopy(self.layers[layer]); freq=c['freq']
        if self.kind=='decay_lfu' and c['requests'] and c['requests']%self.horizon==0:
            c['freq']=freq=[f//2 for f in freq]
        if self.kind=='window_lfu':
            if len(c['history'])==self.horizon:
                for e in c['history'].popleft():freq[e]-=1
            c['history'].append(ids)
        for e in ids:freq[e]+=1
        c['requests']+=1
        required=set(ids); locations={e:s for s,e in enumerate(c['tags']) if e>=0}
        mapping={};misses=[];hits=0;evictions=0;bypasses=0
        for e in ids:
            if e in locations:
                slot=locations[e];mapping[e]=slot;hits+=1
                c['clock']+=1;c['ages'][slot]=c['clock']
        for e in ids:
            if e in mapping:continue
            free=next((s for s,t in enumerate(c['tags']) if t==-1),None)
            if free is None:
                eligible=[s for s,t in enumerate(c['tags']) if t not in required]
                if not eligible:raise RuntimeError('No unpinned expert victim')
                key=(lambda s:(c['ages'][s],s)) if self.kind=='lru' else (
                    lambda s:(freq[c['tags'][s]],c['ages'][s],s))
                free=min(eligible,key=key);old=c['tags'][free]
                if self.kind!='lru' and freq[e]<freq[old]:
                    mapping[e]=self.slots+bypasses
                    misses.append(Miss(e,self.slots+bypasses,True));bypasses+=1
                    continue
                evictions+=1
            c['clock']+=1;c['ages'][free]=c['clock'];c['tags'][free]=e
            mapping[e]=free;misses.append(Miss(e,free,False))
        self.pending=Plan(layer,ids,mapping,misses,hits,evictions,bypasses,c)
        return self.pending

    def commit(self, plan):
        if plan is not self.pending:raise ValueError('Wrong cache transaction')
        self.layers[plan.layer]=plan.candidate;self.pending=None

    def abort(self, plan):
        if plan is not self.pending:raise ValueError('Wrong cache transaction')
        self.pending=None

    def resident(self, layer):
        return list(self.layers[layer]['tags'])

    def clone(self):
        if self.pending is not None:raise ValueError('Cannot clone pending policy')
        return deepcopy(self)
