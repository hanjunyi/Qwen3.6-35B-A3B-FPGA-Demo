# Created by hanjunyi
"""Greedy MTP drafting with target verification and exact rejection rollback.

Serial verification is the default reference decision path. Optional multirow
LMhead is experimental until its same-input argmax/rounding checks pass. No
unverified draft is emitted; weights cache may remain warm after a rollback.
"""
import time
import numpy as np
from runtime.state_checkpoint import checkpoint,restore

EOS={248044,248046}


class SpeculativeDecoder:
    def __init__(self,target,drafter,prompt_ids,prompt_hidden,steps=2,verify='serial',adaptive=True):
        if not 1<=steps<=8 or verify not in ('serial','batch'):raise ValueError('Invalid MTP steps/verification')
        self.target=target;self.drafter=drafter;self.steps=steps;self.verify=verify
        # Shrink the draft window after a rejection (the second draft rank has
        # much lower acceptance), then grow it back after fully accepted rounds.
        # This never changes verified greedy decisions, only how much speculative
        # work is issued before verification.
        self.adaptive=adaptive;self.window=steps
        self.failed=False
        rows=np.asarray(prompt_hidden,dtype=np.float32).reshape(len(prompt_ids),2048)
        self.hidden=rows[-1].copy();self.pending=None
        self.stats={'draft_tokens':0,'accepted_tokens':0,'rejected_rounds':0,'rounds':0,
                    'draft_s':0.,'verify_s':0.,'rollback_s':0.,'sync_s':0.,'checkpoint_s':0.,
                    'verification_rows':0,'bonus_tokens':0,
                    # Per-rank draft/accept counters for comparison with the
                    # quantization server's per-position acceptance report.
                    'drafts_by_rank':[0]*8,'accepted_by_rank':[0]*8}
        # Pair targethidden(position i) with token i+1; lastprompt input waits
        # for the target's firstgeneratedtoken. Never consume an invented token.
        t=time.perf_counter()
        for i in range(len(prompt_ids)-1):
            drafter.step(target.normalized_hidden(rows[i]),prompt_ids[i+1],i)
        self.stats['sync_s']+=time.perf_counter()-t

    def first(self):
        token=int(self.target.lm_token(self.hidden,False)[0]);self.pending=token
        return token

    def round(self,remaining):
        if self.failed:raise RuntimeError('Speculative session failed; do not reuse partial target state')
        try:return self._round(remaining)
        except BaseException:
            self.failed=True
            raise

    def _round(self,remaining):
        if self.pending is None or self.pending in EOS or remaining<1:return []
        # Leave room for the target correction/bonus token; never execute one
        # speculative input beyond the caller's2048context capacity.
        count=min(self.window if self.adaptive else self.steps,max(0,remaining-1))
        start_position=self.target.position
        dpos=self.drafter.snapshot();t=time.perf_counter()
        drafts=[];h=self.target.normalized_hidden(self.hidden);token=self.pending
        for offset in range(count):
            h=self.drafter.step(h,token,start_position-1+offset,draft=True)
            token=int(self.drafter.token(h));drafts.append(token)
            if token in EOS:break
        self.stats['draft_s']+=time.perf_counter()-t;self.stats['draft_tokens']+=len(drafts)
        for rank in range(len(drafts)):self.stats['drafts_by_rank'][rank]+=1
        snap=None
        if self.verify=='batch':
            t=time.perf_counter();snap=checkpoint(self.target);self.stats['checkpoint_s']+=time.perf_counter()-t
        inputs=[self.pending]+drafts
        t=time.perf_counter();rows=[];ids=[]
        if self.verify=='serial':
            # Same main-token decisions as ordinary greedy. Stop at the first
            # mismatch, so rejected suffix never enters targetstate in serialmode.
            for index,candidate in enumerate(inputs):
                if hasattr(self.target.linear,'cache'):
                    self.target.linear.cache.phase='mtp_verify';self.target.linear.cache.position=self.target.position
                row=self.target.step_hidden(candidate);rows.append(row.copy())
                ids.append(int(self.target.lm_token(row,False)[0]))
                if ids[-1] in EOS or (index<len(drafts) and ids[-1]!=drafts[index]):break
        else:
            if hasattr(self.target.linear,'cache'):
                self.target.linear.cache.phase='mtp_verify';self.target.linear.cache.position=self.target.position
            # Preserve every final hidden row (no gather). GDN/KV chronology is
            # maintained by layer-major prefill; expert union batches are reused.
            rows=list(self.target.prefill(inputs,return_all=True))
            normalized=np.stack([self.target.normalized_hidden(row) for row in rows])
            scaled=np.stack([self.target.linear._scaled(row)[0] for row in normalized])
            ids=self.target.linear.board.mtp_head_rows(scaled,self.target.linear.resident['lm_head'],self.target.linear._bn(248320))
        self.stats['verify_s']+=time.perf_counter()-t
        self.stats['verification_rows']+=len(rows)
        accepted=0
        for rank,(draft,verified) in enumerate(zip(drafts,ids)):
            if draft!=verified:break
            accepted+=1;self.stats['accepted_by_rank'][rank]+=1
            if draft in EOS:break
        emitted=drafts[:accepted]
        terminal=bool(emitted and emitted[-1] in EOS)
        if not terminal and len(emitted)<remaining:emitted.append(ids[accepted])
        emitted=emitted[:remaining]
        accepted_emitted=min(accepted,len(emitted))
        # State includes the old pending token and accepted drafts whose next
        # prediction was emitted. If budget/EOS stops on a draft, the last output
        # may remain unconsumed, matching ordinary generation.
        consumed=len(emitted)
        # All-accepted+bonus => len(drafts)+1 candidates consumed. Otherwise replay
        # only committed inputs, never the rejected suffix or unused bonus state.
        if self.verify=='batch' and consumed!=len(inputs):
            t=time.perf_counter();restore(self.target,snap)
            committed_inputs=inputs[:consumed];rows=[]
            for candidate in committed_inputs:rows.append(self.target.step_hidden(candidate).copy())
            self.stats['rollback_s']+=time.perf_counter()-t
        # Rebuild draft KV for confirmed main inputs, replacing recursive draft
        # hidden pairs with actual targethidden. Position alignment is original.
        self.drafter.restore(dpos);t=time.perf_counter()
        source=self.target.normalized_hidden(self.hidden)
        tokens=[self.pending]+emitted
        for index in range(consumed):
            self.drafter.step(source,tokens[index],start_position-1+index)
            source=self.target.normalized_hidden(rows[index])
        self.stats['sync_s']+=time.perf_counter()-t
        self.hidden=rows[-1].copy();self.pending=emitted[-1]
        self.stats['accepted_tokens']+=accepted_emitted
        self.stats['bonus_tokens']+=int(accepted==len(drafts) and not terminal and len(emitted)>accepted)
        self.stats['rejected_rounds']+=int(accepted<len(drafts))
        if self.adaptive:
            self.window=(min(self.steps,self.window+1) if drafts and accepted==len(drafts)
                         else max(1,min(self.steps,accepted)))
        self.stats['rounds']+=1
        return emitted

    def report(self):
        result=dict(self.stats)
        result['acceptance_rate']=result['accepted_tokens']/result['draft_tokens'] if result['draft_tokens'] else None
        result['per_rank_acceptance']=[(a/d if d else None)
            for a,d in zip(result['accepted_by_rank'],result['drafts_by_rank'])]
        # Same convention as the quantization server: one bonus/correction token
        # per round on top of steps*acceptance_rate accepted drafts.
        rate=result['acceptance_rate'] or 0.
        result['mean_acceptance_length']=1+self.steps*rate
        result['verification']=self.verify
        result['adaptive_steps']=self.adaptive
        result['final_window']=self.window
        return result
