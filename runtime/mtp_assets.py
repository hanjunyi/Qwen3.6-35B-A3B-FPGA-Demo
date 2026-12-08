# Created by hanjunyi
"""Local MTP assets and explicitly budgeted independent FPGA expert provider."""
import json
from collections import OrderedDict
from pathlib import Path
from runtime.assets import Assets,ROOT
from runtime.linear import FPGALinear
from runtime.expert_cache import ExpertCache


class MTPAssets(Assets):
    def __init__(self,main):
        self.root=main.root/'mtp'
        path=self.root/'manifest.json'
        if not path.exists():
            raise FileNotFoundError('MTP assets missing: run tools/prepare_mtp_assets.py with explicit --quant/--model, or use --no-mtp')
        self.manifest=json.loads(path.read_text())
        if self.manifest.get('schema')!='qwen36-mtp-assets-v1':raise ValueError('Unsupported MTP assets')
        if self.manifest['config']!=main.config:raise ValueError('MTP/main model config mismatch')
        self.config=main.config;self.embeddings=main.embeddings;self.tokenizer=main.tokenizer
        self.cpu_weights=OrderedDict();self.cpu_bytes=0;self.cpu_limit=256*1024*1024
        self.params=main.params


def mtp_reservation(assets,start,slots=8):
    resident={};cursor=start
    for name,info in assets.manifest['weights'].items():
        if '.experts.' in name or '.shared_expert_gate' in name:continue
        cursor=(cursor+4095)//4096*4096;resident[name]=cursor;cursor+=info['bytes_per_port']
    cache_base=(cursor+4095)//4096*4096
    sizes=[assets.manifest['weights']['mtp.layers.0.mlp.experts.0.'+s]['bytes_per_port'] for s in ['gate_proj','up_proj','down_proj']]
    stride=(sum(sizes)+4095)//4096*4096
    return resident,cache_base,cache_base+(slots+8)*stride


class MTPFPGALinear(FPGALinear):
    def __init__(self,assets,main,slots=8):
        self.assets=assets;self.board=main.board;self.bn=main.bn;self.active={};self.active_layer=0
        self.resident,self.cache_base,end=mtp_reservation(assets,main.layout['mtp_start'],slots)
        if end!=main.layout['mtp_end']:raise ValueError('MTP reserved layout mismatch')
        self.cache=ExpertCache(assets,self.board,self.cache_base,slots,layers=1,prefix='mtp.layers.0')
        self.stats={'calls':0,'resident_bytes':0,'subgraphs':0}
        try:
            for name,address in self.resident.items():
                info=assets.manifest['weights'][name];data=assets.packed(name,info['chin'],info['chout'])
                self.board.upload(data,address);self.stats['resident_bytes']+=data.nbytes
        except BaseException:self.cache.close();raise
        self.main=main

    def _weight(self,name,chin,chout,row_start=0,rows=None):
        if '.experts.' in name:
            expert=int(name.split('.experts.')[1].split('.')[0])
            if expert not in self.active:raise RuntimeError('MTP expert not pinned')
            suffix=name.rsplit('.',1)[1]
            return self.active[expert]+self.cache.offsets[['gate_proj','up_proj','down_proj'].index(suffix)]
        return self.resident[name]

    def argmax(self,x,read_logits=False):return self.main.argmax(x,read_logits)
