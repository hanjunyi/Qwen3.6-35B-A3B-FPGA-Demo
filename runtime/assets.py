# Created by hanjunyi
"""Deployment assets: no old compiler, quantization project or original model dependency."""
from collections import OrderedDict
import json
from pathlib import Path
import numpy as np
from runtime.layout import unpack_weight,pack_weight

ROOT=Path(__file__).resolve().parents[1]


class Assets:
    def __init__(self,root=None):
        self.root=Path(root).resolve() if root else ROOT/'assets'
        self.manifest=json.loads((self.root/'manifest.json').read_text())
        if self.manifest['schema']!='qwen36-deploy-assets-v1':raise ValueError('Unsupported asset format')
        self.config=self.manifest['config']
        self.params=np.load(self.root/'gdn_params.npz',allow_pickle=False)
        info=self.manifest['embedding']
        self.embeddings=np.memmap(self.root/info['path'],dtype='<u2',mode='r',shape=tuple(info['shape']))
        self.tokenizer=self.root/'tokenizer'
        self.cpu_weights=OrderedDict();self.cpu_bytes=0;self.cpu_limit=256*1024*1024

    def packed(self,name,chin,chout,row_start=0,rows=None):
        info=self.manifest['weights'][name]
        if (info['chin'],info['chout'])!=(chin,chout):raise ValueError('Asset matrix shape mismatch')
        rows=chout-row_start if rows is None else rows
        if row_start%32 or rows%32 or row_start<0 or row_start+rows>chout:
            if row_start==0 and rows==chout and chout<32:pass
            else:raise ValueError('Packed row slice must align to32')
        matrix=np.memmap(self.root/info['path'],dtype=np.uint8,mode='r',shape=(32,info['bytes_per_port']))
        bytes_row=info['bytes_per_port']//((chout+31)//32)
        return matrix[:,(row_start//32)*bytes_row:((row_start+rows+31)//32)*bytes_row]

    def source(self,name,chin,chout,row_start=0,rows=None):
        rows=chout-row_start if rows is None else rows
        packed=self.packed(name,chin,chout,row_start,rows)
        q,s=unpack_weight(packed,rows,chin)
        return q,s

    def dequant(self,name,chin,chout,row_start=0,rows=None,cache=True):
        rows=chout-row_start if rows is None else rows;key=(name,chin,chout,row_start,rows)
        if key in self.cpu_weights:
            self.cpu_weights.move_to_end(key);return self.cpu_weights[key]
        q,s=self.source(name,chin,chout,row_start,rows);out=q.astype(np.float32)
        for group in range(s.shape[1]):out[:,group*128:(group+1)*128]*=s[:,group:group+1].astype(np.float32)
        if cache and out.nbytes<=self.cpu_limit:
            while self.cpu_weights and self.cpu_bytes+out.nbytes>self.cpu_limit:
                _,old=self.cpu_weights.popitem(last=False);self.cpu_bytes-=old.nbytes
            self.cpu_weights[key]=out;self.cpu_bytes+=out.nbytes
        return out

    def norm(self,name,dim):
        a=np.fromfile(self.root/self.manifest['norms'][name],dtype='<f2')
        if a.size!=dim or not np.isfinite(a).all():raise ValueError('Norm asset mismatch')
        return a.astype(np.float32)

    def embedding(self,token):
        if not 0<=int(token)<self.config['vocab_size']:raise ValueError('Invalid token')
        return (self.embeddings[int(token)].astype('<u4')<<16).view('<f4')

    def gdn(self,layer):
        from runtime.cpu_math import GDN
        p=f'block{layer:02d}.linear_attn'
        return GDN(self.dequant(p+'.conv1d',4,8192),self.params[f'layer{layer}.A_log'],
                   self.params[f'layer{layer}.dt_bias'],self.norm(p+'.norm',128))

    def attention(self,layer,max_tokens=2048):
        from runtime.cpu_math import FullAttention
        p=f'block{layer:02d}.self_attn'
        return FullAttention(self.norm(p+'.q_norm',256),self.norm(p+'.k_norm',256),max_tokens=max_tokens)
