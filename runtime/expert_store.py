# Created by hanjunyi
"""Indexed per-layer expert records and direct preadv into reusable DMA buffers."""
import json
import os
from pathlib import Path
import time
import numpy as np


def aligned_array(shape):
    size=int(np.prod(shape));owner=np.empty(size+4095,dtype=np.uint8)
    shift=(-owner.ctypes.data)%4096
    return owner[shift:shift+size].reshape(shape)


class ExpertStore:
    def __init__(self, assets, stride, batch=8, coalesce=True, layers=40, prefix='block00'):
        self.assets=assets;self.root=assets.root/'experts_packed'
        metadata=json.loads((self.root/'index.json').read_text())
        self.sizes=metadata['projection_bytes_per_port'];self.record_bytes=sum(self.sizes)
        expected=[assets.manifest['weights'][prefix+'.mlp.experts.0.'+p]['bytes_per_port']
                  for p in ['gate_proj','up_proj','down_proj']]
        if metadata.get('format')!='expert-port-gate-up-down-v1' or metadata.get('ports')!=32 or self.sizes!=expected:
            raise ValueError('Expert store format/projection sizes do not match deployment assets')
        if stride<self.record_bytes or stride%4096 or not 1<=batch<=8:
            raise ValueError('Invalid expert store DMA record geometry')
        self.stride=stride;self.coalesce=coalesce;self.fds={}
        self.buffer=aligned_array((32,batch,stride));self.buffer.fill(0)
        self.stats={'read_calls':0,'read_bytes':0,'read_s':0.,'merged_reads':0,'short_reads':0}
        self.batch=batch
        self.layers=layers
        if metadata['experts']!=256 or metadata['layers']!=layers:raise ValueError('Expert pack geometry mismatch')
    def close(self):
        for fd in self.fds.values():os.close(fd)
        self.fds.clear()
    def read(self,layer,ids):
        if not 0<=layer<self.layers or not 1<=len(ids)<=self.batch or any(not 0<=e<256 for e in ids):raise ValueError('Invalid expert read')
        if layer not in self.fds:
            path=self.root/f'BLOCK{layer:02d}.pack'
            fd=os.open(path,os.O_RDONLY|os.O_CLOEXEC)
            if os.fstat(fd).st_size!=256*32*self.record_bytes:
                os.close(fd);raise ValueError('Packed layer size mismatch')
            self.fds[layer]=fd
        requests=sorted(enumerate(ids),key=lambda x:x[1]) if self.coalesce else list(enumerate(ids))
        self.buffer[:,:len(ids)].fill(0)
        tick=time.perf_counter();first=0
        while first<len(requests):
            end=first+1
            while self.coalesce and end<len(requests) and requests[end][1]==requests[end-1][1]+1:end+=1
            vectors=[memoryview(self.buffer[port,rank,:self.record_bytes])
                     for rank,expert in requests[first:end] for port in range(32)]
            offset=requests[first][1]*32*self.record_bytes
            remaining=sum(v.nbytes for v in vectors)
            if end-first>1:self.stats['merged_reads']+=1
            while vectors:
                try:got=os.preadv(self.fds[layer],vectors,offset)
                except InterruptedError:continue
                self.stats['read_calls']+=1
                if got<=0:raise IOError('Truncated expert record')
                self.stats['read_bytes']+=got
                if got<remaining:self.stats['short_reads']+=1
                remaining-=got;offset+=got
                while vectors and got>=vectors[0].nbytes:got-=vectors.pop(0).nbytes
                if got:vectors[0]=vectors[0][got:]
            first=end
        self.stats['read_s']+=time.perf_counter()-tick
        return self.buffer[:,:len(ids)]
