# Created by hanjunyi
"""Explicit read-only MTP checkpoint import; deployment uses only local assets."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.layout import pack_weight,unpack_weight
from tools.prepare_assets import Original
ROOT=Path(__file__).resolve().parents[1]


def matrices():
    yield 'mtp.fc','mtp.fc.weight',4096,2048
    p='mtp.layers.0'
    for suffix,i,o in [('q_proj',2048,8192),('k_proj',2048,512),('v_proj',2048,512),('o_proj',4096,2048)]:
        yield p+'.self_attn.'+suffix,p+'.self_attn.'+suffix+'.weight',i,o
    yield p+'.mlp.gate',p+'.mlp.gate',2048,256
    yield p+'.mlp.shared_expert_gate',p+'.mlp.shared_expert_gate.weight',2048,1
    for expert in list(map(str,range(256)))+['shared_expert']:
        ep=p+'.mlp.'+('shared_expert' if expert=='shared_expert' else 'experts.'+expert)
        for suffix,i,o in [('gate_proj',2048,512),('up_proj',2048,512),('down_proj',512,2048)]:
            yield ep+'.'+suffix,ep+'.'+suffix+('.weight' if expert=='shared_expert' else ''),i,o


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quant',required=True);parser.add_argument('--model',required=True)
    parser.add_argument('--output',default=str(ROOT/'assets/mtp'));a=parser.parse_args()
    quant,model,out=map(lambda p:Path(p).resolve(),[a.quant,a.model,a.output])
    if out.exists():raise FileExistsError('MTP output already exists; choose a new directory')
    for source in [quant,model]:
        if out==source or source in out.parents:raise ValueError('Cannot write into source assets')
    if {'dlavm_simtool','MoE_Flow_Release','Qwen3.6-35B-A3B-Quant','qwen35_p023_native16_final_20261201'}.intersection(out.parts):
        raise ValueError('Refusing old project output')
    config=json.loads((model/'config.json').read_text())['text_config']
    if config.get('mtp_num_hidden_layers')!=1 or config.get('mtp_use_dedicated_embeddings'):
        raise ValueError('Only single-layer shared embedding/head MTP is supported')
    entries=list(matrices())
    for name,source,i,o in entries:
        q=quant/(source+'.qweight.bin');s=quant/(source+'.scales.bin')
        if q.stat().st_size!=i*o*4 or s.stat().st_size!=o*((i+127)//128)*2:
            raise ValueError('MTP source dimensions mismatch: '+source)
    out.mkdir(parents=True);(out/'weights').mkdir();(out/'norms').mkdir();(out/'experts_packed').mkdir()
    manifest={'created_by':'hanjunyi','schema':'qwen36-mtp-assets-v1','config':config,'weights':{},'norms':{},
              'embedding':'shared main embedding','lm_head':'shared main LM head','layers':1,'experts':256,
              'source_hashes':{}}
    report={'created_by':'hanjunyi','status':'RUNNING','matrices':0}
    (out/'PREPARATION.json').write_text(json.dumps(report,indent=2)+'\n')
    for n,(name,source,i,o) in enumerate(entries):
        qp=quant/(source+'.qweight.bin');sp=quant/(source+'.scales.bin')
        q=np.memmap(qp,dtype='<i4',mode='r',shape=(o,i));s=np.memmap(sp,dtype='<f2',mode='r',shape=(o,(i+127)//128))
        packed=pack_weight(q,s)
        # inverse sample includes first/middle/last rows, not all dequantized weights.
        q2,s2=unpack_weight(packed,o,i)
        samples=[0,o//2,o-1]
        if not np.array_equal(q2[samples],q[samples]) or not np.array_equal(s2[samples],s[samples]):
            raise ValueError('MTP packing audit failed: '+name)
        target=out/'weights'/(name+'.hbm.bin');packed.tofile(target)
        manifest['weights'][name]={'path':'weights/'+target.name,'chin':i,'chout':o,'bytes_per_port':packed.shape[1]}
        for file in [qp,sp]:
            with file.open('rb') as stream:manifest['source_hashes'][file.name]=hashlib.file_digest(stream,'sha256').hexdigest()
        report['matrices']=n+1
        if n%100==0:print('MTP packed',n+1,'/',len(entries),flush=True)
    original=Original(model)
    norms=[('mtp.pre_fc_norm_embedding',2048),('mtp.pre_fc_norm_hidden',2048),('mtp.norm',2048),
           ('mtp.layers.0.input_layernorm',2048),('mtp.layers.0.post_attention_layernorm',2048),
           ('mtp.layers.0.self_attn.q_norm',256),('mtp.layers.0.self_attn.k_norm',256)]
    for name,dim in norms:
        values=original.fp32(name+'.weight').astype('<f2')
        if values.shape!=(dim,) or not np.isfinite(values).all():raise ValueError('Invalid MTP norm: '+name)
        target=out/'norms'/(name+'.bin');values.tofile(target);manifest['norms'][name]='norms/'+target.name
    sizes=[manifest['weights']['mtp.layers.0.mlp.experts.0.'+s]['bytes_per_port'] for s in ['gate_proj','up_proj','down_proj']]
    target=out/'experts_packed/BLOCK00.pack'
    with target.open('wb') as stream:
        for expert in range(256):
            data=[np.memmap(out/manifest['weights'][f'mtp.layers.0.mlp.experts.{expert}.'+s]['path'],dtype=np.uint8,mode='r',shape=(32,size))
                  for s,size in zip(['gate_proj','up_proj','down_proj'],sizes)]
            for port in range(32):
                for projection in data:stream.write(projection[port].tobytes())
    (out/'experts_packed/index.json').write_text(json.dumps({'created_by':'hanjunyi','format':'expert-port-gate-up-down-v1',
        'ports':32,'layers':1,'experts':256,'projection_bytes_per_port':sizes},indent=2)+'\n')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    report.update(status='COMPLETED',packed_expert_bytes=target.stat().st_size)
    (out/'PREPARATION.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Imported independent MTP assets:',out,flush=True)

if __name__=='__main__':main()
