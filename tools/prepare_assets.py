# Created by hanjunyi
"""One-time, explicit read-only import into a self-contained deployment bundle.

Run this preparation tool on the build machine. Runtime never uses these source
paths: it consumes only Demo/assets. Writes compact signed-INT4 HBM weights,
FP16 scales, original BF16 embeddings, small FP32 GDN parameters and tokenizer.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
from runtime.layout import pack_weight


def matrices(config):
    for layer, kind in enumerate(config['layer_types']):
        p = f'block{layer:02d}'
        if kind == 'linear_attention':
            for suffix,i,o in [('in_proj_qkv',2048,8192),('in_proj_z',2048,4096),('in_proj_a',2048,32),
                               ('in_proj_b',2048,32),('out_proj',4096,2048),('conv1d',4,8192)]:
                yield p+'.linear_attn.'+suffix,i,o
        else:
            for suffix,i,o in [('q_proj',2048,8192),('k_proj',2048,512),('v_proj',2048,512),('o_proj',4096,2048)]:
                yield p+'.self_attn.'+suffix,i,o
        yield p+'.mlp.gate',2048,256
        yield p+'.mlp.shared_expert_gate',2048,1
        for expert in list(map(str,range(256)))+['shared_expert']:
            ep=p+'.mlp.'+('shared_expert' if expert=='shared_expert' else 'experts.'+expert)
            for suffix,i,o in [('gate_proj',2048,512),('up_proj',2048,512),('down_proj',512,2048)]:
                yield ep+'.'+suffix,i,o
    yield 'lm_head',2048,248320


def source_base(root,name):
    return root/f'BLOCK{int(name[5:7]):02d}'/name if name.startswith('block') else root/name


class Original:
    def __init__(self, model):
        self.model=model
        self.index=json.loads((model/'model.safetensors.index.json').read_text())['weight_map']
        self.headers={}
    def tensor(self,name):
        path=self.model/self.index[name]
        if path.name not in self.headers:
            with path.open('rb') as f:
                n=struct.unpack('<Q',f.read(8))[0]
                if n>20_000_000:raise ValueError('Invalid tensor metadata')
                self.headers[path.name]=(n+8,json.loads(f.read(n)))
        offset,header=self.headers[path.name];entry=header[name]
        dtype={'BF16':'<u2','F16':'<f2','F32':'<f4'}[entry['dtype']]
        a=np.memmap(path,dtype=dtype,mode='r',offset=offset+entry['data_offsets'][0],shape=tuple(entry['shape']))
        return a,entry['dtype']
    def fp32(self,name):
        a,dtype=self.tensor(name)
        return (a.astype('<u4')<<16).view('<f4') if dtype=='BF16' else a.astype(np.float32)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quant',required=True,help='Source all_weights directory (read-only)')
    parser.add_argument('--model',required=True,help='Original model directory (read-only)')
    parser.add_argument('--output',default=str(ROOT/'assets'))
    args=parser.parse_args()
    quant,model,output=Path(args.quant).resolve(),Path(args.model).resolve(),Path(args.output).resolve()
    if output==quant or quant in output.parents or output==model or model in output.parents:
        raise ValueError('Asset output must not overwrite a source project')
    if {'dlavm_simtool','MoE_Flow_Release','Qwen3.6-35B-A3B-Quant','qwen35_p023_native16_final_20261201'}.intersection(output.parts):
        raise ValueError('Refusing to write deployment assets into a legacy project')
    if (output/'manifest.json').exists():
        raise FileExistsError('Deployment assets already prepared; choose a new output directory')
    output.mkdir(parents=True,exist_ok=True)
    weights=output/'weights';weights.mkdir(exist_ok=True)
    config=json.loads((model/'config.json').read_text())['text_config']
    statefile=output/'PREPARATION.json'
    report={'created_by':'hanjunyi','status':'RUNNING','matrix_count':0,'packed_bytes':0}
    statefile.write_text(json.dumps(report,indent=2)+'\n')
    manifest={'created_by':'hanjunyi','schema':'qwen36-deploy-assets-v1','config':config,'weights':{},'norms':{}}
    for count,(name,chin,chout) in enumerate(matrices(config),1):
        base=source_base(quant,name);groups=(chin+127)//128
        qp=Path(str(base)+'.qweight.bin');sp=Path(str(base)+'.scales.bin')
        if qp.stat().st_size!=chin*chout*4 or sp.stat().st_size!=chout*groups*2:
            raise ValueError('Source shape mismatch: '+name)
        target=weights/(name+'.hbm.bin')
        q=np.memmap(qp,dtype='<i4',mode='r',shape=(chout,chin));s=np.memmap(sp,dtype='<f2',mode='r',shape=(chout,groups))
        # LM head processed in output-row tiles, avoiding a multi-GB temporary.
        tile=1024 if chout>16384 else chout
        per_port=((chout+31)//32)*( ((chin+127)//128*128)//2 +32*((chin+2047)//2048))
        tmp=target.with_suffix('.tmp')
        packed=np.memmap(tmp,dtype=np.uint8,mode='w+',shape=(32,per_port))
        cursor=0
        for start in range(0,chout,tile):
            part=pack_weight(q[start:start+tile],s[start:start+tile])
            packed[:,cursor:cursor+part.shape[1]]=part;cursor+=part.shape[1]
        if cursor!=per_port:raise ValueError('Packed size mismatch')
        packed.flush();del packed
        tmp.replace(target)
        manifest['weights'][name]={'path':'weights/'+target.name,'chin':chin,'chout':chout,'bytes_per_port':per_port}
        report['matrix_count']=count;report['packed_bytes']+=target.stat().st_size
        if count%768==0:
            statefile.write_text(json.dumps(report,indent=2)+'\n')
            print('prepared',count,'matrices',report['packed_bytes']//(1024*1024),'MiB',flush=True)
    norm_dir=output/'norms';norm_dir.mkdir(exist_ok=True)
    for layer,kind in enumerate(config['layer_types']):
        names=[(f'block{layer:02d}.input_layernorm',2048),(f'block{layer:02d}.post_attention_layernorm',2048)]
        names+=([(f'block{layer:02d}.linear_attn.norm',128)] if kind=='linear_attention' else
                [(f'block{layer:02d}.self_attn.q_norm',256),(f'block{layer:02d}.self_attn.k_norm',256)])
        for name,dim in names:
            a=np.fromfile(str(source_base(quant,name))+'.bin',dtype='<f2').reshape(-1,dim)
            if not np.array_equal(a,np.broadcast_to(a[0],a.shape)):raise ValueError('Norm repeats differ: '+name)
            target=norm_dir/(name+'.bin');a[0].tofile(target)
            manifest['norms'][name]='norms/'+target.name
    a=np.fromfile(quant/'model.norm.bin',dtype='<f2');a.tofile(norm_dir/'model.norm.bin')
    manifest['norms']['model.norm']='norms/model.norm.bin'
    original=Original(model)
    params={}
    for layer,kind in enumerate(config['layer_types']):
        if kind=='linear_attention':
            for suffix in ['A_log','dt_bias']:
                params[f'layer{layer}.{suffix}']=original.fp32(f'model.language_model.layers.{layer}.linear_attn.{suffix}')
    np.savez(output/'gdn_params.npz',**params)
    embedding,dtype=original.tensor('model.language_model.embed_tokens.weight')
    if dtype!='BF16':raise ValueError('Expected BF16 embedding source')
    embedding.tofile(output/'embed_tokens.bf16.bin')
    manifest['embedding']={'path':'embed_tokens.bf16.bin','dtype':'BF16','shape':list(embedding.shape)}
    tokenizer=output/'tokenizer';tokenizer.mkdir(exist_ok=True)
    for name in ['tokenizer.json','tokenizer_config.json','chat_template.jinja','vocab.json','merges.txt','config.json','generation_config.json','special_tokens_map.json']:
        source=model/name
        if source.exists():shutil.copy2(source,tokenizer/name)
    # Source license files are copied verbatim, with provenance in the manifest.
    for name in ['LICENSE']:
        if (model/name).exists():shutil.copy2(model/name,output/(name+'.model'))
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    report['status']='COMPLETED';statefile.write_text(json.dumps(report,indent=2)+'\n')
    print('Self-contained deployment assets:',output,flush=True)


if __name__=='__main__':main()
