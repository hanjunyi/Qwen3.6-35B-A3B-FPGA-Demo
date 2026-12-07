# Created by hanjunyi
"""C1 fused output gate/projection microtest; no assumption of full-C success."""
import argparse,ctypes as C,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.assets import Assets
from runtime.fpga import FPGA
from runtime.layout import pack_feature,unpack_feature,pack_weight,identity_bn
from runtime.c1_math import norm_ports
from tools.test_gdn_c1 import silu_table
from runtime.cpu_math import rms_norm,silu
from tools.test_fpga_mvm import metrics
from runtime.host_policy import bind_cpu


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);args=p.parse_args()
    output=Path(args.output)
    if output.exists():raise FileExistsError(output)
    bind_cpu();a=Assets();norm=a.norm('block00.linear_attn.norm',128)
    q,s=a.source('block00.linear_attn.out_proj',4096,2048)
    expanded=np.zeros((2048,16384),dtype=np.int8);scales=np.zeros((2048,128),dtype=np.float16)
    for h in range(32):
        expanded[:,h*512:h*512+128]=q[:,h*128:(h+1)*128]
        scales[:,h*4]=s[:,h]
    packed=pack_weight(expanded,scales)
    rng=np.random.default_rng(12);checks=[]
    with FPGA(wait_seconds=20) as board:
        board.upload(packed,0x08000000);board.upload(identity_bn(2048),0x0d100000)
        board.upload(norm_ports(norm),0x0d700000);board._dma(0,0x0d800000,data=silu_table())
        board.lib.q36_c1_fused_graph.argtypes=[C.c_void_p,C.POINTER(C.c_uint64),C.POINTER(C.c_uint64),C.c_uint64]
        board.lib.q36_c1_fused_graph.restype=C.c_int
        original=q.astype(np.float32)*np.repeat(s.astype(np.float32),128,axis=1)
        for magnitude in [.001,.1,1.]:
            y=rng.normal(0,magnitude,(32,128)).astype(np.float16);z=rng.normal(0,.3,(32,128)).astype(np.float16)
            var=np.mean(y.astype(np.float32)**2,axis=-1,keepdims=True)
            correction=np.sqrt(var/np.maximum(var+1e-6,1e-30))
            amp=float(2.**int(np.clip(np.floor(np.log2(8./float(np.max(np.abs(y))))),-8,20)))
            yp=np.zeros((32,512),dtype=np.float16);zp=np.zeros_like(yp);cp=np.zeros_like(yp)
            yp[:,:128]=y.astype(np.float32)*amp;zp[:,:128]=z;cp[:,:128]=correction
            board.upload(pack_feature(yp),0x0e400000);board.upload(pack_feature(zp),0x0e410000);board.upload(pack_feature(cp),0x0e430000)
            rc=board.lib.q36_c1_fused_graph(board.handle,(C.c_uint64*3)(0x0e400000,0x0e410000,0x0e430000),
                (C.c_uint64*4)(0x0d700000,0x0d800000,0x08000000,0x0d100000),0x0e440000)
            if rc:raise RuntimeError(board.lib.q36_error().decode())
            result=unpack_feature(board.read_ports(0x0e440000,128,'<f2'),2048)[0].astype(np.float32)
            u=(rms_norm(y,norm,zero_centered=False)*silu(z)).astype(np.float16).astype(np.float32).ravel()
            expected=(original@u).astype(np.float16).astype(np.float32)
            check=metrics(result,expected);check.update(scale=magnitude,passed=check['relative_l2']<.05)
            checks.append(check);print(json.dumps(check),flush=True)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps({'created_by':'hanjunyi','checks':checks,'status':'PASS' if all(c['passed'] for c in checks) else 'FAIL'},indent=2)+'\n')

if __name__=='__main__':main()
