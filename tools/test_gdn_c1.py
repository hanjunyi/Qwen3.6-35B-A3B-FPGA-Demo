# Created by hanjunyi
"""C1 kernel accuracy on projected head outputs; finite wait, no FPGA interference."""
import argparse,ctypes as C,json,sys,time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.assets import Assets
from runtime.fpga import FPGA
from runtime.layout import pack_feature,unpack_feature,identity_bn
from runtime.cpu_math import rms_norm,silu
from runtime.host_policy import bind_cpu
from tools.test_fpga_mvm import metrics


def norm_ports(weight):
    # LN uses bias low16, gain high16; original direct-weight vector padded to256.
    gains=np.zeros(512,dtype='<f2');gains[:128]=weight
    words=(gains.view('<u2').astype('<u4')<<16).reshape(2,32,8).transpose(1,0,2).reshape(32,16)
    return np.ascontiguousarray(words)


def silu_table():
    wt=[0x0000,0x94e9,0xa42a,0xaa55,0xadf1,0xa7ce,0x2d4c,0x3375,0x365f,0x38bc,0x3a56,0x3bbf,0x3c5b,0x3c22,0x3c04,0x3c00]
    bias=[0x0000,0xa2a9,0xaf46,0xb459,0xb6c3,0xb517,0xb1e1,0xac88,0x9ffa,0x9ceb,0xad67,0xb387,0xb69e,0xb27d,0xa847,0x0000]
    regions=[0xca00,0xc6ae,0xc4c3,0xc2f3,0xbeb4,0xbcbf,0xba02,0xb61b,0xa3e7,0x365c,0x3ad7,0x3de8,0x438d,0x45b0,0x4900,0x0000]
    table=np.zeros(128,dtype=np.uint8);table[:96]=np.array(wt+bias+regions,dtype='<u2').view(np.uint8)
    return table


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);args=p.parse_args()
    output=Path(args.output)
    if output.exists():raise FileExistsError(output)
    bind_cpu();assets=Assets();norm=assets.norm('block00.linear_attn.norm',128);rng=np.random.default_rng(5);checks=[]
    try:
        with FPGA(wait_seconds=20) as board:
            board.lib.q36_c1_graph.argtypes=[C.c_void_p,C.POINTER(C.c_uint64),C.POINTER(C.c_uint64),C.c_uint64]
            board.lib.q36_c1_graph.restype=C.c_int
            board.upload(norm_ports(norm),0x0d700000);board._dma(0,0x0d800000,data=silu_table())
            for scale in [.001,.1,1.]:
                y=rng.normal(0,scale,(32,128)).astype(np.float16);z=rng.normal(0,.3,(32,128)).astype(np.float16)
                yp=np.zeros((32,512),dtype=np.float16);zp=np.zeros_like(yp)
                # Large power-of-two input scaling makes the device's fixed
                # epsilon negligible. CPU correction restores the exact model
                # epsilon; this is an explicit hybrid boundary, not pure NPU.
                amp=1024.0
                yp[:,:128]=y.astype(np.float32)*amp;zp[:,:128]=z
                board.upload(pack_feature(yp),0x0e400000);board.upload(pack_feature(zp),0x0e410000)
                rc=board.lib.q36_c1_graph(board.handle,(C.c_uint64*2)(0x0e400000,0x0e410000),
                    (C.c_uint64*2)(0x0d700000,0x0d800000),0x0e420000)
                if rc:raise RuntimeError(board.lib.q36_error().decode())
                result=unpack_feature(board.read_ports(0x0e420000,1024,'<f2'),512,32)[:,:128].astype(np.float32)
                variance=np.mean(y.astype(np.float32)**2,axis=-1,keepdims=True)
                correction=np.sqrt(variance/np.maximum(variance+1e-6,1e-30))
                result*=correction
                expected=rms_norm(y,norm,zero_centered=False)*silu(z)
                m=metrics(result.ravel(),expected.ravel());m['input_scale']=scale;m['pass']=m['relative_l2']<.03
                checks.append(m);print(json.dumps(m),flush=True)
    except BaseException as exc:
        output.parent.mkdir(parents=True,exist_ok=True)
        output.write_text(json.dumps({'created_by':'hanjunyi','status':'NOT_COMPLETED','error':str(exc),'checks':checks},indent=2)+'\n')
        raise
    report={'created_by':'hanjunyi','status':'PASS' if all(c['pass'] for c in checks) else 'FAIL',
            'checks':checks,'scope':'C1gatednormonly; not full schemeC'}
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(report,indent=2)+'\n')
    if report['status']!='PASS':raise SystemExit(1)

if __name__=='__main__':main()
