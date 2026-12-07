# Created by hanjunyi
"""Host-only GDN throughput; not end-to-end token speed."""
from pathlib import Path
import sys,time,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.cpu_math import GDN
from runtime.cpp_math import NativeGDN
from runtime.assets import Assets
from runtime.host_policy import bind_cpu


def main():
    bind_cpu();assets=Assets();ref=assets.gdn(0)
    rng=np.random.default_rng(2);inputs=[(rng.normal(0,.2,8192).astype(np.float16),
        rng.normal(0,.2,4096).astype(np.float16),rng.normal(0,.1,32).astype(np.float16),
        rng.normal(0,.1,32).astype(np.float16)) for _ in range(100)]
    results={}
    for name,kernel in [('numpy',ref),('cpp',NativeGDN(ref.conv,np.log(ref.rate),ref.dt,ref.norm))]:
        tick=time.perf_counter()
        for x in inputs:kernel.step(*x)
        seconds=time.perf_counter()-tick;results[name]={'seconds':seconds,'ms_per_gdn_layer_token':seconds*10}
        if hasattr(kernel,'close'):kernel.close()
    out=Path(__file__).resolve().parents[1]/'evidence/cpp_gdn_benchmark_v1.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps({'created_by':'hanjunyi','scope':'CPU14 host-only100GDNsteps','results':results},indent=2)+'\n')
    print(json.dumps(results))

if __name__=='__main__':main()
