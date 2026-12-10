# Created by hanjunyi
"""Serialized xdma0 device access with aligned direct DMA and generated kernels."""
import ctypes as C
import os
from pathlib import Path
import time
import numpy as np
from runtime.layout import PORTS, PORT_STRIDE, pack_feature, unpack_feature, identity_bn
from runtime.fpga_lock import acquire_fpga_lock

ROOT = Path(__file__).resolve().parents[1]


class FPGA:
    def __init__(self, timeout_ms=10000, native_io=True, debug_clear=False, wait_seconds=0):
        self.native_io=native_io;self.debug_clear=debug_clear;self.io_handle=None
        self.handle = None
        self.control_device = None
        self.fds = []
        self.lockfd = -1
        self.poisoned = False
        self.stats = {'dma_calls': 0, 'dma_bytes': 0, 'dma_s': 0., 'mvm_s': 0., 'mvms': 0,
                      'buffer_allocations': 0, 'direct_uploads': 0}
        self.dma_buffers = {}
        self.lib = C.CDLL(str(ROOT / 'build/fpga_hal.so'))
        self.lib.q36_open.argtypes = [C.c_char_p, C.c_uint64]
        self.lib.q36_open.restype = C.c_void_p
        self.lib.q36_close.argtypes = [C.c_void_p]
        self.lib.q36_error.restype = C.c_char_p
        self.lib.q36_graph.argtypes = [C.c_void_p, C.c_int, C.POINTER(C.c_uint64), C.c_uint64, C.POINTER(C.c_uint64)]
        self.lib.q36_graph.restype = C.c_int
        self.lib.q36_io_open.restype=C.c_void_p
        self.lib.q36_io_close.argtypes=[C.c_void_p]
        self.lib.q36_io_stats.argtypes=[C.c_void_p,C.POINTER(C.c_uint64),C.POINTER(C.c_double)]
        self.lib.q36_io_breakdown.argtypes=[C.c_void_p,C.POINTER(C.c_uint64),C.POINTER(C.c_double)]
        self.lib.q36_io_breakdown.restype=None
        self.lib.q36_kn_stats.argtypes=[C.c_void_p,C.POINTER(C.c_uint64)]
        self.lib.q36_kn_stats.restype=None
        self.lib.q36_kn_set_witness.argtypes=[C.c_void_p,C.c_int]
        self.lib.q36_kn_set_witness.restype=C.c_int
        self.lib.q36_set_csb_burst.argtypes=[C.c_int]
        self.lib.q36_set_csb_burst.restype=C.c_int
        self.lib.q36_set_mvm_burst.argtypes=[C.c_int]
        self.lib.q36_set_mvm_burst.restype=C.c_int
        self.lib.q36_csr_stats.argtypes=[C.POINTER(C.c_uint64)]
        self.lib.q36_csr_stats.restype=None
        self.lib.q36_set_zero_narrow.argtypes=[C.c_void_p,C.c_int]
        self.lib.q36_set_zero_narrow.restype=C.c_int
        self.lib.q36_zero_stats.argtypes=[C.c_void_p,C.POINTER(C.c_uint64)]
        self.lib.q36_zero_stats.restype=None
        self.lib.q36_km_f2w_probe.argtypes=[C.c_void_p,C.c_void_p,C.c_uint64,C.c_uint64,C.c_int]
        self.lib.q36_km_f2w_probe.restype=C.c_int
        self.lib.q36_graph_io.argtypes=[C.c_void_p,C.c_void_p,C.c_int,C.POINTER(C.c_uint64),
            C.POINTER(C.c_float),C.c_int,C.c_uint64,C.POINTER(C.c_uint64),C.POINTER(C.c_int),
            C.c_int,C.POINTER(C.c_float),C.c_int]
        self.lib.q36_graph_io.restype=C.c_int
        self.lib.q36_lm_native.argtypes=[C.c_void_p,C.c_void_p,C.POINTER(C.c_float),C.c_uint64,C.c_uint64,
            C.c_uint64,C.c_uint64,C.POINTER(C.c_int),C.POINTER(C.c_float)]
        self.lib.q36_lm_native.restype=C.c_int
        self.lib.q36_mtp_head_rows.argtypes=[C.c_void_p,C.c_void_p,C.POINTER(C.c_float),C.c_int,
            C.c_uint64,C.c_uint64,C.POINTER(C.c_int)]
        self.lib.q36_mtp_head_rows.restype=C.c_int
        self.lib.q36_mtp_norm_rows.argtypes=[C.c_void_p,C.c_void_p,C.POINTER(C.c_float),C.c_int,
            C.c_uint64,C.POINTER(C.c_float)]
        self.lib.q36_mtp_norm_rows.restype=C.c_int
        self.lib.q36_expert_native.argtypes=[C.c_void_p,C.c_void_p,C.POINTER(C.c_float),C.POINTER(C.c_uint64),
            C.c_uint64,C.c_uint64,C.POINTER(C.c_float)]
        self.lib.q36_expert_native.restype=C.c_int
        for name in ('q36_moe_gate_up_batch','q36_moe_down_batch'):
            fn=getattr(self.lib,name)
            fn.restype=C.c_int
        self.lib.q36_moe_gate_up_batch.argtypes=[C.c_void_p,C.c_void_p,C.POINTER(C.c_float),
            C.POINTER(C.c_uint64),C.c_int,C.c_int,C.c_int,C.POINTER(C.c_float)]
        self.lib.q36_moe_down_batch.argtypes=[C.c_void_p,C.c_void_p,C.POINTER(C.c_float),
            C.POINTER(C.c_uint64),C.c_int,C.c_int,C.POINTER(C.c_float)]
        self.lib.q36_moe_down_sum.argtypes=[C.c_void_p,C.c_void_p,C.POINTER(C.c_float),
            C.POINTER(C.c_uint64),C.c_int,C.POINTER(C.c_float)]
        self.lib.q36_moe_down_sum.restype=C.c_int
        self.lib.q36_c1_fused_io.argtypes=[C.c_void_p,C.c_void_p,C.POINTER(C.c_float),C.POINTER(C.c_float),
            C.POINTER(C.c_float),C.POINTER(C.c_uint64),C.POINTER(C.c_float)]
        self.lib.q36_c1_fused_io.restype=C.c_int
        import json
        self.manifest = json.loads((ROOT / 'generated/model_manifest.json').read_text())
        self.graphs = {g['name']: (i, g) for i, g in enumerate(self.manifest['subgraphs'])}
        self.lib.q36_launches.argtypes = [C.c_void_p]
        self.lib.q36_launches.restype = C.c_uint64
        self.c = C.CDLL(None, use_errno=True)
        self.c.posix_memalign.argtypes = [C.POINTER(C.c_void_p), C.c_size_t, C.c_size_t]
        self.c.free.argtypes = [C.c_void_p]
        for name in ('pread', 'pwrite'):
            f = getattr(self.c, name)
            f.argtypes = [C.c_int, C.c_void_p, C.c_size_t, C.c_int64]
            f.restype = C.c_ssize_t
        try:
            self.lockfd = acquire_fpga_lock(wait_seconds)
            self._check_foreign_owner()
            # CSR BAR mapping was validated only for /dev/xdma0_user. Other
            # driver nodes (control/bypass) have different semantics; never
            # silently substitute them or touch system configuration.
            if not Path('/dev/xdma0_user').exists():
                raise RuntimeError('XDMA CSR device /dev/xdma0_user is unavailable; '
                                   'the driver node layout changed. Wait for the validated '
                                   'device to be restored; do not create or remap nodes.')
            self.control_device = '/dev/xdma0_user'
            self.handle = self.lib.q36_open(b'/dev/xdma0_user', timeout_ms)
            if not self.handle:
                raise RuntimeError(self.lib.q36_error().decode())
            self.h2c = os.open('/dev/xdma0_h2c_0', os.O_RDWR | os.O_CLOEXEC)
            self.fds.append(self.h2c)
            self.c2h = os.open('/dev/xdma0_c2h_0', os.O_RDWR | os.O_CLOEXEC)
            self.fds.append(self.c2h)
            if self.native_io:
                self.io_handle=self.lib.q36_io_open()
                if not self.io_handle:raise RuntimeError(self.lib.q36_error().decode())
        except BaseException:
            self.close()
            raise

    def _check_foreign_owner(self):
        for process in Path('/proc').iterdir():
            if not process.name.isdigit() or int(process.name) == os.getpid():
                continue
            try:
                for fd in (process / 'fd').iterdir():
                    try:
                        if os.readlink(fd).startswith('/dev/xdma0_'):
                            raise RuntimeError(f'FPGA already opened by PID {process.name}')
                    except (FileNotFoundError, PermissionError):
                        pass
            except (FileNotFoundError, PermissionError):
                pass

    def close(self):
        if self.io_handle:
            self.lib.q36_io_close(self.io_handle);self.io_handle=None
        if self.handle:
            self.lib.q36_close(self.handle)
            self.handle = None
        for ptr, capacity in self.dma_buffers.values():
            self.c.free(ptr)
        self.dma_buffers.clear()
        for fd in self.fds:
            os.close(fd)
        self.fds = []
        if self.lockfd >= 0:
            os.close(self.lockfd)
            self.lockfd = -1

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _dma(self, port, local, data=None, size=None):
        if self.poisoned or not self.handle:
            raise RuntimeError('FPGA session is closed or failed')
        if data is not None:
            a = np.ascontiguousarray(data)
            size = a.nbytes
        if not 0 <= port < PORTS or size is None or size <= 0 or local < 0 or local + size > PORT_STRIDE:
            raise ValueError('DMA outside per-port 256MiB window')
        address = port * PORT_STRIDE + local
        shift = address & 4095
        key = (port, data is not None)
        if key not in self.dma_buffers or self.dma_buffers[key][1] < size + 4096:
            if key in self.dma_buffers:
                self.c.free(self.dma_buffers[key][0])
            ptr = C.c_void_p()
            rc = self.c.posix_memalign(C.byref(ptr), 4096, size + 4096)
            if rc:
                raise OSError(rc, 'DMA allocation failed')
            self.dma_buffers[key] = (ptr, size + 4096)
            self.stats['buffer_allocations'] += 1
        ptr = self.dma_buffers[key][0]
        start = time.perf_counter()
        try:
            aligned = C.c_void_p(ptr.value + shift)
            if data is not None:
                C.memmove(aligned, a.ctypes.data, size)
                count = self.c.pwrite(self.h2c, aligned, size, address)
            else:
                count = self.c.pread(self.c2h, aligned, size, address)
            if count != size:
                self.poisoned = True
                raise OSError(C.get_errno(), f'DMA short/failure: port={port} address={local:#x} {count}/{size}')
            self.stats['dma_calls'] += 1
            self.stats['dma_bytes'] += size
            return None if data is not None else C.string_at(aligned, size)
        finally:
            self.stats['dma_s'] += time.perf_counter() - start

    def upload_aligned(self, ports, local):
        """Direct H2C from expert store's reusable aligned preadv destinations."""
        if self.poisoned or not self.handle:
            raise RuntimeError('FPGA session failed')
        for port in range(PORTS):
            data = ports[port]
            address = port * PORT_STRIDE + local
            if not data.flags.c_contiguous or data.ctypes.data % 4096 != address % 4096:
                raise ValueError('Direct DMA buffer alignment mismatch')
            if local < 0 or local + data.nbytes > PORT_STRIDE:
                raise ValueError('Direct DMA exceeds HBM')
            tick = time.perf_counter()
            got = self.c.pwrite(self.h2c, C.c_void_p(data.ctypes.data), data.nbytes, address)
            elapsed = time.perf_counter() - tick
            self.stats['dma_s'] += elapsed
            self.stats['expert_upload_s'] = self.stats.get('expert_upload_s',0.) + elapsed
            self.stats['expert_upload_calls'] = self.stats.get('expert_upload_calls',0) + 1
            self.stats['expert_upload_bytes'] = self.stats.get('expert_upload_bytes',0) + data.nbytes
            if got != data.nbytes:
                self.poisoned = True
                raise IOError('Expert direct DMA short transfer')
            self.stats['dma_calls'] += 1
            self.stats['dma_bytes'] += data.nbytes
            self.stats['direct_uploads'] += 1

    def upload(self, ports, local):
        if len(ports) != PORTS:
            raise ValueError('Expected 32 ports')
        for p in range(PORTS):
            self._dma(p, local, data=ports[p])

    def read_ports(self, local, bytes_per_port, dtype=np.uint8):
        return np.stack([np.frombuffer(self._dma(p, local, size=bytes_per_port), dtype=dtype)
                         for p in range(PORTS)])

    def _native_graph(self,index,x,parameter_addresses,input_address,outputs,channels):
        x=np.ascontiguousarray(x,dtype=np.float32)
        result=np.empty(sum(channels),dtype=np.float32)
        count=(C.c_uint64*2)();seconds=(C.c_double*2)()
        self.lib.q36_io_stats(self.io_handle,count,seconds)
        before=(count[0],count[1],seconds[0],seconds[1])
        rc=self.lib.q36_graph_io(self.handle,self.io_handle,index,
            (C.c_uint64*len(parameter_addresses))(*parameter_addresses),x.ctypes.data_as(C.POINTER(C.c_float)),
            x.size,input_address,(C.c_uint64*len(outputs))(*outputs),(C.c_int*len(channels))(*channels),
            len(channels),result.ctypes.data_as(C.POINTER(C.c_float)),int(self.debug_clear))
        self.lib.q36_io_stats(self.io_handle,count,seconds)
        for key,value in [('dma_calls',count[0]-before[0]),('dma_bytes',count[1]-before[1]),
                          ('dma_s',seconds[0]-before[2]),('mvm_s',seconds[1]-before[3])]:self.stats[key]+=value
        self.stats['native_graph_calls']=self.stats.get('native_graph_calls',0)+1
        if rc or not np.isfinite(result).all():
            self.poisoned=True;raise RuntimeError(self.lib.q36_error().decode() if rc else 'Nonfinite native graph')
        self.stats['mvms']+=len(channels)
        return list(np.split(result,np.cumsum(channels)[:-1]))

    def _record_native(self,execute):
        if self.poisoned or not self.io_handle:raise RuntimeError('Native FPGA session unavailable')
        counts=(C.c_uint64*2)();times=(C.c_double*2)()
        self.lib.q36_io_stats(self.io_handle,counts,times);before=list(counts)+list(times)
        rc=execute()
        self.lib.q36_io_stats(self.io_handle,counts,times)
        for k,v in [('dma_calls',counts[0]-before[0]),('dma_bytes',counts[1]-before[1]),
                    ('dma_s',times[0]-before[2]),('mvm_s',times[1]-before[3])]:self.stats[k]+=v
        if rc:self.poisoned=True;raise RuntimeError(self.lib.q36_error().decode())

    def io_breakdown(self):
        """DMA time split by source; expert uploads are timed in Python (pwrite)."""
        if not self.io_handle:return {}
        counts=(C.c_uint64*8)();seconds=(C.c_double*4)()
        self.lib.q36_io_breakdown(self.io_handle,counts,seconds)
        names=('other','feature_upload','result_read','scratch')
        out={name:{'calls':int(counts[2*i]),'bytes':int(counts[2*i+1]),'seconds':float(seconds[i])}
             for i,name in enumerate(names)}
        out['expert_upload']={'calls':self.stats.get('expert_upload_calls',0),
                             'bytes':self.stats.get('expert_upload_bytes',0),
                             'seconds':self.stats.get('expert_upload_s',0.)}
        out['total_dma_seconds']=self.stats.get('dma_s',0.)
        return out
    def kn_stats(self):
        if not self.io_handle:return {}
        values=(C.c_uint64*8)()
        self.lib.q36_kn_stats(self.io_handle,values)
        keys=('cold_generation','cold_calls','warm_calls','k_bytes','k_beats',
              'witness_failures','witness_windows','witness_failed_windows')
        return dict(zip(keys,map(int,values)))

    def set_kn_witness(self,enabled):
        if not self.io_handle:return
        rc=self.lib.q36_kn_set_witness(self.io_handle,int(enabled))
        if rc:self.poisoned=True;raise RuntimeError(self.lib.q36_error().decode())

    def set_csb_burst(self,enabled):
        """Diagnostic A/B: coalesced F2W CSR writes vs exact 16x CSB_Write expansion."""
        rc=self.lib.q36_set_csb_burst(int(enabled))
        if rc:
            self.poisoned=True
            raise RuntimeError(self.lib.q36_error().decode())

    def csr_stats(self):
        values=(C.c_uint64*4)()
        self.lib.q36_csr_stats(values)
        return {'coalesced_burst_calls':int(values[0]),'expanded_burst_calls':int(values[1]),
                'mvm_burst_calls':int(values[2]),'mvm_burst_expanded_calls':int(values[3])}

    def set_mvm_burst(self,enabled):
        """Diagnostic A/B: coalesced MVM CSR writes vs exact 33x CSB_Write expansion."""
        rc=self.lib.q36_set_mvm_burst(int(enabled))
        if rc:
            self.poisoned=True
            raise RuntimeError(self.lib.q36_error().decode())

    def zero_padding_stats(self):
        if not self.io_handle:return {}
        values=(C.c_uint64*7)()
        self.lib.q36_zero_stats(self.io_handle,values)
        keys=('cold_inits','skipped_writes','skipped_reads','witness_failures','ready_windows','windows','narrow_read_skips')
        return dict(zip(keys,map(int,values)))

    def set_zero_narrow(self,enabled):
        """Diagnostic A/B: session zero padding + narrow ports vs original 32-port form."""
        if not self.io_handle:return
        rc=self.lib.q36_set_zero_narrow(self.io_handle,int(enabled))
        if rc:
            self.poisoned=True
            raise RuntimeError(self.lib.q36_error().decode())

    def set_csb_burst(self,enabled):
        """Diagnostic A/B: coalesced F2W CSR writes vs exact 16x CSB_Write expansion."""
        rc=self.lib.q36_set_csb_burst(int(enabled))
        if rc:
            self.poisoned=True
            raise RuntimeError(self.lib.q36_error().decode())

    def csr_stats(self):
        values=(C.c_uint64*4)()
        self.lib.q36_csr_stats(values)
        return {'coalesced_burst_calls':int(values[0]),'expanded_burst_calls':int(values[1]),
                'mvm_burst_calls':int(values[2]),'mvm_burst_expanded_calls':int(values[3])}

    def set_mvm_burst(self,enabled):
        """Diagnostic A/B: coalesced MVM CSR writes vs exact 33x CSB_Write expansion."""
        rc=self.lib.q36_set_mvm_burst(int(enabled))
        if rc:
            self.poisoned=True
            raise RuntimeError(self.lib.q36_error().decode())

    def lm_head(self,x,weight,bn,read_logits=False):
        x=np.ascontiguousarray(x,dtype=np.float32);token=C.c_int()
        logits=np.empty(248320,dtype=np.float32) if read_logits else None
        pointer=logits.ctypes.data_as(C.POINTER(C.c_float)) if logits is not None else None
        self._record_native(lambda:self.lib.q36_lm_native(self.handle,self.io_handle,
            x.ctypes.data_as(C.POINTER(C.c_float)),weight,bn,0x0e000000,0x0e100000,C.byref(token),pointer))
        if not 0<=token.value<248320:self.poisoned=True;raise ValueError('Hardware argmax outside vocabulary')
        self.stats['mvms']+=243
        self.stats['hardware_argmax_calls']=self.stats.get('hardware_argmax_calls',0)+1
        return token.value,logits

    def moe_gate_up_batch(self,inputs,parameters,common_input=False):
        inputs=np.ascontiguousarray(inputs,dtype=np.float32)
        parameters=np.ascontiguousarray(parameters,dtype=np.uint64).reshape(-1,4)
        count=len(parameters)
        if not self.native_io or not 1<=count<=128:raise ValueError('Invalid native MoE batch')
        if inputs.size!=(2048 if common_input else count*2048):raise ValueError('MoE input shape mismatch')
        result=np.empty((count,2,512),dtype=np.float32)
        self._record_native(lambda:self.lib.q36_moe_gate_up_batch(self.handle,self.io_handle,
            inputs.ctypes.data_as(C.POINTER(C.c_float)),parameters.ctypes.data_as(C.POINTER(C.c_uint64)),
            count,int(common_input),int(self.debug_clear),result.ctypes.data_as(C.POINTER(C.c_float))))
        self.stats['mvms']+=2*count
        self.stats['moe_batch_calls']=self.stats.get('moe_batch_calls',0)+1
        if not np.isfinite(result).all():self.poisoned=True;raise ValueError('Nonfinite MoE gate/up')
        return result

    def moe_down_batch(self,products,parameters):
        products=np.ascontiguousarray(products,dtype=np.float32).reshape(-1,512)
        parameters=np.ascontiguousarray(parameters,dtype=np.uint64).reshape(-1,2)
        count=len(parameters)
        if not self.native_io or not 1<=count<=128 or len(products)!=count:raise ValueError('Invalid MoE down batch')
        result=np.empty((count,2048),dtype=np.float32)
        self._record_native(lambda:self.lib.q36_moe_down_batch(self.handle,self.io_handle,
            products.ctypes.data_as(C.POINTER(C.c_float)),parameters.ctypes.data_as(C.POINTER(C.c_uint64)),
            count,int(self.debug_clear),result.ctypes.data_as(C.POINTER(C.c_float))))
        self.stats['mvms']+=count
        self.stats['moe_batch_calls']=self.stats.get('moe_batch_calls',0)+1
        if not np.isfinite(result).all():self.poisoned=True;raise ValueError('Nonfinite MoE down')
        return result

    def moe_down_sum(self,products,parameters):
        products=np.ascontiguousarray(products,dtype=np.float32).reshape(9,512)
        parameters=np.ascontiguousarray(parameters,dtype=np.uint64).reshape(9,2)
        result=np.empty((2,2048),dtype=np.float32)
        self._record_native(lambda:self.lib.q36_moe_down_sum(self.handle,self.io_handle,
            products.ctypes.data_as(C.POINTER(C.c_float)),parameters.ctypes.data_as(C.POINTER(C.c_uint64)),
            int(self.debug_clear),result.ctypes.data_as(C.POINTER(C.c_float))))
        self.stats['mvms']+=9
        self.stats['moe_device_adds']=self.stats.get('moe_device_adds',0)+7
        if not np.isfinite(result).all():self.poisoned=True;raise ValueError('Nonfinite device MoE sum')
        return result

    def mtp_norm_rows(self,hidden,norm):
        hidden=np.ascontiguousarray(hidden,dtype=np.float32).reshape(-1,2048)
        if not self.native_io or not 1<=len(hidden)<=9:raise ValueError('Invalid multirow norm')
        result=np.empty_like(hidden)
        self._record_native(lambda:self.lib.q36_mtp_norm_rows(self.handle,self.io_handle,
            hidden.ctypes.data_as(C.POINTER(C.c_float)),len(hidden),norm,result.ctypes.data_as(C.POINTER(C.c_float))))
        if not np.isfinite(result).all():self.poisoned=True;raise ValueError('Nonfinite multirow norm')
        return result

    def mtp_head_rows(self,hidden,weight,bn):
        hidden=np.ascontiguousarray(hidden,dtype=np.float32).reshape(-1,2048)
        if not self.native_io or not 1<=len(hidden)<=9 or not np.isfinite(hidden).all():
            raise ValueError('Invalid multi-row MTP hidden')
        ids=np.empty(len(hidden),dtype=np.int32)
        self._record_native(lambda:self.lib.q36_mtp_head_rows(self.handle,self.io_handle,
            hidden.ctypes.data_as(C.POINTER(C.c_float)),len(hidden),weight,bn,
            ids.ctypes.data_as(C.POINTER(C.c_int))))
        self.stats['mtp_head_row_calls']=self.stats.get('mtp_head_row_calls',0)+1
        self.stats['mvms']+=243
        return ids.tolist()

    def expert_fused(self,x,parameters):
        x=np.ascontiguousarray(x,dtype=np.float32);result=np.empty(2048,dtype=np.float32)
        self._record_native(lambda:self.lib.q36_expert_native(self.handle,self.io_handle,
            x.ctypes.data_as(C.POINTER(C.c_float)),(C.c_uint64*len(parameters))(*parameters),
            0x0e200000,0x0e300000,result.ctypes.data_as(C.POINTER(C.c_float))))
        if not np.isfinite(result).all():self.poisoned=True;raise ValueError('Nonfinite fused expert')
        self.stats['mvms']+=3
        self.stats['fused_expert_calls']=self.stats.get('fused_expert_calls',0)+1
        return result

    def c1_fused(self,y,z,correction,parameters):
        arrays=[np.ascontiguousarray(x,dtype=np.float32).reshape(32,512) for x in (y,z,correction)]
        result=np.empty(2048,dtype=np.float32)
        self._record_native(lambda:self.lib.q36_c1_fused_io(self.handle,self.io_handle,
            *(a.ctypes.data_as(C.POINTER(C.c_float)) for a in arrays),
            (C.c_uint64*len(parameters))(*parameters),result.ctypes.data_as(C.POINTER(C.c_float))))
        self.stats['c1_fused_calls']=self.stats.get('c1_fused_calls',0)+1
        if not np.isfinite(result).all():self.poisoned=True;raise ValueError('Nonfinite C1 fused output')
        return result

    def run_graph(self, name, x, parameter_addresses):
        if self.poisoned or not self.handle:
            raise RuntimeError('FPGA session is closed or failed')
        index, graph = self.graphs[name]
        if len(parameter_addresses) != len(graph['parameters']):
            raise ValueError('Graph parameter binding count mismatch')
        input_address = graph['inputs'][0]['address']
        if self.native_io:
            return self._native_graph(index,x,parameter_addresses,input_address,
                [o['address'] for o in graph['outputs']],[o['shape'][-1] for o in graph['outputs']])
        self.upload(pack_feature(x), input_address)
        if self.debug_clear:
            for output in graph['outputs']:
                self.upload(np.zeros((PORTS, output['bytes_per_port']), dtype=np.uint8), output['address'])
        parameters = (C.c_uint64 * len(parameter_addresses))(*parameter_addresses)
        outputs = (C.c_uint64 * len(graph['outputs']))(*(o['address'] for o in graph['outputs']))
        tick = time.perf_counter()
        rc = self.lib.q36_graph(self.handle, index, parameters, input_address, outputs)
        self.stats['mvm_s'] += time.perf_counter() - tick
        if rc:
            self.poisoned = True
            raise RuntimeError(self.lib.q36_error().decode())
        self.stats['mvms'] += len(graph['outputs'])
        results = []
        for output in graph['outputs']:
            data = self.read_ports(output['address'], output['bytes_per_port'], '<f2')
            value = unpack_feature(data, output['shape'][-1])[0].astype(np.float32)
            if not np.isfinite(value).all():
                self.poisoned = True
                raise RuntimeError('Nonfinite backend subgraph result')
            results.append(value)
        return results

    def mvm(self, x, chin, chout, weight_addr, input_addr=0x0e000000,
            output_addr=0x0e100000, bn_addr=0x0e200000, bn_multiplier=1., load_bn=True):
        if self.poisoned:
            raise RuntimeError('FPGA session failed; do not continue after timeout')
        x = np.asarray(x).reshape(chin)
        if self.native_io:
            if load_bn:self.upload(identity_bn(chout,bn_multiplier),bn_addr)
            index,graph=self.graphs[f'qwen36_linear_{chin}_{chout}']
            return self._native_graph(index,x,[weight_addr,bn_addr],input_addr,[output_addr],[chout])[0]
        self.upload(pack_feature(x), input_addr)
        if load_bn:
            self.upload(identity_bn(chout, bn_multiplier), bn_addr)
        # Clear output to expose omitted writes, not stale previous results.
        bytes_out = ((chout + 511) // 512) * 32
        if self.debug_clear:self.upload(np.zeros((PORTS, bytes_out), dtype=np.uint8), output_addr)
        start = time.perf_counter()
        index, graph = self.graphs[f'qwen36_linear_{chin}_{chout}']
        parameters = (C.c_uint64 * 2)(weight_addr, bn_addr)
        outputs = (C.c_uint64 * 1)(output_addr)
        rc = self.lib.q36_graph(self.handle, index, parameters, input_addr, outputs)
        self.stats['mvm_s'] += time.perf_counter() - start
        if rc:
            self.poisoned = True
            raise RuntimeError(self.lib.q36_error().decode())
        self.stats['mvms'] += 1
        result = unpack_feature(self.read_ports(output_addr, bytes_out, '<f2'), chout)[0].astype(np.float32)
        if not np.isfinite(result).all():
            self.poisoned = True
            raise RuntimeError('FPGA MVM returned nonfinite output')
        return result
