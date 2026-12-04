# Created by hanjunyi
"""Serialized xdma0 device access with aligned direct DMA and generated kernels."""
import ctypes as C
import fcntl
import os
from pathlib import Path
import time
import numpy as np
from runtime.layout import PORTS, PORT_STRIDE, pack_feature, unpack_feature, identity_bn

ROOT = Path(__file__).resolve().parents[1]


class FPGA:
    def __init__(self, timeout_ms=10000):
        self.handle = None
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
            try:
                self.lockfd = os.open('/tmp/moe_flow_xdma0.lock', os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
            except FileNotFoundError:
                self.lockfd = os.open('/tmp/moe_flow_xdma0.lock', os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW, 0o666)
            # Linux flock does not require a writable FD. Do not chmod another user's lock.
            fcntl.flock(self.lockfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._check_foreign_owner()
            self.handle = self.lib.q36_open(b'/dev/xdma0_user', timeout_ms)
            if not self.handle:
                raise RuntimeError(self.lib.q36_error().decode())
            self.h2c = os.open('/dev/xdma0_h2c_0', os.O_RDWR | os.O_CLOEXEC)
            self.fds.append(self.h2c)
            self.c2h = os.open('/dev/xdma0_c2h_0', os.O_RDWR | os.O_CLOEXEC)
            self.fds.append(self.c2h)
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
            self.stats['dma_s'] += time.perf_counter() - tick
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

    def run_graph(self, name, x, parameter_addresses):
        if self.poisoned or not self.handle:
            raise RuntimeError('FPGA session is closed or failed')
        index, graph = self.graphs[name]
        if len(parameter_addresses) != len(graph['parameters']):
            raise ValueError('Graph parameter binding count mismatch')
        input_address = graph['inputs'][0]['address']
        self.upload(pack_feature(x), input_address)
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
        self.upload(pack_feature(x), input_addr)
        if load_bn:
            self.upload(identity_bn(chout, bn_multiplier), bn_addr)
        # Clear output to expose omitted writes, not stale previous results.
        bytes_out = ((chout + 511) // 512) * 32
        self.upload(np.zeros((PORTS, bytes_out), dtype=np.uint8), output_addr)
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
