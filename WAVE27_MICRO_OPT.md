<!-- Created by hanjunyi -->
# Wave 27: same-precision C++ GDN micro-optimization (and a rejected parallel attempt)

User decision: keep the verified `--gdn-backend cpp` default; continue in-project
speed development first, pure-NPU GDN later. Only the two editable projects were
touched; no commit/push, no threshold relaxation, no bitstream/driver changes.

## Attempt 1 (REJECTED, fully reverted): OpenMP over the 32 GDN heads

`runtime/cpu_kernels.cpp` has two loops over independent value heads (16 and 32);
each head owns its own 128x128 state slice, so parallelizing them cannot change
FP32 rounding order. Added `#pragma omp parallel for num_threads(...)` guarded by
`_OPENMP`, `-fopenmp` in `tools/build.py`, `--gdn-cpp-threads` in
`tools/generate.py` and multi-core affinity in `runtime/host_policy.py::bind_cpu`.

Same-board A/B with the 2.019 baseline command (`--no-mtp`, cpp default,
86 expert slots, 7-step decode chain), 1 vs 4 threads:

| arm | decode TPS | prefill TPS | cpu_math_s | IDs/text |
|---|---|---|---|---|
| 1 thread | 2.046 | 1.752 | 1.629 | identical |
| 4 threads | 1.613 | 1.586 | 2.363 | identical |

Interpretation: 40 layers x ~23 tokens = ~920 steps, each with two thread-team
entries; that plus wider CPU affinity (MMIO/DMA polling no longer on the single
pinned core) costs more than the saved head work. `cpu_math_s` went back to the
old numpy level. All four edited files restored byte-identically from HEAD.

## Attempt 2 (KEPT): -march=native on the CPU GDN kernel only

`tools/build.py` cpu_kernels compile gains `-march=native`; `-O3`,
`-ffp-contract=off`, `-std=c++17`, `-shared`, `-fPIC` unchanged. `fpga_hal.so`
flags untouched. The shared library is always rebuilt locally on the target
machine by `tools/build.py`, so native ISA is safe for deployment. No source
or arithmetic change; `-ffp-contract=off` still forbids FMA contraction.

Three same-board paired rounds (alternating builds so drift is paired):

| round | base decode | native decode | base prefill | native prefill | base cpu_math | native cpu_math | IDs/text |
|---|---|---|---|---|---|---|---|
| 1 | 2.036 | 2.046 | 1.742 | 1.758 | 1.629 | 1.588 | exact |
| 2 | 2.060 | 2.059 | 1.812 | 1.754 | 1.592 | 1.583 | exact |
| 3 | 2.039 | 2.047 | 1.753 | 1.757 | 1.620 | 1.592 | exact |

Mean `cpu_math_s` 1.614 -> 1.588 (-1.6%); decode mean 2.045 -> 2.051 (+0.3%,
inside paired noise). Honest status: a free, bit-exact micro-optimization,
**not** a claimed end-to-end speedup. Evidence: `runs/march_r{1,2,3}_{base,native}`,
`runs/omp_probe_{1,4}`, contracts `tests/test_march_native_wave27.py`.

## Conclusion for this round

With cpp GDN plus the 7-step decode resident chain, host CPU arithmetic is now
~1.6s of ~21.5s wall; the remaining wall time is expert weight DMA (7.64s,
5.87GB from 3448 cache misses) and CSR/polling. In-project single-CPU
arithmetic tuning is exhausted; further gains require the pure-NPU GDN path
(user's next topic), cache-layout/asset changes, or RTL work (read-only
engineering6). Kept default: cpp GDN, 7-step decode chain, `--fa-resident` off,
`--no-mtp` for the acceptance command.
