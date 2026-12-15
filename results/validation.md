# Validation of the fixed example

Kernel SHA-256 `47516f1004b62a9d43c6c1463b6ac6b0b5c36a1e3ca2207df50c666932a5f590`.

## Correctness

The tests use the exact kernel source compiled as C++20 with a host implementation of the 32-lane XOR shuffle. Tests are external to this example. The CPU harness emulates the exchange, then the unmodified arithmetic and final stores run on all 16,384 warps.

| Input | Relative L2 error |
|---|---:|
| Full vector, 4,194,304 complex values | 1.3084 × 10⁻⁷ |
| All 64 basis inputs, random unitary gates | 9.3472 × 10⁻⁸ |
| All 64 basis inputs, identity gates | 0 |
| All 64 basis inputs, non-unitary gates | 9.4916 × 10⁻⁸ |

For the basis inputs, the table uses the relative Frobenius norm across the complete operator. The NumPy reference agreed with an independently constructed Qiskit operator below 10⁻¹². The input state and gates match the original study's calibration seeds 7 and 42 exactly. On the full state, an independent CPU calculation using the two precomputed triples in cuStateVec bit order had relative error 3.35 × 10⁻⁸. A single dense complex64 product on the CPU had relative error 1.49 × 10⁻⁷.

## Offline compilation

NVIDIA NVRTC 13.0.88 compiled kernel.cu with C++17 for the following GPU targets. cuobjdump 13.0.85 reported these static counts per compiled kernel.

| Target | Registers per thread | Shuffle instructions | Device local bytes | Branches before EXIT |
|---|---:|---:|---:|---:|
| sm_75 | 49 | 24 | 0 | 0 |
| sm_86 | 40 | 24 | 0 | 0 |
| sm_89 | 40 | 24 | 0 | 0 |
| sm_90 | 40 | 24 | 0 | 0 |
| sm_120 | 40 | 24 | 0 | 0 |

All five binaries have eight global loads and eight global stores. The compiler emits a self-branch in the padding **after** the unconditional EXIT. No execution path reaches it. The math uses bit masks, and a compiler can implement these with select instructions. Three exchanges × four complex values × two float components give 24 shuffles.

These are CPU and compiler results. The archived T4 timings belong to the original study. Measuring the compact implementation requires a GPU run of `python benchmark.py` or the notebook.
