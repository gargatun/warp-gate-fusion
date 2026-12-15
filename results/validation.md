# Validation of the fixed example

Kernel SHA-256 `47516f1004b62a9d43c6c1463b6ac6b0b5c36a1e3ca2207df50c666932a5f590`.

## Notebook and command line

On 15 December 2026 we ran [experiment.ipynb](../experiment.ipynb) from a fresh Colab session on a Tesla T4. The [final cell output](t4.txt) records the median of 31 synchronized Python calls per method and the relative L2 error of the untimed result over all 4,194,304 amplitudes. We compared the complex64 results to a NumPy complex128 calculation. The fused kernel took 371.567 µs with a relative error of 1.30843 × 10⁻⁷.

The runtime used Python 3.13.18, CUDA 13.0, NumPy 2.4.6, CuPy 14.0.1, cuQuantum Python 26.11.0 and cuStateVec 1.15.1. CuPy reported 49 registers per thread and zero bytes of local memory for the loaded kernel. The downloaded Python and CUDA sources matched the four repository files byte for byte. Running `python benchmark.py` in a separate process on the same T4 gave 662.064 µs for CuPy, 641.403 µs for cuStateVec and 355.341 µs for warp fusion. The three errors matched the notebook.

The three methods ran in a fixed order. The input reset ran on the GPU before each measured call. Timings include Python dispatch and stream synchronization. They exclude the input reset, compilation, precomputation, comparison to NumPy and host transfers. This one run does not estimate variability across devices or circuit layouts.

## Balanced comparison on the same T4

The [summary](fixed_summary.csv) ranks the methods by median CUDA event time. The [individual measurements](fixed_samples.csv) record timer, round, position, method and microseconds. An external test script ran this comparison after the notebook. The compact notebook only runs the three fixed methods.

- The six gates have five possible cut positions. Each can join or separate its neighbors, giving 32 contiguous partitions. In a label such as `ring_42`, the digits mean one product of the first four gates followed by a product of the last two.
- The final block contains FA. Its axes can follow their first appearance in the circuit (`ring`) or alphabetical order (`asc`). We rebuilt the matrix and bit list together for each ordering. With all six gates together they coincide. This gives 32 + 31 = 63 cuStateVec variants. Other target permutations and different algorithms remain possible.
- `ring_33` is the actual notebook baseline, ABCD then DEFA. `asc_33` applies ABCD then ADEF. `warp` and `cupy` use the notebook functions. We precomputed every product before timing.
- We checked all 65 full GPU output vectors against the same complex128 NumPy reference before timing. Maximum relative L2 error was 2.119 × 10⁻⁷, below the 5 × 10⁻⁶ tolerance. On the CPU we also composed each of the 63 ordered products with Qiskit and checked all 64 basis columns.
- After three warm-up rounds, each method occupied every position once in each of two 65-round series. The second series reversed the order within each row. This gives 130 timings per method and timer, or 16,900 measurements in total. A synchronized device copy restored the input before each trial.
- `events` uses CUDA events around one operation on the current stream. `python` measures wall time from dispatch through stream synchronization in a separate set of rounds. Neither includes host transfers. Repeated trials share one device and one input.

| GPU interval | Warp fusion | CuPy | Lowest cuStateVec median | cuStateVec / warp |
|---|---:|---:|---:|---:|
| Rounds 1–65 | 362.496 µs | 534.752 µs | 641.024 µs, asc_33 | 1.77× |
| Rounds 66–130 | 357.952 µs | 539.488 µs | 639.072 µs, ring_33 | 1.79× |
| All rounds | 359.632 µs | 538.624 µs | 640.320 µs, asc_33 | 1.78× |

The two triples led both series, with different axis orders taking first place. CuPy was the faster library in the balanced experiment. It was slower than cuStateVec in the short notebook run. We use the balanced medians for the headline comparison. These are ratios of medians on the fixed 22-qubit example. The 1.93× number for the presentation combines different inputs from the earlier study.

## Independent CPU checks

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

The table describes offline compilation. A different CUDA compiler can choose a different instruction sequence. We timed the compact code on the T4 only.
