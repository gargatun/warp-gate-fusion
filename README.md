# Warp gate fusion

**How much of a quantum state should a GPU thread own?** This example applies six ordered two-qubit gates to a state with 4,194,304 complex amplitudes. Eight lanes share 64 amplitudes. They read the group once, exchange values inside a warp and write it once.

[CUDA kernel](kernel.cu) · [NumPy reference](reference.py) · [NVIDIA cuStateVec baseline](baseline.py) · [Benchmark](benchmark.py) · [Notebook](experiment.ipynb)

## Run

Use Linux with a compatible NVIDIA driver, CUDA 13, a GPU of compute capability 7.5 or later, and Python 3.12 or 3.13. The benchmark uses a single GPU. Run these commands from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python benchmark.py
```

The program prints the **median synchronized Python call time in microseconds** and the relative L2 error for each method. It runs one untimed call, then 31 timed calls per method. A device copy restores the original state before each call, outside the timer. Compilation, matrix preparation, memory allocation for the state and host transfers are outside the timer. The fixed method order makes this a small demonstration. Use the original study for balanced timings.

To evaluate the same circuit on a CPU, use NumPy.

```python
from reference import inputs, reference

state, gates = inputs()
result = reference(state, gates)
print(result[:4])
```

## Read the kernel

Number the six high address bits from left to right as A through F. Each row of the state has 65,536 columns. Fixing a column leaves 64 entries that can interact. The remaining 16 bits never change.

The six matrices act on **AB, BC, CD, DE, EF, FA** in that order. Each matrix mixes four values. An eight-value lane handles two such quartets per gate. Three exchanges bring both target bits into the same lane before the next gate needs them.

| Gates | Bits selecting one of eight local values | Bits choosing the lane | Exchange before this step |
|---|---|---|---|
| AB, BC | ABC | DEF | None |
| CD | ADC | BEF | B with D |
| DE | ADE | BCF | C with E |
| EF, FA | AFE | BCD | D with F |

During an exchange, bit pairs 00 and 11 keep their owners. Pairs 01 and 10 trade places. The XOR shuffle moves the real and imaginary parts separately. The mask selects float bit patterns without rounding. The final stores put AFE and BCD back into ABCDEF order.

**Fixed launch contract.** The state is a flat, contiguous complex64 vector of length 2²². The six matrices are row-major complex64 arrays of shape 4 × 4. Input and output never overlap. The grid has 4,096 blocks of 128 threads, each thread owns eight values, and every lane is active. The source has no bounds checks. Changing the shape or launch geometry requires a new mapping. The six matrices occupy 768 bytes in CUDA constant memory.

## What the library does

The CuPy baseline uses one precomputed 64 × 64 product. The cuStateVec baseline uses two precomputed 16 × 16 products on ABCD and DEFA. These two triples were the fastest confirmed cuStateVec choice for the matching calibration input in the original study. cuStateVec updates its input in place. The custom kernel writes into a separate buffer.

A dense 64 × 64 product costs 64 complex products per output in a direct evaluation. The two triples cost 32. Applying the six small matrices in sequence costs 24. These counts describe the formulas. They do not measure the library's instructions.

## Evidence

The [validation record](results/validation.md) covers this compact source. The results below come from the earlier **generated CUDA implementation** used for the Team 8 presentation. The fixed example keeps the same six matrices, state and lane schedule as one calibration case. It uses a different exchange implementation and a different timer. The published ratios describe the original study.

![T4 measurements for ten held-out cases at each width](results/width.png)

We selected a schedule on 24 calibration inputs and evaluated 40 held-out inputs. For five or six active bits, the custom method won all 20 cases with a geometric mean GPU speedup of **1.93×** against the best confirmed cuStateVec variant. At three active bits the library had a small advantage. Across all widths the ratio was **1.43×** on the GPU and **1.28×** for a synchronized Python call. Each dot is one test case and the colored mark shows the geometric mean.

The [data guide](results/README.md) distinguishes calibration, held-out timings, register measurements and transfer costs. This compact program runs one circuit. It does not regenerate the full sweep.

## Credits

High Performance Python Lab, Skoltech, Team 8. Alexey Gorshkov, Matvey Zamula and Sergei Satsevich. The grouping question grew out of [Alexey's XOR-closed QAOA work](https://github.com/HarshkouAp/XOR-closed-QAOA/tree/b23e9d716eea0f9c528ffc169af5b7c627bc34e5). This example retains the full state. OpenAI Codex assisted with the implementation, tests, experiments, analysis and documentation.

See [CUDA warp shuffles](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html), [CuPy custom kernels](https://docs.cupy.dev/en/stable/user_guide/kernel.html), [NVIDIA cuStateVec](https://docs.nvidia.com/cuda/cuquantum/latest/custatevec/index.html).
