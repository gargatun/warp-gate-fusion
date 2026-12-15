# Reading the measurements

These CSV files describe the original generated-kernel study on an NVIDIA Tesla T4 with CUDA 13.0, CuPy 14.0.1 and complex64 data. They predate the compact fixed schedule in this repository. OpenAI Codex assisted in generating and analyzing the code and data.

## One calibration case

[calibration.csv](calibration.csv) contains two series of 26 balanced rounds in microseconds. The widths, layout and seeds match this example. The underlying data came from the original study's tune-22-6-high record. The original implementation generated CUDA code, measured a warm device interval with CUDA events and used separate buffers for custom kernels. We checked the full output against a complex128 NumPy reference. Time excludes compilation, matrix preparation and host copies.

| Original method | Column | Median GPU time |
|---|---|---:|
| Six cuStateVec calls | sv_111111 | 1,772.016 µs |
| One dense cuStateVec product | sv_6 | 1,180.416 µs |
| Two cuStateVec triples | sv_33 | 653.536 µs |
| CuPy dense matrix product | cp_6 | 503.392 µs |
| Eight lanes, eight amplitudes each | warp3_128 | 364.416 µs |

For example, 653.536 / 364.416 = 1.79×. This is a calibration result on one input. The supplied benchmark measures synchronized Python latency separately.

## New inputs

[cases.csv](cases.csv) contains the original 40 held-out cases, at 19 and 21 total bits. We froze one custom schedule per active width using 24 other cases. We screened all 32 contiguous cuStateVec partitions for five trials each, then repeated the four fastest plus three standard controls, dropping duplicates. The library performed the same mathematical transformation with precomputed products. Use the lowest confirmed median in each case.

A speedup is library median / selected median. Values above one favor the selected kernel. Use the geometric mean across cases. The columns sv_ratio_313 and sv_ratio_626 show two different execution orders. The corresponding pooled GPU ratio is sv_ratio. The separate synchronized host ratio is host_ratio. Only eight cases include host transfers. Their geometric mean ratio was 1.006×.

## Other experiments

- [chains.csv](chains.csv) measures a separate CUDA Graph experiment with one or sixteen dependent layers. For 22 total bits and six active bits per layer, the 96-gate GPU time was 5.31 ms versus 12.01 ms. One pinned upload and download changed the ratio from 2.26× to 1.41×. We confirmed five library graphs at this width. A pilot 1+5 replay failed validation, so the graph comparison used local products on at most four bits. The direct study still considered all 32 partitions.
- [packing.csv](packing.csv) varies the number of independent groups assigned to the same lanes. At 22 total bits, six active bits and eight cooperating lanes, reserving up to 87.5% of the register file took 326 µs. Packing two groups raised the ceiling to 100% and took 348 µs. The packing experiment uses spread positions. The compact example uses high positions.
- [ncu.csv](ncu.csv) contains three Nsight Compute profiler runs for six custom kernels. The intentionally capped 64-register kernel and the four-lane version used the same register count. Measured DRAM traffic differed by roughly a factor of nine. The 8.9× timing contrast is between those two custom methods.

The figures and tables are scoped to one GPU and this family of six ordered gates. Different sizes, placements and devices can change the ranking.
