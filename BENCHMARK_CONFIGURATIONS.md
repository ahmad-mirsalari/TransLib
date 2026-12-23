# Benchmark problem sizes

This document records the workload dimensions used in the TransLib benchmark
experiments. Problem size refers to the dimensions of the workload rather than
its floating-point precision.

## Small and Large configurations (Table VII)

The memory-footprint evaluation on PULP-Open uses two problem scales per
kernel, denoted **Small** and **Large**. The following table specifies the
dimensions to use when reproducing these configurations.

| Kernel | Small | Large | Other parameters |
|---|---|---|---|
| MATMUL | M=20, N=26, P=30 | M=64, N=60, P=60 | Matrix dimensions |
| CONV | 16 × 16 image | 64 × 64 image | 5 × 5 convolution kernel |
| FIR | LEN=512, OR=32 | LEN=1024, OR=64 | LEN: input signal length; OR: filter order |
| K-MEANS | 160 samples, 32 features | 160 samples, 64 features | 9 clusters |

For MATMUL, M, N, and P describe the matrix dimensions for multiplying an
M × N matrix by an N × P matrix to produce an M × P matrix.

For each problem scale, use the same workload dimensions for the FP32 baseline
and all corresponding fixed-precision and transprecision configurations.
Memory footprint is measured as the sum of the ELF `.data` and `.bss` section
sizes (in bytes). The percentage memory saving is computed as

```text
Memory saving (%) = 100 * (B_FP32 - B_config) / B_FP32
```

where `B_FP32` and `B_config` are the memory footprints of the FP32 baseline
and the evaluated precision configuration, respectively, at the same problem
scale.

## Workload dimensions explored in the kernel benchmarks

The following table records the full set of problem sizes supplied for the
kernel benchmarks, including intermediate sizes and kernels not reported in
the Table VII memory-footprint comparison.

| Kernel | Workload configurations | Other parameters |
|---|---|---|
| MATMUL | (20, 26, 30); (32, 31, 43); (40, 50, 66); (64, 60, 60) | Tuples are (M, N, P) |
| CONV | 16 × 16; 32 × 32; 64 × 64 | Image dimensions; 5 × 5 kernel |
| FIR | (512, 32); (1024, 32); (1024, 64) | Tuples are (LEN, OR) |
| DWT | (512, 20); (512, 40); (1024, 40) | Tuples are (INP, NC): input size and number of components; wavelet: `sym20` |
| SVM (linear) | 200; 400; 600 | Input size (`input_size`) |
| SVM (RBF) | 90; 120; 180 | Input size (`input_size`) |
| K-MEANS | 32; 48; 64 | Feature size; input size = 160; number of clusters = 9 |
| FFT | 512; 1024; 2048 | Input size (`INP`) |

## Reproducing the configurations

Use the corresponding kernel's data generator and execution instructions in
the TransLib repository. Set the workload dimensions to the values listed
above, generate the input data and reference outputs as required by the kernel,
and build the desired precision configuration. For memory-footprint comparisons,
keep the workload dimensions unchanged across all precision variants.

The problem sizes listed here are distinct from the numerical accuracy
experiment settings (such as input distributions and preprocessing).
