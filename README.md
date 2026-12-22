# TransLib and CMSIS-DSP Comparison on STM32N6

This benchmark evaluates TransLib against CMSIS-DSP on the STM32N6
(Arm Cortex-M55). Both implementations are evaluated using the same
input data, numerical precisions, kernel parameters, problem sizes,
and experimental configurations.

The comparison provides additional insight into the performance of
TransLib kernels relative to an established, architecture-optimized
DSP library.

The TransLib sources in `cmsis_dsp/translib_ref/` are copies of
the repository files, with the modifications described below.

## Requirements

- STM32N6 development board (NUCLEO-N657X0-Q)
- Arm GNU Toolchain (`arm-none-eabi-gcc`)
- Python 3
- STM32CubeIDE or STM32CubeCLT
- STM32CubeProgrammer
- STM32CubeN6 firmware package
- Linux or macOS

The reference experiments use STM32CubeN6 V1.4.0, which includes
CMSIS-DSP v1.16.2.

Ensure that the Arm GNU Toolchain is available in your `PATH`:

```bash
export PATH=/path/to/arm-toolchain/bin:$PATH
```

Verify the installation:

```bash
arm-none-eabi-gcc --version
```

## Kernel Coverage

| Kernel | CMSIS-DSP implementation |
|---|---|
| MATMUL | `arm_mat_mult` |
| FIR | `arm_fir` |
| FFT | `arm_cfft` (512 points) |
| SVM linear / RBF | `arm_svm_linear_predict` / `arm_svm_rbf_predict` |
| CONV | Composed: `arm_copy` + `arm_mat_mult` |
| K-MEANS | Composed: `arm_euclidean_distance`, `arm_add`, `arm_scale` |
| DWT | Composed: `arm_fir_decimate_f32`; `arm_dot_prod_f16` for FP16 |

The benchmarks cover FP32 and FP16 configurations, including MVE
vectorization where supported.

"Composed" indicates that the evaluated operation is implemented
by combining CMSIS-DSP primitives rather than using a dedicated
equivalent kernel. The resulting performance depends on how these
primitives are combined.

SVM, DWT, and FFT do not currently have MVE implementations in
TransLib; therefore, only scalar TransLib implementations are
compared for these kernels.

## Running on STM32N6

1. Set the board to development boot mode (BOOT1 in position 2-3).
2. Connect the ST-LINK USB cable.
3. Close any active debug session or serial terminal.
4. Navigate to the benchmark directory:

```bash
cd external_comparison/cmsis_dsp
```

Run all available kernels:

```bash
make board
```

Results are saved to:

```text
results/stm32n6.csv
```

To benchmark an individual kernel:

```bash
make board KERNEL=MATMUL
```

Existing results for other kernels in the CSV file are preserved.

`make board` builds one firmware image per kernel because all
kernels together do not fit in RAM. Each firmware image is loaded
into RAM through ST-LINK, without writing to the external flash.

To list all available options:

```bash
make help
```

### Configuration and Troubleshooting

| Situation | Command or configuration |
|---|---|
| STM32CubeN6 package not found | `make board CUBE=/path/to/STM32Cube_FW_N6_V1.4.0` |
| Multiple serial ports | `make board PORT=/dev/ttyACM0` |
| An ST tool is not found | Set `STLINK_GDBSERVER`, `CUBEPROG_BIN` (directory), or `GDB` |
| Use a different CMSIS-DSP version | Run `make board-clean`, then `make board BOARD_DSP=/path/to/CMSIS-DSP` |

The clock frequency (600 MHz), cache configuration, UART settings,
and compiler options follow those of the existing TransLib STM32N6
projects.

Inputs are rewritten before each benchmark run, so the cache state
may differ slightly from that of the standalone TransLib projects.

## Energy Measurements

Example:

```bash
make board-energy KERNEL=MATMUL VARIANT="CMSIS-DSP FP16" REPS=10000
```

Use the implementation names reported in the CSV file to select
the desired variant.

PE11 (Arduino D7) generates two measurement pulses with the same
number of repetitions:

1. Input preparation followed by kernel execution.
2. Input preparation only.

Energy consumption per kernel execution is calculated as:

```text
Energy per execution = (E1 - E2) / REPS
```

This measurement methodology differs from the existing TransLib
projects, which use a single pulse without input preparation.
For a consistent comparison, both libraries should be measured
using the same methodology.

## Boot from External Flash (Optional)

```bash
make board-flash KERNEL=MATMUL
```

This command signs the firmware image and **overwrites the beginning
of the external flash**.

For STM32CubeProgrammer versions older than 2.21, use:

```bash
make board-flash KERNEL=MATMUL SIGN_FLAGS=
```

## TransLib Implementation Options

Additional compilation options can be passed through `EXTRA`.

| Option | Description |
|---|---|
| `-DTL_CONV_PER_PIXEL` | Selects the FP16 CONV implementation enabled in the original `stm32n6-benchmarks` branch. |
| `-DTL_FIR_ORIGINAL_ORDER` | Selects the FIR implementation without reversed coefficients. |

By default, the faster implementations are selected.

Example:

```bash
make board KERNEL=CONV EXTRA="-DTL_CONV_PER_PIXEL"
```

## Functional Validation Without Hardware

The implementations can also be evaluated using QEMU for functional
validation:

```bash
make run CMSIS_DSP=/path/to/CMSIS-DSP \
         CMSIS_CORE=/path/to/CMSIS_6/CMSIS/Core
```

This requires `arm-none-eabi-gcc` and `qemu-system-arm`.

QEMU reports **executed instructions, not hardware execution cycles**.
Therefore, it should be used for functional validation rather than
hardware performance evaluation.

Functional validation has been performed with CMSIS-DSP versions
1.16.2 and 1.18.0.

## Generating New Benchmark Data

The STM32N6 benchmarks include predefined datasets to support
reproducibility of the reported results. Users can also generate
new datasets with different input parameters and numerical
precisions.

STM32N6-specific data generators are provided for the following
kernels:

- MATMUL
- CONV
- FIR
- K-MEANS

To avoid duplicating the entire TransLib framework, this branch
contains only the updated STM32N6-specific data generators.
The required Python helper modules, input datasets, and numerical
simulation utilities are available in the main TransLib repository.

To generate new benchmark data:

1. Obtain the main TransLib repository.
2. Replace the corresponding kernel's `data_generator.py` with
   the STM32N6-specific version provided in this branch.
3. Run the data generator from its corresponding kernel directory
   with the desired input parameters and numerical precision.
4. Copy the generated data files into the corresponding STM32N6
   benchmark project.
5. Rebuild and execute the benchmark.

The available generator options can be displayed using:

```bash
python3 data_generator.py --help
```

This approach allows users to benefit from the existing TransLib
data-generation and numerical-accuracy assessment infrastructure
while maintaining STM32N6-specific benchmark implementations
without duplicating the main framework.

## Scope of the Comparison

TransLib is intended to provide a configurable and extensible
framework for exploring reduced-precision and transprecision
computing, rather than replacing production-optimized libraries
such as CMSIS-DSP.

The comparison provides a reference for assessing implementation
efficiency and exploring further architecture-specific and
kernel-specific optimization opportunities.
