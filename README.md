# Comparison with CMSIS-DSP and PULP-NN

Runs the TransLib kernels and the equivalent library functions on the same data.
The TransLib sources in `cmsis_dsp/translib_ref/` are copies of the repository
files, with the two changes listed below.

##
export PATH=/home/ahmad/./st/stm32cubeide_2.2.0_2/plugins/com.st.stm32cube.ide.mcu.externaltools.gnu-tools-for-stm32.14.3.rel1.linux64_1.0.100.202602081740/tools/bin/:$PATH


## Coverage

| Kernel | CMSIS-DSP (FP32 and FP16, Cortex-M55) | PULP-NN 288d06b (INT8) |
|---|---|---|
| MATMUL | `arm_mat_mult` | `pulp_nn_linear_out_32`, `pulp_nn_pointwise_HoWo_parallel` |
| FIR | `arm_fir` | - |
| FFT | `arm_cfft` (512 points) | - |
| SVM linear / RBF | `arm_svm_linear_predict` / `arm_svm_rbf_predict` | - |
| CONV | composed: `arm_copy` + `arm_mat_mult` | `pulp_nn_conv_Ho_parallel` |
| K-MEANS | composed: `arm_euclidean_distance`, `arm_add`, `arm_scale` | - |
| DWT | composed: `arm_fir_decimate_f32`; `arm_dot_prod_f16` for FP16 | - |

"Composed" means that CMSIS-DSP has no such kernel and the result depends on
how its primitives were combined. Label these rows as composed if you report them.

## CMSIS-DSP on the STM32N6 (NUCLEO-N657X0-Q)


Needed: `arm-none-eabi-gcc`, Python 3, STM32CubeIDE or STM32CubeCLT, and the
STM32Cube_FW_N6 package, which also provides CMSIS-DSP (1.16.2 in V1.4.0).
Linux or macOS.

1. Set the board to development boot mode (BOOT1 in position 2-3), connect the
   ST-LINK USB cable, and close any debug session or serial terminal.
2. In `external_comparison/cmsis_dsp`:

       make board                  # all kernels -> results/stm32n6.csv
       make board KERNEL=MATMUL    # one kernel; other rows of the CSV are kept

`make board` builds one firmware per kernel, because all of them together do not
fit in RAM. It loads each one into RAM through the ST-LINK, as the STM32CubeIDE
debug button does; the flash is not written. `make help` lists everything.

| If this happens | Use |
|---|---|
| STM32CubeN6 not found | `make board CUBE=/path/to/STM32Cube_FW_N6_V1.4.0` |
| Several serial ports | `make board PORT=/dev/ttyACM0` |
| An ST tool is not found | set `STLINK_GDBSERVER`, `CUBEPROG_BIN` (folder) or `GDB` |
| Another CMSIS-DSP version is wanted | `make board-clean`, then `BOARD_DSP=/path/to/CMSIS-DSP` |

Clock (600 MHz), caches, UART and compiler options are those of the existing
TransLib projects. Check the setup first: the TransLib FP16 MVE rows should be
close to the published STM32N6 speedups. One difference: inputs are rewritten
before every run, so the cache state can differ slightly.

### Energy

    make board-energy KERNEL=MATMUL VARIANT="CMSIS-DSP FP16" REPS=10000

Use the variant names printed in the CSV. PE11 (Arduino D7) gives two pulses with
the same number of repetitions: input preparation plus kernel, then preparation
only. Energy per run = (E1 - E2) / REPS. This differs from the existing projects,
which use one pulse without preparation, so measure both libraries this way.

### Boot from flash (optional)

`make board-flash KERNEL=MATMUL` signs the image and **overwrites the start of the
external flash**. With STM32CubeProgrammer older than 2.21, add `SIGN_FLAGS=`.

Options, passed as `EXTRA=...`: `-DTL_CONV_PER_PIXEL` selects the FP16 CONV version that is enabled in
the `stm32n6-benchmarks` branch; `-DTL_FIR_ORIGINAL_ORDER` selects FIR without
reversed coefficients. The defaults are the faster versions.

### Functional check without the board

    make run CMSIS_DSP=/path/to/CMSIS-DSP CMSIS_CORE=/path/to/CMSIS_6/CMSIS/Core

This needs `arm-none-eabi-gcc` and `qemu-system-arm`. QEMU reports **executed
instructions, not cycles**; use it to check correctness only. Checked with CMSIS-DSP
1.16.2 and 1.18.0.

## PULP-NN on GVSoC

    python3 gen_data.py        # only if mixed_precision/*/data.h changed
    make clean all run cores=8 PULP_NN=/path/to/pulp-nn

Use `make clean run_gvsoc cores=8 ...` with the stand-alone GVSoC. The generator
quantizes the arrays in `mixed_precision/*/data.h` and prints MSE and RAE.

* MATMUL is the meaningful comparison.
* CONV has one input and one output channel. PULP-NN is designed for
  multi-channel layers, so this case does not represent its performance.

## Changes to the copied TransLib files

* `fft/twiddle_factor.h`, `fft/bit_reverse.h`: the table contents are commented
  out in the repository, so the FFT returns zeros. They are restored here.
* `conv/conv.c`: one `#if 1` became `#ifdef TL_CONV_PER_PIXEL`.
* `cmsis_dsp/board/st/` is copied from the `stm32n6-benchmarks` branch; only the
  minimum stack size in the linker script changed (0x800 to 0x2000).
* `svm/modelSVM_linear.h` was generated with `data_generator.py --input_size=180
  --kernel=linear --dataset=cancer --float_type=FP32`.

SVM, DWT and FFT have no MVE version in TransLib, so only scalar code is compared.
