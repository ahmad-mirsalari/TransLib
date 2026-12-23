## Pan-Tompkins ECG Processing with Quantization Support
This repository contains a modular implementation of the Pan-Tompkins algorithm in Python. It supports both full-precision (FP32) and quantized (e.g., FP16, FP16ALT, FP8) modes with streaming-based signal processing, allowing for real-time and embedded system compatibility.

## 📋 Features

- ✅ Modular implementation of all Pan-Tompkins processing stages:
  - Low-pass filter
  - High-pass filter
  - Derivative filter
  - Squaring
  - Moving Window Integration (MWI)
- ✅ Streaming buffer logic to mimic embedded behavior
- ✅ Full-precision (FP32) and quantized (FP16, FP8_CUSTOM) data support
- ✅ Export of signal and reference data to `.h` headers for C-based environments
- ✅ Heart rate computation and R-peak detection via adaptive thresholding
- ✅ Performance evaluation using RR intervals and F1 score
- ✅ Optional visualization and debugging utilities

---

## 🧠 Algorithm Overview

This implementation closely follows the Pan-Tompkins algorithm:

1. DC removal and normalization
2. Low-pass filtering
3. High-pass filtering
4. Derivative filtering
5. Signal squaring
6. Moving window integration
7. Adaptive thresholding + search-back logic
8. Heart rate estimation


---

## 🚀 Getting Started

### 1. Install Dependencies

Make sure you have Python ≥ 3.8. Then install required packages:

```bash
pip install numpy torch matplotlib scipy
```

### 2. Run the Pipeline

To evaluate a single precision configuration using the default
parameters defined in `main()`:

```bash
python streaming.py
```

This will:

- Load the ECG recording.
- Run the FP32 and configured reduced-precision implementations.
- Evaluate R-peak detection and RR-interval agreement.
- Compute maximum and average heart-rate deviations relative to FP32.
- Export `data.h` and `ref.h` for embedded execution.

### 3. Run All Experimental Configurations

To automatically evaluate the six fixed-precision and transprecision
configurations:

```bash
python experiment_runner.py
```

The configurations are:

| Configuration | Preprocessing | Filtering | QRS detection | HR estimation |
|---|---|---|---|---|
| FP32 | FP32 | FP32 | FP32 | FP32 |
| FP16-vec | FP16 | FP16 | FP16 | FP16 |
| FP8-vec | FP8 | FP8 | FP8 | FP8 |
| Transprecision 1 | FP16 | FP8 | FP16 | FP16 |
| Transprecision 2 | FP8 | FP8 | FP8 | FP16 |
| Transprecision 3 | FP8 | FP8 | FP16 | FP16 |

All FP8 configurations use `FP8_CUSTOM` with two mantissa bits
(E5M2).

The FP32 pipeline is executed once and reused as the common reference
for the remaining configurations. During automated evaluation, the FP32 run generates `data.h`,
while reference-header generation is disabled to avoid
overwriting `ref.h` for each configuration.

The evaluation results are saved in `table_viii.csv`.

#### Dataset

The [dataset](./dataset/) folder contains `.txt` files with real ECG signals. These files can be used as input for the pipeline to test and evaluate the algorithm's performance.

---

#### ⚙️ Configuration

#### Filter Precision Configuration

- `filter_datatypes`: A dictionary to specify the precision for each stage of the filters. 
    - The first data type represents the precision for the input.
    - The second data type represents the precision for the coefficients.
    - The third data type represents the precision for the output (summation).
- The squaring stage (`squared`) requires only one datatype because it does not use filter coefficients.
#### Mantissa Bits Configuration

- `filter_mantissa_bits`: A dictionary to control the number of mantissa bits for **only quantized float8** datatype. 
    - Each value in the list corresponds to the mantissa bits for the respective stage of the filter.

### Optional Simulation Flags

- `vec_flag`: A boolean flag to enable or disable emulation of SIMD vector instructions for filters.
- `mac_flag`: A boolean flag to enable or disable emulation of multiply-and-accumulate operations for embedded DSP systems.

These configurations allow fine-tuning of precision, mantissa bits, and performance for different stages of the Pan-Tompkins algorithm.

### Parameterized Execution

The `main()` function in `streaming.py` accepts optional parameters
for configuring the numerical precision and execution strategy of
each processing stage.

Parameters that are not supplied automatically use the default
configuration defined inside `main()`.

The configurable parameters include:

| Parameter | Description |
|---|---|
| `quantize` | Enable reduced-precision execution |
| `filter_datatypes` | Input, coefficient, and output formats for each filter |
| `filter_mantissa_bits` | FP8 mantissa width for each filter operand and output |
| `filter_mac_flags` | Enable MAC emulation independently for each filter |
| `filter_vec_flags` | Enable SIMD emulation independently for each filter |
| `input_dt` | Preprocessing data type |
| `dc_mantissa_bits` | FP8 mantissa width for preprocessing |
| `qrs_dtype` | QRS detection data type |
| `qrs_mantissa_bits` | FP8 mantissa width for QRS detection |
| `hr_dtype` | Heart-rate estimation data type |
| `hr_mantissa_bits` | FP8 mantissa width for heart-rate estimation |
| `filename` | Input ECG recording |
| `FS` | Sampling frequency |
| `plot_flag` | Enable visualization |
| `write_reference` | Enable generation of the C reference header |

For example, the pipeline can be configured from another Python script:

```python
from streaming import main, DKind

main(
    input_dt=DKind.FP8_CUSTOM,
    dc_mantissa_bits=2,
    qrs_dtype=DKind.FP8_CUSTOM,
    qrs_mantissa_bits=2,
    hr_dtype=DKind.FP16,
    plot_flag=False
)
```

See `experiment_runner.py` for examples of complete configuration
dictionaries and automated precision exploration.
---

## Evaluation

### Reference Generation

The default experiment uses the `bartolini.txt` ECG recording,
sampled at 128 Hz, with the first 500 samples discarded.

Reference R-peaks are extracted from the FP32 moving-window
integration (MWI) output using `scipy.signal.find_peaks` with
the following settings:

| Parameter | Value |
|---|---|
| Sampling frequency | 128 Hz |
| Initial samples discarded | 500 |
| Minimum peak height | 20% of the maximum MWI amplitude |
| Minimum peak distance | 64 samples (500 ms) |
| Minimum prominence | 0.1 |
| Peak-matching tolerance | 150 ms |

The same reference signal is used for all fixed-precision and
transprecision configurations.

### R-Peak Detection Metrics

The `checks()` function performs chronological one-to-one
matching between reference and detected R-peaks within the
150 ms tolerance window.

Each reference peak and each detected peak can be matched at
most once.

The following metrics are reported:

- True positives (TP)
- False positives (FP)
- False negatives (FN)
- Sensitivity
- Precision
- F1 score

The F1 score is calculated as:

```text
F1 (%) = 100 * 2TP / (2TP + FP + FN)
```

The complement of the F1 score is also reported as `100 * (1 - F1)`, where F1 is expressed as a fraction.

### RR-Interval Agreement

Following Mazzoni et al., RR intervals are computed as the
difference between consecutive peak indices, expressed in samples.

The reference and detected interval sequences are truncated to
their common minimum length N and compared in sequential order.

```text
RMSD = sqrt(sum((RR_ref[i] - RR_det[i])^2) / N)

RR agreement score = 100 - RMSD / (max(RR_ref) - min(RR_ref))
```

The normalization range is calculated from the truncated
reference RR sequence.

The original normalization proposed by Mazzoni et al. is
preserved for methodological consistency. This agreement score
should not be interpreted as the percentage of correctly
detected R-peaks.

### Heart-Rate Estimation Error

The maximum and average absolute heart-rate deviations are
calculated relative to the FP32 implementation, considering
only sample indices where both heart-rate estimates are nonzero.

Both errors are expressed in beats per minute (BPM).

Detailed results are saved in `debug/`, optional plots are
saved in `figure/`, and the automated experiment summary is
saved in `table_viii.csv`.

---

## 🧪 Visualization

Set `plot_flag = True` in `main()` to enable plotting for:

- Peak comparison overlays

---

## 🛠 Embedded Integration

Use the generated headers:

- `data.h` — contains ECG input signal (`input_data`)
- `ref.h` — contains expected HR output (`reference`)

---

After setting up the platform and SDK, you can run the test with:

~~~~~shell
make clean all run FABRIC=1
~~~~~


There are several flags useful to activate some functionalities:

- `fmt=FP_FMT` Specify the floating-point format (FP32, FP8, FP16, or FP16ALT).
<!-- For mixed-precision, specify:
~~~~~shell
fmt_INP=FP_INP   fmt_FIL=FP_FIL   fmt_OUT=FP_OUT
~~~~~
where `FP_INP`, `FP_FIL`, and `FP_OUT` are the data types for the input, filter, and output matrices, respectively. -->

- `vec=1`  Enable vectorial (SIMD) format (only available for FP16, FP16ALT, and FP8).
- `debug=1` Enable result checking against the golden model.
- `stats=1` Enable performance measurement.

## 📌 Notes

- Uses buffer-based logic for all FIR filters to simulate streaming
- Quantized settings (e.g., FP16, FP8) are configurable

---


## Reference

This implementation is based on the algorithm described in the following paper:

> Benedetta Mazzoni, Giuseppe Tagliavini, Luca Benini, Simone Benatti 
> "**An Optimized Heart Rate Detection System Based on Low-Power Microcontroller Platforms for Biosignal Processing**,"  
> In International Conference on System-Integrated Intelligence (pp. 160-170). Cham: Springer International Publishing.
<!-- > [https://doi.org/10.1007/978-3-031-16281-7_16](https://doi.org/10.1007/978-3-031-16281-7_16) -->

