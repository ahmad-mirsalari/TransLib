"""Call streaming.main() with the parameter sets from Table VIII.

Run from the ECG_processing_pan_tompkins directory, using the existing
helper_func.py with its one-to-one matching tolerance set to 0.15 seconds.
"""
import csv
from pathlib import Path

from streaming import main, DKind

FP8_MANTISSA = 2
FILENAME = "bartolini.txt"
FS = 128

# (preprocessing, filtering, QRS detection, HR estimation)
CONFIGURATIONS = [
    ("FP32", ("FP32", "FP32", "FP32", "FP32")),
    ("FP16_vec", ("FP16", "FP16", "FP16", "FP16")),
    ("FP8_vec", ("FP8_CUSTOM", "FP8_CUSTOM", "FP8_CUSTOM", "FP8_CUSTOM")),
    ("FP16_FP8_FP16_FP16", ("FP16", "FP8_CUSTOM", "FP16", "FP16")),
    ("FP8_FP8_FP8_FP16", ("FP8_CUSTOM", "FP8_CUSTOM", "FP8_CUSTOM", "FP16")),
    ("FP8_FP8_FP16_FP16", ("FP8_CUSTOM", "FP8_CUSTOM", "FP16", "FP16")),
]

def main_runner():
    results = []
    baseline = None
    dtype_map = {
        "FP32": DKind.FP32,
        "FP16": DKind.FP16,
        "FP8_CUSTOM": DKind.FP8_CUSTOM,
    }
    filter_names = ("lowpass", "highpass", "derivative", "squared", "mwi")

    for name, (pre, filt, qrs, hr) in CONFIGURATIONS:
        print(f"\n=== {name} ===")
        quantize = name != "FP32"

        filter_datatypes = {
            "lowpass": [filt, filt, filt],
            "highpass": [filt, filt, filt],
            "derivative": [filt, filt, filt],
            "squared": [filt],
            "mwi": [filt, filt, filt],
        }
        filter_mac_flags = {n: quantize for n in filter_names}
        filter_vec_flags = {n: quantize for n in filter_names}
        filter_mantissa_bits = {n: [FP8_MANTISSA] * 3 for n in filter_names}

        output = main(
            quantize=quantize,
            filter_datatypes=filter_datatypes,
            filter_mac_flags=filter_mac_flags,
            filter_vec_flags=filter_vec_flags,
            filter_mantissa_bits=filter_mantissa_bits,

            input_dt=dtype_map[pre],
            dc_mantissa_bits=FP8_MANTISSA,

            qrs_dtype=dtype_map[qrs],
            qrs_mantissa_bits=FP8_MANTISSA,

            hr_dtype=dtype_map[hr],
            hr_mantissa_bits=FP8_MANTISSA,

            filename=FILENAME,
            FS=FS,
            plot_flag=False,
            name=name,
            baseline=baseline,
            write_reference=False,
        )

        baseline = output["baseline"]
        results.append({
            "configuration": name,
            "preprocessing": pre,
            "filtering": filt,
            "qrs": qrs,
            "hr": hr,
            **output["metrics"],
        })

        # Save after each completed experiment.
        path = Path("table_viii.csv")
        with path.open("w", newline="", encoding="utf-8") as f:
            columns = list(results[0]) + [
                k for k in results[-1] if k not in results[0]
            ]
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(results)

    print("\nTable VIII: application-level metrics")
    print(f"{'Configuration':27} {'F1 (%)':>9} {'RR RMSD':>10} "
          f"{'RR score':>10} {'Max HR':>10} {'Mean HR':>10}")
    for result in results:
        print(
            f"{result['configuration']:27} "
            f"{result['f1_pct']:9.2f} "
            f"{result['rr_rmsd_samples']:10.2f} "
            f"{result['rr_agreement_score']:10.2f} "
            f"{result['max_hr_error_bpm']:10.2f} "
            f"{result['mean_hr_error_bpm']:10.2f}"
        )
    print("\nSaved table_viii.csv")

if __name__ == "__main__":
    main_runner()
