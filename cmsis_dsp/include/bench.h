/*
 * Common definitions for the CMSIS-DSP comparison suite.
 *
 * Every benchmark case has three steps:
 *   prepare()  restore inputs / state                  (NOT measured)
 *   run()      the kernel under test                   (measured)
 *   out(i)     i-th output, compared with the TransLib FP32 scalar output
 */
#ifndef BENCH_H
#define BENCH_H

#include <stdint.h>

typedef struct
{
    const char *kernel;
    const char *variant;
    uint32_t n_out;             /* number of outputs                        */
    uint32_t labels;            /* 1: outputs are class labels              */
    void (*prepare)(void);
    void (*run)(void);
    float (*out)(uint32_t i);
} bench_case_t;

/* Select kernels (set to 0 to save memory on the board). */
#ifndef BENCH_MATMUL
#define BENCH_MATMUL 1
#endif
#ifndef BENCH_CONV
#define BENCH_CONV 1
#endif
#ifndef BENCH_FIR
#define BENCH_FIR 1
#endif
#ifndef BENCH_KMEANS
#define BENCH_KMEANS 1
#endif
#ifndef BENCH_SVM_LINEAR
#define BENCH_SVM_LINEAR 1
#endif
#ifndef BENCH_SVM_RBF
#define BENCH_SVM_RBF 1
#endif
#ifndef BENCH_DWT
#define BENCH_DWT 1
#endif
#ifndef BENCH_FFT
#define BENCH_FFT 1
#endif

/* Two cases per file: [0] TransLib, [1] CMSIS-DSP. */
extern const bench_case_t cases_matmul_f32[2],  cases_matmul_f16[2];
extern const bench_case_t cases_conv_f32[2],    cases_conv_f16[2];
extern const bench_case_t cases_fir_f32[2],     cases_fir_f16[2];
extern const bench_case_t cases_kmeans_f32[2],  cases_kmeans_f16[2];
extern const bench_case_t cases_svm_lin_f32[2], cases_svm_lin_f16[2];
extern const bench_case_t cases_svm_rbf_f32[2], cases_svm_rbf_f16[2];
extern const bench_case_t cases_dwt_f32[2],     cases_dwt_f16[2];
extern const bench_case_t cases_fft_f32[2],     cases_fft_f16[2];

/* Additional FP32 MVE cases (reuse the FP32 scalar buffers). */
extern const bench_case_t case_matmul_f32_mve, case_conv_f32_mve,
                          case_fir_f32_mve, case_kmeans_f32_mve;

/* Run every selected case and print one CSV line per case. */
void cmsis_bench_run_all(void);

/* Repeat one case `repetitions` times between bench_port_energy_begin/end().
 * Returns 0, or -1 if the case does not exist. */
int cmsis_bench_run_energy(const char *kernel, const char *variant,
                           uint32_t repetitions);

/* Fixed-size copy helper used by prepare(). */
#define BENCH_ALIGN __attribute__((aligned(16)))

#endif /* BENCH_H */
