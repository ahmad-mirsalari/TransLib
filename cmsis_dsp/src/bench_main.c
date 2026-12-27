#include <math.h>
#include <stdio.h>
#include <string.h>

#include "bench.h"
#include "bench_port.h"

#ifndef BENCH_RUNS
#define BENCH_RUNS 50U
#endif

/* Four original cases per kernel, plus TransLib FP32 MVE where supported. */
static const bench_case_t *const case_list[] = {
#define KERNEL(k) &cases_##k##_f32[0], &cases_##k##_f16[0], \
                  &cases_##k##_f32[1], &cases_##k##_f16[1]
#if BENCH_MATMUL
    KERNEL(matmul), &case_matmul_f32_mve,
#endif
#if BENCH_CONV
    KERNEL(conv), &case_conv_f32_mve,
#endif
#if BENCH_FIR
    KERNEL(fir), &case_fir_f32_mve,
#endif
#if BENCH_KMEANS
    KERNEL(kmeans), &case_kmeans_f32_mve,
#endif
#if BENCH_SVM_LINEAR
    KERNEL(svm_lin),
#endif
#if BENCH_SVM_RBF
    KERNEL(svm_rbf),
#endif
#if BENCH_DWT
    KERNEL(dwt),
#endif
#if BENCH_FFT
    KERNEL(fft),
#endif
};
#define N_CASES (sizeof(case_list) / sizeof(case_list[0]))

#define MAX_OUT (64U * 60U)
static float reference[MAX_OUT];

void cmsis_bench_run_all(void)
{
    float base = 1.0f;

    bench_counter_init();
    printf("kernel,variant,avg_%s,min_%s,speedup_vs_translib_fp32,"
           "mse,max_abs_error,label_mismatches\r\n", BENCH_UNIT, BENCH_UNIT);

    for (uint32_t c = 0U; c < N_CASES; c++)
    {
        const bench_case_t *bc = case_list[c];
        uint64_t total = 0U;
        uint32_t min = UINT32_MAX;

        for (uint32_t r = 0U; r < BENCH_RUNS; r++)
        {
            bc->prepare();
            const uint32_t start = bench_counter_start();
            bc->run();
            const uint32_t t = bench_counter_elapsed(start);
            total += t;
            if (t < min) min = t;
        }
        const uint32_t avg = (uint32_t)(total / BENCH_RUNS);

        if (c == 0U || strcmp(bc->kernel, case_list[c - 1U]->kernel) != 0)
        /* First case per kernel is the TransLib FP32 scalar reference. */
        {
            base = (float)avg;
            for (uint32_t i = 0U; i < bc->n_out; i++) reference[i] = bc->out(i);
        }

        double mse = 0.0;
        double worst = 0.0;
        uint32_t mismatches = 0U;
        for (uint32_t i = 0U; i < bc->n_out; i++)
        {
            const double e = (double)bc->out(i) - (double)reference[i];
            mse += e * e;
            if (!(fabs(e) <= worst)) worst = fabs(e); /* also catches NaN */
            if (e != 0.0) mismatches++;
        }
        mse /= (double)bc->n_out;

        printf("%s,%s,%lu,%lu,%.3f,", bc->kernel, bc->variant,
               (unsigned long)avg, (unsigned long)min,
               (double)(base / (float)avg));
        if (bc->labels)
            printf(",,%lu\r\n", (unsigned long)mismatches);
        else
            printf("%.3e,%.3e,\r\n", mse, worst);
    }
}

int cmsis_bench_run_energy(const char *kernel, const char *variant,
                           uint32_t repetitions)
{
    for (uint32_t c = 0U; c < N_CASES; c++)
    {
        const bench_case_t *bc = case_list[c];
        if (strcmp(bc->kernel, kernel) || strcmp(bc->variant, variant)) continue;

        /* Two marker pulses with the same number of repetitions:
         *   pulse 1: prepare() + run()      pulse 2: prepare() only
         * Kernel energy = (E1 - E2) / repetitions. prepare() cannot be skipped,
         * because K-Means and the in-place FFT overwrite their input. */
        printf("# energy: %s, %s, %lu repetitions\r\n", bc->kernel,
               bc->variant, (unsigned long)repetitions);
        for (uint32_t pulse = 1U; pulse <= 2U; pulse++)
        {
            bench_port_delay_ms(3000U);
            bench_port_energy_begin();
            for (uint32_t r = 0U; r < repetitions; r++)
            {
                bc->prepare();
                if (pulse == 1U) bc->run();
            }
            bench_port_energy_end();
            printf("# pulse %lu done\r\n", (unsigned long)pulse);
        }
        bench_port_delay_ms(1000U);
        return 0;
    }
    return -1;
}
