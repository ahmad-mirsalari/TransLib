/*
 * DWT: 128 samples, 4 levels, sym4 (8 taps), zero padding.
 *
 * CMSIS-DSP has no DWT, so this is a COMPOSITION:
 *   FP32: one low-pass and one high-pass arm_fir_decimate_f32 (M = 2) per level
 *   FP16: CMSIS-DSP has no FP16 decimator, so each output is an
 *         arm_dot_prod_f16 over 8 samples
 */
#include "bench_prec.h"
#define FABRIC
#define FIXED
#define NUM_CORES 1
#if PREC16
#define FP16
#define TL_NAME "TransLib FP16 scalar"
#else
#define FP32
#define TL_NAME "TransLib FP32 scalar"
#endif
#define Lo                    FN(dwt_lo)
#define Hi                    FN(dwt_hi)
#define dwt_step              FN(tl_dwt_step)
#define gsl_wavelet_transform FN(tl_dwt)
#define Input_Signal          FN(dwt_input_data)
#define ref                   FN(dwt_ref_data)
#include "../translib_ref/dwt/wavelet.c"
#include "../translib_ref/dwt/input_ch2_off.h"

#define HIST (NC - 1)
#define SIG_LEN (DWT_LEN + NC)
static BENCH_ALIGN real_t X[DWT_LEN + NC], Y[DWT_LEN_OUT];
static BENCH_ALIGN real_t lo_rev[NC], hi_rev[NC];
static BENCH_ALIGN real_t sig[HIST + SIG_LEN + 8];
#if !PREC16
static BENCH_ALIGN real_t state[HIST + SIG_LEN + 8];
static BENCH_ALIGN real_t approx[SIG_LEN];
#endif

static void prepare(void)
{
    for (uint32_t i = 0U; i < DWT_LEN; i++) X[i] = (real_t)Input_Signal[i];
    for (uint32_t i = 0U; i < NC; i++)
    {
        lo_rev[i] = (real_t)Lo[NC - 1 - i];
        hi_rev[i] = (real_t)Hi[NC - 1 - i];
    }
}
static void run_translib(void)
{
    (void)gsl_wavelet_transform((INP_TYPE *)X, (OUT_TYPE *)Y, DWT_LEN);
}
static void run_cmsis(void)
{
    uint32_t n = DWT_LEN;
    uint32_t offset = DWT_LEN_OUT;
    real_t *x = &sig[HIST]; /* HIST zeros in front: zero padding */

    FN(arm_fill)(0.0f, sig, HIST);
    FN(arm_copy)(X, x, n);
    for (uint32_t level = 0U; level < LEVELS; level++)
    {
        const uint32_t next = (n + NC - 1U) / 2U;
        offset -= next;
        FN(arm_fill)(0.0f, &x[n], 2U * next + 1U - n);
#if PREC16
        for (uint32_t m = 0U; m < next; m++)
            arm_dot_prod_f16(&sig[2U * m + 1U], hi_rev, NC, &Y[offset + m]);
        for (uint32_t m = 0U; m < next; m++)
            arm_dot_prod_f16(&sig[2U * m + 1U], lo_rev, NC, &Y[m]);
        arm_copy_f16(Y, x, next);
#else
        /* arm_fir_decimate aligns output m with sample 2m, TransLib with 2m+1:
         * preload x[0] in the delay line and start from x[1]. */
        arm_fir_decimate_instance_f32 f;
        (void)arm_fir_decimate_init_f32(&f, NC, 2U, hi_rev, state, 2U * next);
        state[HIST - 1] = x[0];
        arm_fir_decimate_f32(&f, &x[1], &Y[offset], 2U * next);
        (void)arm_fir_decimate_init_f32(&f, NC, 2U, lo_rev, state, 2U * next);
        state[HIST - 1] = x[0];
        arm_fir_decimate_f32(&f, &x[1], approx, 2U * next);
        arm_copy_f32(approx, x, next);
#endif
        n = next;
    }
#if !PREC16
    arm_copy_f32(approx, Y, n);
#endif
}
static float out(uint32_t i) { return (float)Y[i]; }

const bench_case_t FN(cases_dwt)[2] = {
    {"DWT", TL_NAME, DWT_LEN_OUT, 0U, prepare, run_translib, out},
    {"DWT", CMSIS_NAME " (composed)", DWT_LEN_OUT, 0U, prepare, run_cmsis, out},
};
