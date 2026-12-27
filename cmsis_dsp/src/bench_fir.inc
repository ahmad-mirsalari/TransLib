/*
 * FIR: 1024 samples, 64 taps, 960 "valid" outputs  ->  arm_fir_f32 / _f16
 *
 * arm_fir is a streaming filter. Its delay line is preloaded with the first
 * ORDER-1 samples (not timed), so it computes exactly the TransLib outputs.
 */
#include "bench_prec.h"
#if PREC16
#define fmt_INP 16
#define fmt_FIL 16
#define fmt_OUT 16
#define vec
#define TL_NAME "TransLib FP16 MVE"
#else
#define fmt_INP 32
#define fmt_FIL 32
#define fmt_OUT 32
#define TL_NAME "TransLib FP32 scalar"
#endif
#define convolve_scalar FN(tl_fir_scalar)
#define convolve_mve    tl_fir_mve_f16
/* Default: reversed coefficients, the faster TransLib layout.
 * -DTL_FIR_ORIGINAL_ORDER selects the gather-load version. */
/*#if PREC16 && !defined(TL_FIR_ORIGINAL_ORDER)
#define REVERSED
#endif*/
#include "../translib_ref/fir/conv.c"
#define Buffer0     FN(fir_unused_buffer)
#define Filter0     FN(fir_filter_data)
#define UnitImpulse FN(fir_input_data)
#define check       FN(fir_ref_data)
#include "../translib_ref/fir/data.h"
#include "../translib_ref/fir/flags.h"

#define N_OUT (LENGTH - ORDER)
/* MVE state: blockSize (rounded up to 8) scratch samples + delay line */
#define SCRATCH ((N_OUT + 7) & ~7)
static BENCH_ALIGN real_t X[LENGTH], H[ORDER], H_rev[ORDER], Y[N_OUT];
static BENCH_ALIGN real_t state[SCRATCH + N_OUT + ORDER + 8];
static CAT(arm_fir_instance, SFX) fir;

static void prepare(void)
{
    for (uint32_t i = 0U; i < LENGTH; i++) X[i] = UnitImpulse[i];
    for (uint32_t i = 0U; i < ORDER; i++)
    {
        H[i] = Filter0[i];
        H_rev[ORDER - 1U - i] = Filter0[i]; /* arm_fir: time-reversed taps */
    }
}
static void prepare_cmsis(void)
{
    prepare();
    (void)FN(arm_fir_init)(&fir, ORDER, H_rev, state, N_OUT);
    for (uint32_t i = 0U; i < ORDER - 1U; i++) state[SCRATCH + i] = X[i];
}
static void run_translib(void)
{
#if PREC16
#ifdef REVERSED
    convolve_mve(X, H_rev, ORDER, Y, LENGTH);
#else
    convolve_mve(X, H, ORDER, Y, LENGTH);
#endif
#else
    convolve_scalar(X, H, ORDER, Y, LENGTH);
#endif
}
static void run_cmsis(void) { FN(arm_fir)(&fir, &X[ORDER - 1], Y, N_OUT); }
static float out(uint32_t i) { return (float)Y[i]; }

const bench_case_t FN(cases_fir)[2] = {
    {"FIR", TL_NAME, N_OUT, 0U, prepare, run_translib, out},
    {"FIR", CMSIS_NAME, N_OUT, 0U, prepare_cmsis, run_cmsis, out},
};

#if !PREC16
static void run_f32_mve(void)
{
#ifdef REVERSED
    convolve_mve_f32(X, H_rev, ORDER, Y, LENGTH);
#else
    convolve_mve_f32(X, H, ORDER, Y, LENGTH);
#endif
}
const bench_case_t case_fir_f32_mve = {
    "FIR", "TransLib FP32 MVE", N_OUT, 0U, prepare, run_f32_mve, out,
};
#endif
