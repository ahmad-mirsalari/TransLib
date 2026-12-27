/*
 * CONV: valid 2-D convolution, 20x20 input, 5x5 filter, one channel.
 *
 * CMSIS-DSP has no 2-D convolution, so this is a COMPOSITION of its functions:
 * the FILT_WIN horizontal shifts of every input row are stacked with arm_copy,
 * then each output row is arm_mat_mult([1 x 25], [25 x 16]). Report it as
 * "composed from CMSIS-DSP primitives", not as a library kernel.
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
#define conv_scalar FN(tl_conv_scalar)
#define conv_mve    tl_conv_mve_f16
#include "../translib_ref/conv/conv.c"
#define In_Img      FN(conv_in_data)
#define Filter_Kern FN(conv_filter_data)
#define ref         FN(conv_ref_data)
#include "../translib_ref/conv/data.h"

static BENCH_ALIGN real_t X[INP_DIM], K[FILT_WIN * FILT_WIN], Y[OUT_DIM];
static BENCH_ALIGN real_t stack[INP_ROW * FILT_WIN * OUT_COL];

static void prepare(void)
{
    for (uint32_t i = 0U; i < INP_DIM; i++) X[i] = In_Img[i];
    for (uint32_t i = 0U; i < FILT_WIN * FILT_WIN; i++) K[i] = Filter_Kern[i];
}
static void run_translib(void)
{
#if PREC16
    conv_mve(X, Y, K);
#else
    conv_scalar(X, Y, K);
#endif
}
static void run_cmsis(void)
{
    for (uint32_t r = 0U; r < INP_ROW; r++)
        for (uint32_t j = 0U; j < FILT_WIN; j++)
            FN(arm_copy)(&X[r * INP_COL + j],
                         &stack[(r * FILT_WIN + j) * OUT_COL], OUT_COL);

    const CAT(arm_matrix_instance, SFX) k = {1U, FILT_WIN * FILT_WIN, K};
    for (uint32_t r = 0U; r < OUT_ROW; r++)
    {
        const CAT(arm_matrix_instance, SFX) x = {
            FILT_WIN * FILT_WIN, OUT_COL, &stack[r * FILT_WIN * OUT_COL]};
        CAT(arm_matrix_instance, SFX) y = {1U, OUT_COL, &Y[r * OUT_COL]};
        (void)FN(arm_mat_mult)(&k, &x, &y);
    }
}
static float out(uint32_t i) { return (float)Y[i]; }

const bench_case_t FN(cases_conv)[2] = {
    {"CONV", TL_NAME, OUT_DIM, 0U, prepare, run_translib, out},
    {"CONV", CMSIS_NAME " (composed)", OUT_DIM, 0U, prepare, run_cmsis, out},
};

#if !PREC16
static void run_f32_mve(void) { conv_mve_f32(X, Y, K); }
const bench_case_t case_conv_f32_mve = {
    "CONV", "TransLib FP32 MVE", OUT_DIM, 0U, prepare, run_f32_mve, out,
};
#endif
