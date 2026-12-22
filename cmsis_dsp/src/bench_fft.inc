/*
 * FFT: 512-point complex FFT  ->  arm_cfft_f32 / _f16 (in place, reordered)
 * TransLib radix-8 uses the fact that the input is real in its first stage.
 */
#include "bench_prec.h"
#define FABRIC
#if PREC16
#define FP16
#define TL_NAME "TransLib FP16 scalar"
#else
#define FP32
#define TL_NAME "TransLib FP32 scalar"
#endif
#define ROT_CONST                    FN(fft_rot_const)
#define twiddle_factors              FN(fft_twiddles)
#define twiddle_factors8             FN(fft_twiddles8)
#define bit_rev_radix8_LUT           FN(fft_bitrev)
#define bit_rev_2_8                  FN(tl_bit_rev_2_8)
#define complex_mul                  FN(tl_complex_mul)
#define complex_mul_real             FN(tl_complex_mul_real)
#define bit_rev_radix8               FN(tl_bit_rev_radix8)
#define process_butterfly_real_radix8 FN(tl_bfly_real_r8)
#define process_butterfly_radix8      FN(tl_bfly_r8)
#define process_butterfly_last_radix8 FN(tl_bfly_last_r8)
#define Input_Signal                 FN(fft_input_data)
#define NUM_CORES 1
#include "pmsis.h"
/* fft.h declares fft_radix8() with two arguments, but the definition has three
 * when SORT_OUTPUT is off. Rename the prototypes to avoid the conflict. */
#define fft_radix8     tl_unused_proto
#define par_fft_radix8 tl_unused_par_proto
#include "../translib_ref/fft/fft.h"
#undef fft_radix8
#undef par_fft_radix8
#define fft_radix8     FN(tl_fft_radix8)
#define par_fft_radix8 FN(tl_par_fft_radix8)
#include "../translib_ref/fft/fft_radix8.c"
#define FFT_LEN_RADIX2    FFT_LEN_RADIX8
#define Buffer_Signal_Out FN(fft_unused_buffer)
#include "../translib_ref/fft/data_signal.h"

#define FFT_N FFT_LEN_RADIX8
static BENCH_ALIGN Complex_type X[FFT_N], Y[FFT_N];
static CAT(arm_cfft_instance, SFX) cfft;
static uint32_t in_place;

static void prepare(void)
{
    for (uint32_t i = 0U; i < FFT_N; i++) X[i] = Input_Signal[i];
    (void)FN(arm_cfft_init_512)(&cfft);
}
static void run_translib(void) { in_place = 0U; fft_radix8(X, Y, 0); }
static void run_cmsis(void)
{
    in_place = 1U;
    FN(arm_cfft)(&cfft, (real_t *)X, 0U, 1U);
}
static float out(uint32_t i)
{
    const Complex_type *s = in_place ? X : Y;
    return (float)((i & 1U) ? s[i / 2U].im : s[i / 2U].re);
}

const bench_case_t FN(cases_fft)[2] = {
    {"FFT", TL_NAME, 2U * FFT_N, 0U, prepare, run_translib, out},
    {"FFT", CMSIS_NAME, 2U * FFT_N, 0U, prepare, run_cmsis, out},
};
