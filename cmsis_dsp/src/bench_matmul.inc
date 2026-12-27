/* MATMUL: C[M x P] = A[M x N] * B[N x P]  ->  arm_mat_mult_f32 / _f16 */
#include "bench_prec.h"
#if PREC16
#define fmt_A 16
#define fmt_B 16
#define fmt_OUT 16
#define vec
#define TL_NAME "TransLib FP16 MVE"
#else
#define fmt_A 32
#define fmt_B 32
#define fmt_OUT 32
#define TL_NAME "TransLib FP32 scalar"
#endif
#define matmul          FN(tl_matmul)
#define transpose_b_f16 tl_transpose_b_f16
#define matmul_f16_mve  tl_matmul_f16_mve
#define fmadd_f16       tl_fmadd_f16
#include "../translib_ref/matmul/matmul.c"

static BENCH_ALIGN real_t A[M * N], B[N * P], C[M * P];
#if PREC16
static BENCH_ALIGN real_t Bt[N * P];
#endif

static void prepare(void)
{
    for (uint32_t i = 0U; i < M * N; i++) A[i] = matrix_a[i];
    for (uint32_t i = 0U; i < N * P; i++) B[i] = matrix_b[i];
#if PREC16
    transpose_b_f16(B, Bt); /* not timed, as in the original project */
#endif
}
static void run_translib(void)
{
#if PREC16
    matmul_f16_mve(A, Bt, C);
#else
    matmul(A, B, C);
#endif
}
static void run_cmsis(void)
{
    const CAT(arm_matrix_instance, SFX) a = {M, N, A}, b = {N, P, B};
    CAT(arm_matrix_instance, SFX) c = {M, P, C};
    (void)FN(arm_mat_mult)(&a, &b, &c);
}
static float out(uint32_t i) { return (float)C[i]; }

const bench_case_t FN(cases_matmul)[2] = {
    {"MATMUL", TL_NAME, M * P, 0U, prepare, run_translib, out},
    {"MATMUL", CMSIS_NAME, M * P, 0U, prepare, run_cmsis, out},
};


#if !PREC16
static BENCH_ALIGN real_t Bt_f32[N * P];
static void prepare_f32_mve(void)
{
    prepare();
    transpose_b_f32(B, Bt_f32); /* same timing boundary as FP16 */
}
static void run_f32_mve(void) { matmul_f32_mve(A, Bt_f32, C); }
const bench_case_t case_matmul_f32_mve = {
    "MATMUL", "TransLib FP32 MVE", M * P, 0U,
    prepare_f32_mve, run_f32_mve, out,
};
#endif
