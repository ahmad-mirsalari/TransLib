/*
 * matmul.c
 *
 * Matrix dimensions:
 *
 *     A: M x N
 *     B: N x P
 *     C: M x P
 */

#include <stdint.h>
#include "main.h"
#include <stddef.h>
#include "matmul.h"
#include "matrix_data.h"
#include <arm_mve.h>
/*
 * Perform matrix multiplication:
 *
 *     C[M x P] = A[M x N] * B[N x P]
 */
#ifndef VEC
__attribute__((noinline, noclone))
void matmul(
    const MA_TYPE *a,
    const MB_TYPE *b,
	OUT_TYPE *c)
{
    /*
     * Largest even value not greater than N.
     *
     * Examples:
     * N = 8 -> processed_n = 8
     * N = 7 -> processed_n = 6
     */
    const uint32_t processed_n = N & ~1U;

    for (uint32_t row = 0U; row < M; ++row)
    {
        const uint32_t a_row_offset = row * N;
        const uint32_t c_row_offset = row * P;

        for (uint32_t column = 0U; column < P; ++column)
        {
        	S_OUT_TYPE sum = 0.0f;

            /*
             * Process two elements of the reduction dimension
             * per iteration.
             */
			#pragma GCC unroll 4
            for (uint32_t k = 0U; k < processed_n; k += 2U)
            {
                const MA_TYPE a_value_0 =
                    a[a_row_offset + k];

                const MB_TYPE b_value_0 =
                    b[(k * P) + column];

                const MA_TYPE a_value_1 =
                    a[a_row_offset + k + 1U];

                const MB_TYPE b_value_1 =
                    b[((k + 1U) * P) + column];

                sum += (S_OUT_TYPE)a_value_0 * (S_OUT_TYPE)b_value_0;
                sum += (S_OUT_TYPE)a_value_1 * (S_OUT_TYPE)b_value_1;
            }

            /*
             * Handle the final element when N is odd.
             */
            if ((N & 1U) != 0U)
            {
                const uint32_t k = N - 1U;

                sum += (S_OUT_TYPE)a[a_row_offset + k]
                     * (S_OUT_TYPE)b[(k * P) + column];
            }

            c[c_row_offset + column] = sum;
        }
    }
}

#else

_Float16 fmadd_f16(_Float16 acc, _Float16 a, _Float16 b)
	{
    	return acc + a * b;
	}
__attribute__((noinline, noclone))
static float16_t dot_product_f16_mve(
    const float16_t *__restrict a,
    const float16_t *__restrict b,
    uint32_t length)
{
    float16x8_t accumulator =
        vdupq_n_f16((float16_t)0.0f);

    uint32_t k = 0U;

    /*
     * Process eight FP16 elements per iteration.
     */

    for (; (k + 8U) <= length; k += 8U)
    {
        const float16x8_t vector_a =
            vldrhq_f16(&a[k]);

        const float16x8_t vector_b =
            vldrhq_f16(&b[k]);

        accumulator =
            vfmaq_f16(accumulator, vector_a, vector_b);
    }

    /*
     * Horizontal reduction.
     */
    float16_t lanes[8];

    vstrhq_f16(lanes, accumulator);


    /*
     * Handle 0 to 7 leftover elements.
     */
    for (; k < length; k++)
    {
//        lanes[0] += a[k] * b[k];
    	lanes[0] = fmadd_f16(lanes[0], a[k], b[k]);
    }

    _Float16 sum = (_Float16)lanes[0];

    for (uint32_t j = 1U; j < 8U; j++)
    {
        sum += (_Float16)lanes[j];
    }
//    float16_t sum =
//          lanes[0]
//        + lanes[1]
//        + lanes[2]
//        + lanes[3]
//        + lanes[4]
//        + lanes[5]
//        + lanes[6]
//        + lanes[7];
    return sum;
}


__attribute__((noinline, noclone))
void transpose_b_f16(
    const MB_TYPE *__restrict b,
    MB_TYPE *__restrict bt)
{
    for (uint32_t k = 0U; k < N; k++)
    {

        for (uint32_t column = 0U;
             column < P;
             column++)
        {
            bt[(column * N) + k] =
                b[(k * P) + column];
        }
    }
}


__attribute__((noinline, noclone))
void matmul_f16_mve(
    const MA_TYPE *__restrict a,
    const MB_TYPE *__restrict bt,
    OUT_TYPE *__restrict c)
{
    for (uint32_t row = 0U; row < M; row++)
    {
        const float16_t *a_row =
            &a[row * N];

        for (uint32_t column = 0U;
             column < P;
             column++)
        {
            const float16_t *b_column =
                &bt[column * N];

            c[(row * P) + column] =
                dot_product_f16_mve(
                    a_row,
                    b_column,
                    N);
        }
    }
}
#endif


#if !defined(VEC) && fmt_A == FP32 && fmt_B == FP32 && fmt_OUT == FP32
/* Four-lane counterpart of the FP16 MVE dot product. */
__attribute__((noinline, noclone))
static float dot_product_f32_mve(const float *restrict a,
                                 const float *restrict b, uint32_t length)
{
    float32x4_t acc = vdupq_n_f32(0.0f);
    uint32_t k = 0U;
    for (; k + 4U <= length; k += 4U)
        acc = vfmaq_f32(acc, vld1q_f32(a + k), vld1q_f32(b + k));

    float lanes[4];
    vst1q_f32(lanes, acc);
    for (; k < length; ++k)
        lanes[0] += a[k] * b[k];

    float sum = lanes[0];
    for (uint32_t j = 1U; j < 4U; ++j)
        sum += lanes[j];
    return sum;
}

__attribute__((noinline, noclone))
void transpose_b_f32(const float *restrict b, float *restrict bt)
{
    for (uint32_t k = 0U; k < N; ++k)
        for (uint32_t col = 0U; col < P; ++col)
            bt[col * N + k] = b[k * P + col];
}

__attribute__((noinline, noclone))
void matmul_f32_mve(const float *restrict a, const float *restrict bt,
                    float *restrict c)
{
    for (uint32_t row = 0U; row < M; ++row)
        for (uint32_t col = 0U; col < P; ++col)
            c[row * P + col] = dot_product_f32_mve(a + row * N,
                                                  bt + col * N, N);
}
#endif
