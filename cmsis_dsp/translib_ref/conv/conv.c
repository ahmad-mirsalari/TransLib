/*
 * conv.c
 *
 * Scalar 2D convolution.
 *
 * Supports FP32 / FP16 depending on:
 *
 *     INP_TYPE
 *     FIL_TYPE
 *     OUT_TYPE
 *
 * All convolution dimensions are known at compile time:
 *
 *     OUT_ROW
 *     OUT_COL
 *     STRIDE
 *     INP_COL
 *     FILT_WIN
 *
 * No padding.
 * Single input channel.
 */

#include <stdint.h>
#include <arm_mve.h>
#include "main.h"
#include "conv.h"
#include "config.h"

#ifdef VEC

/*
 *
 * FP16 MVE convolution.
 *
 * Assumptions:
 *   - INP_TYPE  = float16_t
 *   - FIL_TYPE  = float16_t
 *   - OUT_TYPE  = float16_t
 *   - OUT_ROW, OUT_COL, INP_COL, STRIDE, FILT_WIN
 *     are compile-time constants from config.h
 *
 * No padding.
 * Single input channel.
 */

#if (FILT_WIN == 3)

#if 0
/* ================================================================
 * 3x3 FP16 MVE convolution
 *
 * Each filter row contains 3 valid FP16 elements.
 * MVE has 8 FP16 lanes, so only the first 3 lanes are active.
 * ================================================================ */

__attribute__((noinline, noclone))
void conv_mve(
    const INP_TYPE *__restrict In_Img,
    OUT_TYPE *__restrict Out_Img,
    const FIL_TYPE *__restrict Kernel)
{
    /*
     * Predicate:
     *
     * [1 1 1 0 0 0 0 0]
     */
    const mve_pred16_t p =
        vctp16q(3U);

    for (uint32_t row = 0U; row < OUT_ROW; row++)
    {
        for (uint32_t col = 0U; col < OUT_COL; col++)
        {
            float16x8_t vacc =
                vdupq_n_f16((float16_t)0.0f);

            /*
             * One vector operation per filter row.
             *
             * 3 rows × 3 active lanes = 9 MACs.
             */
            for (uint32_t i = 0U; i < 3U; i++)
            {
                const uint32_t k =
                    (row * STRIDE + i) * INP_COL +
                    (col * STRIDE);

                const uint32_t w =
                    i * 3U;

                /*
                 * Predicated zeroing loads.
                 *
                 * vin:
                 * [d0 d1 d2 0 0 0 0 0]
                 *
                 * vker:
                 * [k0 k1 k2 0 0 0 0 0]
                 */
                const float16x8_t vin =
                    vldrhq_z_f16(
                        (const float16_t *)&In_Img[k],
                        p);

                const float16x8_t vker =
                    vldrhq_z_f16(
                        (const float16_t *)&Kernel[w],
                        p);

                /*
                 * Accumulate active lanes only.
                 */
                vacc = vfmaq_m_f16(
                    vacc,
                    vin,
                    vker,
                    p);
            }

            /*
             * Horizontal reduction of the 8 FP16 lanes.
             *
             * Inactive lanes are zero.
             */
            float16_t acc = (float16_t)0.0f;

            acc += vgetq_lane_f16(vacc, 0);
            acc += vgetq_lane_f16(vacc, 1);
            acc += vgetq_lane_f16(vacc, 2);
            acc += vgetq_lane_f16(vacc, 3);
            acc += vgetq_lane_f16(vacc, 4);
            acc += vgetq_lane_f16(vacc, 5);
            acc += vgetq_lane_f16(vacc, 6);
            acc += vgetq_lane_f16(vacc, 7);

            Out_Img[row * OUT_COL + col] =
                (OUT_TYPE)acc;
        }
    }
}
#else // In this scenario, the vec_flag must be false in the data_generator
__attribute__((noinline, noclone))
void conv_mve(
    const INP_TYPE *__restrict In_Img,
    OUT_TYPE *__restrict Out_Img,
    const FIL_TYPE *__restrict Kernel)
{
    for (uint32_t row = 0U; row < OUT_ROW; row++)
    {
        uint32_t col = 0U;

        /*
         * Process 8 output pixels simultaneously.
         */
        for (; (col + 7U) < OUT_COL; col += 8U)
        {
            float16x8_t acc =
                vdupq_n_f16((float16_t)0.0f);

            /*
             * ----------------------------------------------------
             * Kernel row 0
             * ----------------------------------------------------
             */

            const uint32_t input_row0 =
                (row * STRIDE + 0U) * INP_COL +
                col * STRIDE;

            float16x8_t in;

            in = vld1q_f16(
                (const float16_t *)&In_Img[input_row0 + 0U]);

            acc = vfmaq_n_f16(
                acc,
                in,
                (float16_t)Kernel[0U]);


            in = vld1q_f16(
                (const float16_t *)&In_Img[input_row0 + 1U]);

            acc = vfmaq_n_f16(
                acc,
                in,
                (float16_t)Kernel[1U]);


            in = vld1q_f16(
                (const float16_t *)&In_Img[input_row0 + 2U]);

            acc = vfmaq_n_f16(
                acc,
                in,
                (float16_t)Kernel[2U]);


            /*
             * ----------------------------------------------------
             * Kernel row 1
             * ----------------------------------------------------
             */

            const uint32_t input_row1 =
                (row * STRIDE + 1U) * INP_COL +
                col * STRIDE;


            in = vld1q_f16(
                (const float16_t *)&In_Img[input_row1 + 0U]);

            acc = vfmaq_n_f16(
                acc,
                in,
                (float16_t)Kernel[3U]);


            in = vld1q_f16(
                (const float16_t *)&In_Img[input_row1 + 1U]);

            acc = vfmaq_n_f16(
                acc,
                in,
                (float16_t)Kernel[4U]);


            in = vld1q_f16(
                (const float16_t *)&In_Img[input_row1 + 2U]);

            acc = vfmaq_n_f16(
                acc,
                in,
                (float16_t)Kernel[5U]);


            /*
             * ----------------------------------------------------
             * Kernel row 2
             * ----------------------------------------------------
             */

            const uint32_t input_row2 =
                (row * STRIDE + 2U) * INP_COL +
                col * STRIDE;


            in = vld1q_f16(
                (const float16_t *)&In_Img[input_row2 + 0U]);

            acc = vfmaq_n_f16(
                acc,
                in,
                (float16_t)Kernel[6U]);


            in = vld1q_f16(
                (const float16_t *)&In_Img[input_row2 + 1U]);

            acc = vfmaq_n_f16(
                acc,
                in,
                (float16_t)Kernel[7U]);


            in = vld1q_f16(
                (const float16_t *)&In_Img[input_row2 + 2U]);

            acc = vfmaq_n_f16(
                acc,
                in,
                (float16_t)Kernel[8U]);


            /*
             * acc contains:
             *
             * lane 0 -> output[row][col + 0]
             * lane 1 -> output[row][col + 1]
             * ...
             * lane 7 -> output[row][col + 7]
             */
            vst1q_f16(
                (float16_t *)&Out_Img[row * OUT_COL + col],
                acc);
        }


        /*
         * Scalar tail for OUT_COL not divisible by 8.
         */
        for (; col < OUT_COL; col++)
        {
            _Float16 acc = (_Float16)0.0f;

            for (uint32_t i = 0U; i < 3U; i++)
            {
                const uint32_t k =
                    (row * STRIDE + i) * INP_COL +
                    col * STRIDE;

                const uint32_t w =
                    i * 3U;

                acc +=
                    (_Float16)Kernel[w + 0U] *
                    (_Float16)In_Img[k + 0U];

                acc +=
                    (_Float16)Kernel[w + 1U] *
                    (_Float16)In_Img[k + 1U];

                acc +=
                    (_Float16)Kernel[w + 2U] *
                    (_Float16)In_Img[k + 2U];
            }

            Out_Img[row * OUT_COL + col] =
                (OUT_TYPE)acc;
        }
    }
}
#endif

#elif (FILT_WIN == 5)

/* ================================================================
 * 5x5 FP16 MVE convolution
 *
 * Each filter row contains 5 valid FP16 elements.
 * MVE has 8 FP16 lanes, so only the first 5 lanes are active.
 * ================================================================ */

#ifdef TL_CONV_PER_PIXEL /* was: #if 1 (the only change in this file) */
__attribute__((noinline, noclone))
void conv_mve(
    const INP_TYPE *__restrict In_Img,
    OUT_TYPE *__restrict Out_Img,
    const FIL_TYPE *__restrict Kernel)
{
    /*
     * Predicate:
     *
     * [1 1 1 1 1 0 0 0]
     */
    const mve_pred16_t p =
        vctp16q(5U);

    for (uint32_t row = 0U; row < OUT_ROW; row++)
    {
        for (uint32_t col = 0U; col < OUT_COL; col++)
        {
            float16x8_t vacc =
                vdupq_n_f16((float16_t)0.0f);

            /*
             * 5 filter rows.
             *
             * Each iteration performs 5 useful MACs.
             */
            for (uint32_t i = 0U; i < 5U; i++)
            {
                const uint32_t k =
                    (row * STRIDE + i) * INP_COL +
                    (col * STRIDE);

                const uint32_t w =
                    i * 5U;

                /*
                 * vin:
                 * [d0 d1 d2 d3 d4 0 0 0]
                 *
                 * vker:
                 * [k0 k1 k2 k3 k4 0 0 0]
                 */
                const float16x8_t vin =
                    vldrhq_z_f16(
                        (const float16_t *)&In_Img[k],
                        p);

                const float16x8_t vker =
                    vldrhq_z_f16(
                        (const float16_t *)&Kernel[w],
                        p);

                vacc = vfmaq_m_f16(
                    vacc,
                    vin,
                    vker,
                    p);
            }

            /*
             * Horizontal reduction.
             */
            float16_t acc = (float16_t)0.0f;

            acc += vgetq_lane_f16(vacc, 0);
            acc += vgetq_lane_f16(vacc, 1);
            acc += vgetq_lane_f16(vacc, 2);
            acc += vgetq_lane_f16(vacc, 3);
            acc += vgetq_lane_f16(vacc, 4);
            acc += vgetq_lane_f16(vacc, 5);
            acc += vgetq_lane_f16(vacc, 6);
            acc += vgetq_lane_f16(vacc, 7);

            Out_Img[row * OUT_COL + col] =
                (OUT_TYPE)acc;
        }
    }
}

#else // In this scenario, the vec_flag must be false in the data_generator

__attribute__((noinline, noclone))
void conv_mve(
    const INP_TYPE *__restrict In_Img,
    OUT_TYPE *__restrict Out_Img,
    const FIL_TYPE *__restrict Kernel)
{
    for (uint32_t row = 0U; row < OUT_ROW; row++)
    {
        uint32_t col = 0U;

        /*
         * Process 8 output pixels at the same time.
         */
        for (; (col + 7U) < OUT_COL; col += 8U)
        {
            float16x8_t acc =
                vdupq_n_f16((float16_t)0.0f);

            /*
             * ====================================================
             * Kernel row 0
             * ====================================================
             */
            const uint32_t input_row0 =
                (row + 0U) * INP_COL + col;

            float16x8_t in;

            in = vld1q_f16(
                (const float16_t *)&In_Img[input_row0 + 0U]);

            acc = vfmaq_n_f16(
                acc,
                in,
                (float16_t)Kernel[0U]);


            in = vld1q_f16(
                (const float16_t *)&In_Img[input_row0 + 1U]);

            acc = vfmaq_n_f16(
                acc,
                in,
                (float16_t)Kernel[1U]);


            in = vld1q_f16(
                (const float16_t *)&In_Img[input_row0 + 2U]);

            acc = vfmaq_n_f16(
                acc,
                in,
                (float16_t)Kernel[2U]);


            in = vld1q_f16(
                (const float16_t *)&In_Img[input_row0 + 3U]);

            acc = vfmaq_n_f16(
                acc,
                in,
                (float16_t)Kernel[3U]);


            in = vld1q_f16(
                (const float16_t *)&In_Img[input_row0 + 4U]);

            acc = vfmaq_n_f16(
                acc,
                in,
                (float16_t)Kernel[4U]);


            /*
             * ====================================================
             * Kernel row 1
             * ====================================================
             */
            const uint32_t input_row1 =
                (row + 1U) * INP_COL + col;

            in = vld1q_f16(
                (const float16_t *)&In_Img[input_row1 + 0U]);

            acc = vfmaq_n_f16(
                acc,
                in,
                (float16_t)Kernel[5U]);


            in = vld1q_f16(
                (const float16_t *)&In_Img[input_row1 + 1U]);

            acc = vfmaq_n_f16(
                acc,
                in,
                (float16_t)Kernel[6U]);


            in = vld1q_f16(
                (const float16_t *)&In_Img[input_row1 + 2U]);

            acc = vfmaq_n_f16(
                acc,
                in,
                (float16_t)Kernel[7U]);


            in = vld1q_f16(
                (const float16_t *)&In_Img[input_row1 + 3U]);

            acc = vfmaq_n_f16(
                acc,
                in,
                (float16_t)Kernel[8U]);


            in = vld1q_f16(
                (const float16_t *)&In_Img[input_row1 + 4U]);

            acc = vfmaq_n_f16(
                acc,
                in,
                (float16_t)Kernel[9U]);


            /*
             * ====================================================
             * Kernel row 2
             * ====================================================
             */
            const uint32_t input_row2 =
                (row + 2U) * INP_COL + col;

            in = vld1q_f16(
                (const float16_t *)&In_Img[input_row2 + 0U]);

            acc = vfmaq_n_f16(
                acc,
                in,
                (float16_t)Kernel[10U]);


            in = vld1q_f16(
                (const float16_t *)&In_Img[input_row2 + 1U]);

            acc = vfmaq_n_f16(
                acc,
                in,
                (float16_t)Kernel[11U]);


            in = vld1q_f16(
                (const float16_t *)&In_Img[input_row2 + 2U]);

            acc = vfmaq_n_f16(
                acc,
                in,
                (float16_t)Kernel[12U]);


            in = vld1q_f16(
                (const float16_t *)&In_Img[input_row2 + 3U]);

            acc = vfmaq_n_f16(
                acc,
                in,
                (float16_t)Kernel[13U]);


            in = vld1q_f16(
                (const float16_t *)&In_Img[input_row2 + 4U]);

            acc = vfmaq_n_f16(
                acc,
                in,
                (float16_t)Kernel[14U]);


            /*
             * ====================================================
             * Kernel row 3
             * ====================================================
             */
            const uint32_t input_row3 =
                (row + 3U) * INP_COL + col;

            in = vld1q_f16(
                (const float16_t *)&In_Img[input_row3 + 0U]);

            acc = vfmaq_n_f16(
                acc,
                in,
                (float16_t)Kernel[15U]);


            in = vld1q_f16(
                (const float16_t *)&In_Img[input_row3 + 1U]);

            acc = vfmaq_n_f16(
                acc,
                in,
                (float16_t)Kernel[16U]);


            in = vld1q_f16(
                (const float16_t *)&In_Img[input_row3 + 2U]);

            acc = vfmaq_n_f16(
                acc,
                in,
                (float16_t)Kernel[17U]);


            in = vld1q_f16(
                (const float16_t *)&In_Img[input_row3 + 3U]);

            acc = vfmaq_n_f16(
                acc,
                in,
                (float16_t)Kernel[18U]);


            in = vld1q_f16(
                (const float16_t *)&In_Img[input_row3 + 4U]);

            acc = vfmaq_n_f16(
                acc,
                in,
                (float16_t)Kernel[19U]);


            /*
             * ====================================================
             * Kernel row 4
             * ====================================================
             */
            const uint32_t input_row4 =
                (row + 4U) * INP_COL + col;

            in = vld1q_f16(
                (const float16_t *)&In_Img[input_row4 + 0U]);

            acc = vfmaq_n_f16(
                acc,
                in,
                (float16_t)Kernel[20U]);


            in = vld1q_f16(
                (const float16_t *)&In_Img[input_row4 + 1U]);

            acc = vfmaq_n_f16(
                acc,
                in,
                (float16_t)Kernel[21U]);


            in = vld1q_f16(
                (const float16_t *)&In_Img[input_row4 + 2U]);

            acc = vfmaq_n_f16(
                acc,
                in,
                (float16_t)Kernel[22U]);


            in = vld1q_f16(
                (const float16_t *)&In_Img[input_row4 + 3U]);

            acc = vfmaq_n_f16(
                acc,
                in,
                (float16_t)Kernel[23U]);


            in = vld1q_f16(
                (const float16_t *)&In_Img[input_row4 + 4U]);

            acc = vfmaq_n_f16(
                acc,
                in,
                (float16_t)Kernel[24U]);


            /*
             * acc contains 8 complete output pixels:
             *
             * lane 0 -> Out[row][col + 0]
             * lane 1 -> Out[row][col + 1]
             * ...
             * lane 7 -> Out[row][col + 7]
             */
            vst1q_f16(
                (float16_t *)&Out_Img[row * OUT_COL + col],
                acc);
        }


        /*
         * Scalar tail for remaining output columns.
         */
        for (; col < OUT_COL; col++)
        {
            _Float16 acc = (_Float16)0.0f;

            for (uint32_t i = 0U; i < 5U; i++)
            {
                const uint32_t k =
                    (row + i) * INP_COL + col;

                const uint32_t w =
                    i * 5U;

                acc +=
                    (_Float16)Kernel[w + 0U] *
                    (_Float16)In_Img[k + 0U];

                acc +=
                    (_Float16)Kernel[w + 1U] *
                    (_Float16)In_Img[k + 1U];

                acc +=
                    (_Float16)Kernel[w + 2U] *
                    (_Float16)In_Img[k + 2U];

                acc +=
                    (_Float16)Kernel[w + 3U] *
                    (_Float16)In_Img[k + 3U];

                acc +=
                    (_Float16)Kernel[w + 4U] *
                    (_Float16)In_Img[k + 4U];
            }

            Out_Img[row * OUT_COL + col] =
                (OUT_TYPE)acc;
        }
    }
}
#endif
#else

#error "conv_mve currently supports only FILT_WIN == 3 or FILT_WIN == 5"

#endif


#else // SCALAR VERSION

#if (FILT_WIN == 3)

/* ================================================================
 * 3x3 scalar convolution
 * ================================================================ */

__attribute__((noinline, noclone))
void conv_scalar(
    const INP_TYPE *__restrict In_Img,
    OUT_TYPE *__restrict Out_Img,
    const FIL_TYPE *__restrict Kernel)
{
    for (uint32_t row = 0U; row < OUT_ROW; row++)
    {
        for (uint32_t col = 0U; col < OUT_COL; col++)
        {
            S_OUT_TYPE acc = (S_OUT_TYPE)0;

            /*
             * Process one kernel row at a time.
             *
             * The three columns of the 3x3 kernel are
             * manually unrolled.
             */
            for (uint32_t i = 0U; i < 3U; i++)
            {
                const uint32_t k =
                    (row * STRIDE + i) * INP_COL +
                    (col * STRIDE);

                const uint32_t w = i * 3U;

                const INP_TYPE data0 = In_Img[k + 0U];
                const INP_TYPE data1 = In_Img[k + 1U];
                const INP_TYPE data2 = In_Img[k + 2U];

                const FIL_TYPE coeff0 = Kernel[w + 0U];
                const FIL_TYPE coeff1 = Kernel[w + 1U];
                const FIL_TYPE coeff2 = Kernel[w + 2U];

                acc += (S_OUT_TYPE)coeff0 * (S_OUT_TYPE)data0;
                acc += (S_OUT_TYPE)coeff1 * (S_OUT_TYPE)data1;
                acc += (S_OUT_TYPE)coeff2 * (S_OUT_TYPE)data2;
            }

            Out_Img[row * OUT_COL + col] = acc;
        }
    }
}


#elif (FILT_WIN == 5)

/* ================================================================
 * 5x5 scalar convolution
 * ================================================================ */

__attribute__((noinline, noclone))
void conv_scalar(
    const INP_TYPE *__restrict In_Img,
    OUT_TYPE *__restrict Out_Img,
    const FIL_TYPE *__restrict Kernel)
{
    for (uint32_t row = 0U; row < OUT_ROW; row++)
    {

        for (uint32_t col = 0U; col < OUT_COL; col++)
        {
        	S_OUT_TYPE acc = (S_OUT_TYPE)0;

            /*
             * Process one kernel row at a time.
             *
             * The five columns of the 5x5 kernel are
             * manually unrolled.
             */
            for (uint32_t i = 0U; i < 5U; i++)
            {
                const uint32_t k =
                    (row * STRIDE + i) * INP_COL +
                    (col * STRIDE);

                const uint32_t w = i * 5U;

                const INP_TYPE data0 = In_Img[k + 0U];
                const INP_TYPE data1 = In_Img[k + 1U];
                const INP_TYPE data2 = In_Img[k + 2U];
                const INP_TYPE data3 = In_Img[k + 3U];
                const INP_TYPE data4 = In_Img[k + 4U];

                const FIL_TYPE coeff0 = Kernel[w + 0U];
                const FIL_TYPE coeff1 = Kernel[w + 1U];
                const FIL_TYPE coeff2 = Kernel[w + 2U];
                const FIL_TYPE coeff3 = Kernel[w + 3U];
                const FIL_TYPE coeff4 = Kernel[w + 4U];

                acc += (S_OUT_TYPE)coeff0 * (S_OUT_TYPE)data0;
                acc += (S_OUT_TYPE)coeff1 * (S_OUT_TYPE)data1;
                acc += (S_OUT_TYPE)coeff2 * (S_OUT_TYPE)data2;
                acc += (S_OUT_TYPE)coeff3 * (S_OUT_TYPE)data3;
                acc += (S_OUT_TYPE)coeff4 * (S_OUT_TYPE)data4;
            }

            Out_Img[row * OUT_COL + col] = acc;
        }
    }
}


#else

/* ================================================================
 * Generic scalar convolution
 * ================================================================ */

__attribute__((noinline, noclone))
void conv_scalar(
    const INP_TYPE *__restrict In_Img,
    OUT_TYPE *__restrict Out_Img,
    const FIL_TYPE *__restrict Kernel)
{
    for (uint32_t row = 0U; row < OUT_ROW; row++)
    {
        for (uint32_t col = 0U; col < OUT_COL; col++)
        {
            S_OUT_TYPE acc = (S_OUT_TYPE)0;

            const uint32_t input_base =
                (row * STRIDE) * INP_COL +
                (col * STRIDE);

            for (uint32_t i = 0U; i < FILT_WIN; i++)
            {
                const uint32_t input_row =
                    input_base + i * INP_COL;

                const uint32_t kernel_row =
                    i * FILT_WIN;

                for (uint32_t j = 0U; j < FILT_WIN; j++)
                {
                    const INP_TYPE data =
                        In_Img[input_row + j];

                    const FIL_TYPE coeff =
                        Kernel[kernel_row + j];

                    acc += (S_OUT_TYPE)coeff * (S_OUT_TYPE)data;
                }
            }

            Out_Img[row * OUT_COL + col] = acc;
        }
    }
}

#endif
#endif


#if !defined(VEC) && fmt_INP == FP32 && fmt_FIL == FP32 && fmt_OUT == FP32
/* Match the FP16 algorithm selected by the same TL_CONV_PER_PIXEL flag. */
__attribute__((noinline, noclone))
void conv_mve_f32(const float *restrict input, float *restrict output,
                  const float *restrict kernel)
{
#if FILT_WIN == 5 && defined(TL_CONV_PER_PIXEL)
    /* As in FP16 per-pixel mode, vectorize the filter-row reduction.
     * Each row has four full lanes and one remaining coefficient. */
    const mve_pred16_t tail = vctp32q(1U);
    for (uint32_t row = 0U; row < OUT_ROW; ++row)
        for (uint32_t col = 0U; col < OUT_COL; ++col)
        {
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (uint32_t r = 0U; r < FILT_WIN; ++r)
            {
                const float *x = input + (row * STRIDE + r) * INP_COL
                                       + col * STRIDE;
                const float *h = kernel + r * FILT_WIN;
                acc = vfmaq_f32(acc, vld1q_f32(x), vld1q_f32(h));
                acc = vfmaq_m_f32(acc, vldrwq_z_f32(x + 4, tail),
                                  vldrwq_z_f32(h + 4, tail), tail);
            }
            float lanes[4];
            vst1q_f32(lanes, acc);
            output[row * OUT_COL + col] =
                ((lanes[0] + lanes[1]) + lanes[2]) + lanes[3];
        }
#else
    /* Output-parallel FP16 mode processes eight pixels; FP32 processes four.
     * Consecutive lanes represent adjacent output pixels when stride is 1. */
    for (uint32_t row = 0U; row < OUT_ROW; ++row)
    {
        uint32_t col = 0U;
#if STRIDE == 1
        for (; col + 4U <= OUT_COL; col += 4U)
        {
            float32x4_t acc = vdupq_n_f32(0.0f);
            #pragma GCC unroll 5
            for (uint32_t r = 0U; r < FILT_WIN; ++r)
            {
                const float *x = input + (row + r) * INP_COL + col;
                #pragma GCC unroll 5
                for (uint32_t k = 0U; k < FILT_WIN; ++k)
                    acc = vfmaq_n_f32(acc, vld1q_f32(x + k),
                                      kernel[r * FILT_WIN + k]);
            }
            vst1q_f32(output + row * OUT_COL + col, acc);
        }
#endif
        /* Tail (or arbitrary stride): use the same scalar computation. */
        for (; col < OUT_COL; ++col)
        {
            float sum = 0.0f;
            for (uint32_t r = 0U; r < FILT_WIN; ++r)
                for (uint32_t k = 0U; k < FILT_WIN; ++k)
                    sum += input[(row * STRIDE + r) * INP_COL
                                 + col * STRIDE + k] * kernel[r * FILT_WIN + k];
            output[row * OUT_COL + col] = sum;
        }
    }
#endif
}
#endif
