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
#include "flags.h"

#ifdef VEC

__attribute__((noinline, noclone))
void convolve_mve(
    const INP_TYPE * __restrict Signal,
    const FIL_TYPE * __restrict Filter,
    int FilterLength,
    OUT_TYPE * __restrict Output,
    int SignalLength)
{
    int i;
    int j;

#ifndef REVERSED
    /*
     * Used only when the filter is stored in its original order.
     *
     * The gather load will read:
     *
     *   7, 6, 5, 4, 3, 2, 1, 0
     *
     * from each group of 8 coefficients.
     */
    const uint16x8_t reverse_offsets =
    {
        7U, 6U, 5U, 4U,
        3U, 2U, 1U, 0U
    };
#endif

    for (i = 0;
         i < SignalLength - FilterLength;
         i++)
    {
        /*
         * Eight independent FP16 accumulators.
         */
        float16x8_t acc =
            vdupq_n_f16((float16_t)0.0f);

        /*
         * ============================================================
         * Main vector loop
         * ============================================================
         *
         * Process 8 FIR taps per iteration.
         */
#pragma GCC unroll 8
        for (j = 0;
             j <= FilterLength - 8;
             j += 8)
        {
            /*
             * Signal is always contiguous:
             *
             *   Signal[i+j+0]
             *   Signal[i+j+1]
             *   ...
             *   Signal[i+j+7]
             */
            const float16x8_t signal_vec =
                vld1q_f16(
                    (const float16_t *)&Signal[i + j]);
#ifdef REVERSED

            /*
             * Filter is already reversed by the data generator.
             *
             * Therefore:
             *
             * Filter[j+0] corresponds to the original
             * Filter[FilterLength-1-j]
             *
             * Filter[j+1] corresponds to the original
             * Filter[FilterLength-2-j]
             *
             * ...
             *
             * So a normal contiguous vector load is sufficient.
             */
            const float16x8_t filter_vec =
                vld1q_f16(
                    (const float16_t *)&Filter[j]);

#else

            /*
             * Original filter layout.
             *
             * Point to the beginning of the current
             * 8-coefficient block.
             */
            const float16_t *filter_base =
                (const float16_t *)
                &Filter[FilterLength - 8 - j];

            /*
             * Gather the coefficients in reverse order:
             *
             * Filter[FilterLength-1-j]
             * Filter[FilterLength-2-j]
             * ...
             * Filter[FilterLength-8-j]
             */
            const float16x8_t filter_vec =
                vldrhq_gather_shifted_offset_f16(
                    filter_base,
                    reverse_offsets);

#endif


            /*
             * Eight parallel FP16 MAC operations.
             */
            acc =
                vfmaq_f16(
                    acc,
                    signal_vec,
                    filter_vec);
        }

        /*
         * ============================================================
         * Preserve generator reduction order
         * ============================================================
         *
         * Store the eight vector accumulator lanes.
         *
         * The leftover contributions will first be added
         * to lane 0.
         */
        float16_t acc_lanes[8];

        vst1q_f16(
            acc_lanes,
            acc);

              /*
                 * ============================================================
                 * Scalar leftovers
                 * ============================================================
                 *
                 * The generator adds leftover products to temp[0],
                 * therefore we add them to acc_lanes[0].
                 */

                for (; j < FilterLength; j++)
                {
        #ifdef REVERSED

                    /*
                     * Filter is already reversed.
                     *
                     * Thus the coefficient corresponding to Signal[i+j]
                     * is simply Filter[j].
                     */
                    acc_lanes[0] +=
                        Signal[i + j] *
                        Filter[j];

        #else

                    /*
                     * Original filter layout.
                     */
                    acc_lanes[0] +=
                        Signal[i + j] *
                        Filter[FilterLength - 1 - j];

        #endif
                }

                /*
                 * ============================================================
                 * Sequential reduction
                 * ============================================================
                 *
                 * Match the data generator:
                 *
                 *     acc = 0
                 *
                 *     for k in range(8):
                 *         acc += temp[k]
                 *
                 * Therefore the summation order is:
                 *
                 *     lane 0
                 *     lane 1
                 *     lane 2
                 *     ...
                 *     lane 7
                 */
                float16_t sum =
                    (float16_t)0.0f;

                for (int k = 0; k < 8; k++)
                {
                    sum += acc_lanes[k];
                }

                Output[i] =
                    (OUT_TYPE)sum;
    }
}


#else // SCALAR VERSION

__attribute__((noinline, noclone))
void convolve_scalar(
    const INP_TYPE * __restrict Signal,
    const FIL_TYPE * __restrict Filter,
    int FilterLength,
    OUT_TYPE * __restrict Output,
    int SignalLength)
{
    int i, j;
    S_OUT_TYPE sum;


    for (i = 0; i < SignalLength - FilterLength; i++)
    {
        sum = (S_OUT_TYPE)0;

        /*
         * Unroll factor = 2.
         *
         * Process:
         *   Signal[i+j]   * Filter[FilterLength-1-j]
         *   Signal[i+j+1] * Filter[FilterLength-2-j]
         */
#pragma GCC unroll 32
        for (j = 0;
             j < (FilterLength);
             j += 1)
        {
            sum +=
                (S_OUT_TYPE)(Signal[i + j] *
                Filter[FilterLength - 1 - j]);

//            sum +=(S_OUT_TYPE)(
//                Signal[i + j + 1] *
//                Filter[FilterLength - 2 - j]);
        }

        /*
         * Handle one remaining filter tap
         * if FilterLength is odd.
         */
//        if (FilterLength & 1)
//        {
//            sum +=
//            		(S_OUT_TYPE)(Signal[i + FilterLength - 1] *
//                Filter[0]);
//        }

        Output[i] = (S_OUT_TYPE)sum;
    }
}

#endif
