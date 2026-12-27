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
    const int out_count = SignalLength - FilterLength;

    int i = 0;

    /*
     * =====================================================
     * Compute 8 output samples simultaneously
     * =====================================================
     */

    for (; i + 7 < out_count; i += 8)
    {
        /*
         * Each accumulator lane represents one output:
         *
         * acc[0] = Output[i+0]
         * acc[1] = Output[i+1]
         * ...
         * acc[7] = Output[i+7]
         */

        float16x8_t acc =
            vdupq_n_f16((float16_t)0.0f);

        #pragma GCC unroll 8
        for (int j = 0; j < FilterLength; j++)
        {
            /*
             * Load 8 consecutive signal samples.
             */

            const float16x8_t signal_vec =
                vld1q_f16(
                    (const float16_t *)&Signal[i + j]);

            /*
             * Load ONE coefficient shared by all 8 lanes.
             */

#ifdef REVERSED
            const float16_t h =
                (float16_t)Filter[j];
#else
            const float16_t h =
                (float16_t)Filter[FilterLength - 1 - j];
#endif

            /*
             * Eight independent FP16 MAC operations:
             *
             * acc[k] += Signal[i+j+k] * h
             */

            acc = vfmaq_n_f16(acc, signal_vec, h);
        }

        /*
         * Store all 8 outputs directly.
         * No horizontal reduction.
         */

        vst1q_f16((float16_t *)&Output[i], acc);
    }

    /*
     * =====================================================
     * Remaining output samples
     * =====================================================
     */

    for (; i < out_count; i++)
    {
        S_OUT_TYPE sum = 0;

        for (int j = 0; j < FilterLength; j++)
        {
#ifdef REVERSED
            sum += (S_OUT_TYPE)(
                Signal[i + j] * Filter[j]);
#else
            sum += (S_OUT_TYPE)(
                Signal[i + j] *
                Filter[FilterLength - 1 - j]);
#endif
        }

        Output[i] = (OUT_TYPE)sum;
    }
}

#else // SCALAR VERSION


//Equivalent to CMSIS-DSP
__attribute__((noinline, noclone))
void convolve_scalar(
    const INP_TYPE * __restrict Signal,
    const FIL_TYPE * __restrict Filter,
    int FilterLength,
    OUT_TYPE * __restrict Output,
    int SignalLength)
{
    const int N_OUT = SignalLength - FilterLength;

    int i = 0;

    /* =====================================================
     * Process 8 output samples simultaneously
     * ===================================================== */

    for (; i + 7 < N_OUT; i += 8)
    {
        S_OUT_TYPE acc0 = 0;
        S_OUT_TYPE acc1 = 0;
        S_OUT_TYPE acc2 = 0;
        S_OUT_TYPE acc3 = 0;
        S_OUT_TYPE acc4 = 0;
        S_OUT_TYPE acc5 = 0;
        S_OUT_TYPE acc6 = 0;
        S_OUT_TYPE acc7 = 0;

        /* Initialize sliding window */
        INP_TYPE s0 = Signal[i + 0];
        INP_TYPE s1 = Signal[i + 1];
        INP_TYPE s2 = Signal[i + 2];
        INP_TYPE s3 = Signal[i + 3];
        INP_TYPE s4 = Signal[i + 4];
        INP_TYPE s5 = Signal[i + 5];
        INP_TYPE s6 = Signal[i + 6];

        const INP_TYPE *pSignal = &Signal[i + 7];

        #pragma GCC unroll 8
        for (int j = 0; j < FilterLength; j++)
        {
            /* Load one coefficient for all 8 outputs */
            const FIL_TYPE h =
                Filter[FilterLength - 1 - j];

            /* Load only one new signal sample */
            const INP_TYPE s7 = *pSignal++;

            /* Eight independent scalar MACs */
            acc0 += (S_OUT_TYPE)(s0 * h);
            acc1 += (S_OUT_TYPE)(s1 * h);
            acc2 += (S_OUT_TYPE)(s2 * h);
            acc3 += (S_OUT_TYPE)(s3 * h);
            acc4 += (S_OUT_TYPE)(s4 * h);
            acc5 += (S_OUT_TYPE)(s5 * h);
            acc6 += (S_OUT_TYPE)(s6 * h);
            acc7 += (S_OUT_TYPE)(s7 * h);

            /* Shift the sliding window */
            s0 = s1;
            s1 = s2;
            s2 = s3;
            s3 = s4;
            s4 = s5;
            s5 = s6;
            s6 = s7;
        }

        /* Store 8 output samples */
        Output[i + 0] = (OUT_TYPE)acc0;
        Output[i + 1] = (OUT_TYPE)acc1;
        Output[i + 2] = (OUT_TYPE)acc2;
        Output[i + 3] = (OUT_TYPE)acc3;
        Output[i + 4] = (OUT_TYPE)acc4;
        Output[i + 5] = (OUT_TYPE)acc5;
        Output[i + 6] = (OUT_TYPE)acc6;
        Output[i + 7] = (OUT_TYPE)acc7;
    }

    /* =====================================================
     * Remaining output samples
     * ===================================================== */

    for (; i < N_OUT; i++)
    {
        S_OUT_TYPE sum = 0;

        #pragma GCC unroll 8
        for (int j = 0; j < FilterLength; j++)
        {
            sum += (S_OUT_TYPE)(
                Signal[i + j] *
                Filter[FilterLength - 1 - j]);
        }

        Output[i] = (OUT_TYPE)sum;
    }
}

#endif


#if !defined(VEC) && fmt_INP == FP32 && fmt_FIL == FP32 && fmt_OUT == FP32
/* Same output-parallel FIR as FP16, but four outputs per vector. */
__attribute__((noinline, noclone))
void convolve_mve_f32(const float *restrict signal, const float *restrict filter,
                      int filter_length, float *restrict output, int signal_length)
{
    const int out_count = signal_length - filter_length;
    int i = 0;
    for (; i + 3 < out_count; i += 4)
    {
        float32x4_t acc = vdupq_n_f32(0.0f);
        #pragma GCC unroll 8
        for (int j = 0; j < filter_length; ++j)
        {
#ifdef REVERSED
            const float h = filter[j];
#else
            const float h = filter[filter_length - 1 - j];
#endif
            acc = vfmaq_n_f32(acc, vld1q_f32(signal + i + j), h);
        }
        vst1q_f32(output + i, acc);
    }
    for (; i < out_count; ++i)
    {
        float sum = 0.0f;
        for (int j = 0; j < filter_length; ++j)
        {
#ifdef REVERSED
            sum += signal[i + j] * filter[j];
#else
            sum += signal[i + j] * filter[filter_length - 1 - j];
#endif
        }
        output[i] = sum;
    }
}
#endif
