/* Included by each kernel template after PREC16 is set to 0 or 1. */
#ifndef BENCH_PREC_H
#define BENCH_PREC_H
#include "bench.h"
#include "arm_math.h"
#include "arm_math_f16.h"

#define CAT_(a, b) a##b
#define CAT(a, b) CAT_(a, b)

#if PREC16
typedef float16_t real_t;
#define SFX _f16
#define CMSIS_NAME "CMSIS-DSP FP16"
#else
typedef float32_t real_t;
#define SFX _f32
#define CMSIS_NAME "CMSIS-DSP FP32"
#endif
#define FN(name) CAT(name, SFX) /* arm_fir -> arm_fir_f16 / arm_fir_f32 */
#endif
