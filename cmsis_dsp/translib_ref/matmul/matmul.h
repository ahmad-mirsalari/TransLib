#ifndef MATMUL_H
#define MATMUL_H

#include <stdint.h>
#include <arm_mve.h>

#define FP16 16
#define FP32 32

#ifdef vec
#define VEC
#endif
/*
 * Matrix A type
 */
#ifndef fmt_A
#define fmt_A FP32
#endif

#if fmt_A == FP16
typedef float16_t MA_TYPE;
#elif fmt_A == FP32
typedef float MA_TYPE;
#else
#error "fmt_A must be FP16 or FP32"
#endif

/*
 * Matrix B type
 */
#ifndef fmt_B
#define fmt_B FP32
#endif

#if fmt_B == FP16
typedef float16_t MB_TYPE;
#elif fmt_B == FP32
typedef float MB_TYPE;
#else
#error "fmt_B must be FP16 or FP32"
#endif

/*
 * Output matrix type
 */
#ifndef fmt_OUT
#define fmt_OUT FP32
#endif

#if fmt_OUT == FP16
typedef float16_t OUT_TYPE;
typedef _Float16 S_OUT_TYPE;
#elif fmt_OUT == FP32
typedef float OUT_TYPE;
typedef float S_OUT_TYPE;
#else
#error "fmt_OUT must be FP16 or FP32"
#endif

#ifndef VEC

void matmul(
    const MA_TYPE *a,
    const MB_TYPE *b,
    OUT_TYPE *c);
#else
/*
 * The current MVE implementation supports only:
 *
 * A   = FP16
 * B   = FP16
 * OUT = FP16
 */

void transpose_b_f16(
    const MB_TYPE *b,
    MB_TYPE *bt);

void matmul_f16_mve(
    const MA_TYPE *a,
    const MB_TYPE *bt,
    OUT_TYPE *c);

#endif

#endif /* MATMUL_H */
