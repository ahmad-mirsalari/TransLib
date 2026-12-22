#ifndef CONV_H
#define CONV_H

#include <stdint.h>
#include <arm_mve.h>

#define FP16 16
#define FP32 32

#ifdef vec
#define VEC // use vectorization
#endif
/*
 * Input type
 */
#ifndef fmt_INP
#define fmt_INP FP32
#endif

#if fmt_INP == FP16
typedef float16_t INP_TYPE;
#elif fmt_INP == FP32
typedef float INP_TYPE;
#else
#error "fmt_INP must be FP16 or FP32"
#endif


/*
 * Filter type
 */
#ifndef fmt_FIL
#define fmt_FIL FP32
#endif

#if fmt_FIL == FP16
typedef float16_t FIL_TYPE;
#elif fmt_FIL == FP32
typedef float FIL_TYPE;
#else
#error "fmt_FIL must be FP16 or FP32"
#endif


/*
 * Output / scalar accumulation type
 */
#ifndef fmt_OUT
#define fmt_OUT FP32
#endif

#if fmt_OUT == FP16

typedef float16_t OUT_TYPE;

/*
 * Scalar FP16 arithmetic type.
 *
 * Using _Float16 here is useful when you explicitly want
 * scalar FP16 arithmetic rather than MVE vector types.
 */
typedef _Float16 S_OUT_TYPE;

#elif fmt_OUT == FP32

typedef float OUT_TYPE;
typedef float S_OUT_TYPE;

#else
#error "fmt_OUT must be FP16 or FP32"
#endif

#ifdef VEC
/*
 * Vectorized convolution
 */
void conv_mve(
    const INP_TYPE *__restrict In_Img,
    OUT_TYPE *__restrict Out_Img,
    const FIL_TYPE *__restrict Kernel);

#else
/*
 * Scalar convolution
 *
 * ROW, COL, STRIDE, INPUT_CL and FILT_WIN are expected
 * to be compile-time constants defined elsewhere,
 * for example in matrix_data.h.
 */
void conv_scalar(
    const INP_TYPE *__restrict In_Img,
    OUT_TYPE *__restrict Out_Img,
    const FIL_TYPE *__restrict Kernel);

#endif
#endif /* CONV_H */
