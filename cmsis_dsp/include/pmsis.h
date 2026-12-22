/*
 * Minimal stand-in for the PULP pmsis.h, so that the unmodified scalar
 * TransLib sources (SVM, DWT, FFT) compile for Arm.
 */
#ifndef PMSIS_SHIM_H
#define PMSIS_SHIM_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

typedef _Float16 float16;
typedef _Float16 float16alt; /* placeholder: FP16ALT is not built here */

#define PI_L1
#define PI_L2
#define PI_CL_L1
#define pi_core_id() 0
#define pi_cl_team_barrier() ((void)0)

#endif
