/*
 * SVM inference, 180 samples x 30 features (breast-cancer dataset).
 *   linear -> arm_svm_linear_predict   RBF -> arm_svm_rbf_predict
 *
 * TransLib stores the linear model as one weight vector, i.e. one support
 * vector with dual coefficient 1. For RBF, TransLib uses the fast exponential
 * of [Schraudolph] while CMSIS-DSP uses its own vectorized exponential.
 */
#include "bench_prec.h"
#define FABRIC
#define FIXED
#define NUM_CORES 1
#if PREC16
#define FP16
#define TL_NAME "TransLib FP16 scalar"
#else
#define FP32
#define TL_NAME "TransLib FP32 scalar"
#endif
#ifdef SVM_USE_LINEAR
#define SVM_SFX CAT(_lin, SFX)
#else
#define SVM_SFX CAT(_rbf, SFX)
#endif
#define SV(name) CAT(name, SVM_SFX)
#define plp_SVM_linear   SV(tl_svm_linear)
#define plp_SVM_RBF      SV(tl_svm_rbf)
#define fastexp_gist     SV(tl_fastexp)
#define fastexp_gist_f16 SV(tl_fastexp16)
#define data_model       SV(svm_data_model)
#define sv_coef          SV(svm_sv_coef)
#define bias             SV(svm_bias)
#include "../translib_ref/svm/plp_SVM_predict.c"
#ifdef SVM_USE_LINEAR
#include "../translib_ref/svm/modelSVM_linear.h"
#define N_SV 1U
#define SVM_FN(stage) CAT(arm_svm_linear_##stage, SFX)
#define SVM_INSTANCE CAT(arm_svm_linear_instance, SFX)
#define SVM_KERNEL "SVM-linear"
#define SVM_CASES FN(cases_svm_lin)
#else
#include "../translib_ref/svm/modelSVM_rbf.h"
#define N_SV ((uint32_t)COEF_DIM_)
#define SVM_FN(stage) CAT(arm_svm_rbf_##stage, SFX)
#define SVM_INSTANCE CAT(arm_svm_rbf_instance, SFX)
#define SVM_KERNEL "SVM-RBF"
#define SVM_CASES FN(cases_svm_rbf)
#endif

static const int32_t svm_classes[2] = {0, 1};
static int pred[SVS_];
static svm_model model;
static SVM_INSTANCE svm;
#ifdef SVM_USE_LINEAR
static const real_t dual_one[1] = {1.0f};
#endif

static void prepare(void)
{
    model.KERNEL_TYPE = KERNEL_TYPE_;
    model.GAMMA1 = GAMMA1_;
    model.SVS = SVS_;
    model.COEF_DIM = COEF_DIM_;
    model.F_DIM = F_DIM_;
    model.N_CLASS = N_CLASS_;
    model.N_DEC_VALUES = N_DEC_VALUES_;
#ifdef SVM_USE_LINEAR
    SVM_FN(init)(&svm, N_SV, F_DIM_, (real_t)bias[0], dual_one,
                 (const real_t *)sv_coef, svm_classes);
#else
    SVM_FN(init)(&svm, N_SV, F_DIM_, (real_t)bias[0], (const real_t *)sv_coef,
                 (const real_t *)X_ref, svm_classes, (real_t)GAMMA1_);
#endif
    for (uint32_t i = 0U; i < SVS_; i++) pred[i] = -1;
}
static void run_translib(void)
{
#ifdef SVM_USE_LINEAR
    plp_SVM_linear(model, data_model, pred, sv_coef, bias);
#else
    plp_SVM_RBF(model, data_model, sv_coef, bias, X_ref, pred);
#endif
}
static void run_cmsis(void)
{
    for (uint32_t i = 0U; i < SVS_; i++)
        SVM_FN(predict)(&svm, (const real_t *)&data_model[i * F_DIM_],
                        (int32_t *)&pred[i]);
}
static float out(uint32_t i) { return (float)pred[i]; }

const bench_case_t SVM_CASES[2] = {
    {SVM_KERNEL, TL_NAME, SVS_, 1U, prepare, run_translib, out},
    {SVM_KERNEL, CMSIS_NAME, SVS_, 1U, prepare, run_cmsis, out},
};
