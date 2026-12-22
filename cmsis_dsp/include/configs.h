/* Replaces mixed_precision/SVM/configs.h: the kernel is chosen per file. */
#if defined(SVM_USE_LINEAR)
#define LINEAR_KERNEL
#else
#define RBF_KERNEL
#endif
