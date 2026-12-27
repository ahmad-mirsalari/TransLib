/*
 * K-MEANS: 160 objects x 32 coordinates, 9 clusters.
 *
 * CMSIS-DSP has no K-Means, so this is a COMPOSITION: same algorithm and
 * stopping rule as TransLib, with arm_euclidean_distance (assignment),
 * arm_add (accumulation) and arm_scale (centroid update). Note that
 * arm_euclidean_distance also computes a square root that is not needed.
 */
#include "bench_prec.h"
#if PREC16
#define fmt_INP 16
#define fmt_FIL 16
#define fmt_OUT 16
#define vec
#define TL_NAME "TransLib FP16 MVE"
#else
#define fmt_INP 32
#define fmt_FIL 32
#define fmt_OUT 32
#define TL_NAME "TransLib FP32 scalar"
#endif
#define newClusters         FN(km_new_clusters)
#define newClusterSize      FN(km_new_cluster_size)
#define clustersData        FN(km_clusters_data)
#define clusters            FN(km_clusters)
#define objects_run         FN(km_objects_run)
#define objects             FN(km_objects)
#define membership          FN(km_membership)
#define delta               FN(km_delta)
#define loop                FN(km_loop)
#define check               FN(km_check)
#define initialize_inputs   FN(tl_km_initialize_inputs)
#define kmeans_init         FN(tl_km_init)
#define kmeans_scalar       FN(tl_kmeans)
#define check_kmeans_result FN(tl_km_check_result)
#include "../translib_ref/kmeans/kmeans.c"

static void prepare(void)
{
    initialize_inputs();
    kmeans_init();
}
static void run_translib(void) { (void)kmeans_scalar(); }

static void run_cmsis(void)
{
    uint32_t changed;
    do
    {
        changed = 0U;
        for (uint32_t i = 0U; i < N_OBJECTS; i++)
        {
            int best = 0;
            real_t best_d = FN(arm_euclidean_distance)(objects_run[i],
                                                       clusters[0], N_COORDS);
            for (int c = 1; c < N_CLUSTERS; c++)
            {
                const real_t d = FN(arm_euclidean_distance)(
                    objects_run[i], clusters[c], N_COORDS);
                if (d < best_d) { best_d = d; best = c; }
            }
            if (membership[i] != best) changed++;
            membership[i] = best;
            newClusterSize[best]++;
            FN(arm_add)(newClusters[best], objects_run[i], newClusters[best],
                        N_COORDS);
        }
        for (uint32_t c = 0U; c < N_CLUSTERS; c++)
        {
            if (newClusterSize[c] > 0)
                FN(arm_scale)(newClusters[c],
                              (real_t)(1.0f / (float)newClusterSize[c]),
                              clusters[c], N_COORDS);
            FN(arm_fill)(0.0f, newClusters[c], N_COORDS);
            newClusterSize[c] = 0;
        }
        loop++;
    } while (((float)changed / (float)N_OBJECTS > (float)THRESHOLD) &&
             (loop < MAX_ITERATIONS));
}
static float out(uint32_t i) { return (float)clustersData[i]; }

const bench_case_t FN(cases_kmeans)[2] = {
    {"KMEANS", TL_NAME, N_CLUSTERS * N_COORDS, 0U, prepare, run_translib, out},
    {"KMEANS", CMSIS_NAME " (composed)", N_CLUSTERS * N_COORDS, 0U, prepare,
     run_cmsis, out},
};

#if !PREC16
static void run_f32_mve(void) { (void)kmeans_mve_f32(); }
const bench_case_t case_kmeans_f32_mve = {
    "KMEANS", "TransLib FP32 MVE", N_CLUSTERS * N_COORDS, 0U,
    prepare, run_f32_mve, out,
};
#endif
