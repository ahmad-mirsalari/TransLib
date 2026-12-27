/*
 * kmeans.c
 *
 * Scalar K-means implementation for STM32
 */

#include <stdint.h>
#include <stdio.h>
#include <math.h>
#include "arm_mve.h"
#include "kmeans.h"
#include "data_def.h"
#include "out_ref.h"
/*
 * K-means working buffers.
 *
 * Kept close to the original PULP implementation.
 */
OUT_TYPE newClusters[N_CLUSTERS][N_COORDS];

int newClusterSize[N_CLUSTERS];

OUT_TYPE clustersData[N_CLUSTERS * N_COORDS];

OUT_TYPE *clusters[N_CLUSTERS];

INP_TYPE objects_run[N_OBJECTS][N_COORDS];

int membership[N_OBJECTS];

S_OUT_TYPE delta;

int loop;


/*
 * -------------------------------------------------------------
 * Squared Euclidean distance
 * -------------------------------------------------------------
 *
 * Same scalar strategy as the PULP implementation:
 * manual unrolling by 2 + leftover handling.
 */
static __attribute__((always_inline)) inline
S_OUT_TYPE euclid_dist_2(
    const INP_TYPE *__restrict coord1,
    const OUT_TYPE *__restrict coord2)
{

#ifdef VEC
	  int i = 0;

	    float16x8_t acc =
	        vdupq_n_f16((float16_t)0.0f);

	    /*
	     * Process 8 FP16 coordinates per iteration.
	     */
	    for (; i <= N_COORDS - 8; i += 8)
	    {
	        const float16x8_t a =
	            vld1q_f16(
	                (const float16_t *)&coord1[i]);

	        const float16x8_t b =
	            vld1q_f16(
	                (const float16_t *)&coord2[i]);

	        const float16x8_t d =
	            vsubq_f16(a, b);

	        acc =
	            vfmaq_f16(
	                acc,
	                d,
	                d);
	    }

	    /*
	     * Reduce vector accumulator.
	     *
	     * Do the reduction explicitly so the order is
	     * deterministic and easy to compare with the generator.
	     */
	    S_OUT_TYPE ans =
	        (S_OUT_TYPE)vgetq_lane_f16(acc, 0);

	    for (int lane = 1; lane < 8; lane++)
	    {
	        ans +=
	            (S_OUT_TYPE)vgetq_lane_f16(
	                acc,
	                lane);
	    }

	    /*
	     * Handle leftover coordinates.
	     */
	    for (; i < N_COORDS; i++)
	    {
	        const S_OUT_TYPE d =
	            (S_OUT_TYPE)coord1[i] -
	            (S_OUT_TYPE)coord2[i];

	        ans +=
	            d * d;
	    }

	    return ans;
#else
    int i;

    S_OUT_TYPE ans = (S_OUT_TYPE)0.0f;

    S_OUT_TYPE d;
    S_OUT_TYPE d1;


    /*
     * Process two coordinates per iteration.
     */
//#pragma GCC unroll 16
    for (i = 0; i < (N_COORDS & ~1); i += 2)
    {
        const INP_TYPE a = coord1[i];
        const INP_TYPE a1 = coord1[i + 1];
        const OUT_TYPE b = coord2[i];
        const OUT_TYPE b1 = coord2[i + 1];


        d = (S_OUT_TYPE)a -(S_OUT_TYPE)b;

        d1 = (S_OUT_TYPE)a1 - (S_OUT_TYPE)b1;


        ans += (S_OUT_TYPE)d * (S_OUT_TYPE)d;

        ans += (S_OUT_TYPE)d1 * (S_OUT_TYPE)d1;
    }


    /*
     * Handle leftover coordinate when N_COORDS is odd.
     */
    if (N_COORDS & 1)
    {
        const INP_TYPE a =
            coord1[N_COORDS - 1];

        const OUT_TYPE b =
            coord2[N_COORDS - 1];


        d =
            (S_OUT_TYPE)a -
			(S_OUT_TYPE)b;


        ans +=
        		(S_OUT_TYPE)d * (S_OUT_TYPE)d;
    }


    return ans;
#endif
}


/*
 * -------------------------------------------------------------
 * Find nearest cluster
 * -------------------------------------------------------------
 */
static __attribute__((always_inline)) inline
int find_nearest_cluster(
    const INP_TYPE *__restrict object)
{
    int index;
    int i;

    S_OUT_TYPE dist;
    S_OUT_TYPE min_dist;


    /*
     * Start with cluster 0.
     */
    index = 0;

    min_dist =
        euclid_dist_2(
            object,
            clusters[0]);


    /*
     * Check remaining clusters.
     */
    for (i = 1; i < N_CLUSTERS; i++)
    {
        dist =
            euclid_dist_2(
                object,
                clusters[i]);

        if (dist< min_dist)
        {
            min_dist = dist;
            index = i;
        }
    }


    return index;
}

__attribute__((noinline, noclone))
void initialize_inputs(void)
{
    for (int i = 0; i < N_OBJECTS; i++)
    {
        for (int j = 0; j < N_COORDS; j++)
        {
            objects_run[i][j] = objects[i][j];
        }
    }

    /*
     * Prevent compiler assumptions across this point.
     */
    __asm volatile("" : : : "memory");
}
/*
 * -------------------------------------------------------------
 * Initialize K-means
 * -------------------------------------------------------------
 *
 * Call this BEFORE the cycle/energy measurement.
 */
__attribute__((noinline, noclone))
void kmeans_init(void)
{
    int i;
    int j;


    /*
     * Build cluster row pointers.
     */
    clusters[0] =
        &clustersData[0];

    for (i = 1; i < N_CLUSTERS; i++)
    {
        clusters[i] =
            clusters[i - 1] +
            N_COORDS;
    }


    /*
     * First N_CLUSTERS objects are the initial
     * cluster centers.
     */
    for (i = 0; i < N_CLUSTERS; i++)
    {
        for (j = 0; j < N_COORDS; j++)
        {
            clusters[i][j] =
                (OUT_TYPE)objects_run[i][j];
        }
    }


    /*
     * Initialize memberships.
     */
    for (i = 0; i < N_OBJECTS; i++)
    {
        membership[i] = -1;
    }


    /*
     * Clear new cluster accumulators.
     */
    for (i = 0; i < N_CLUSTERS; i++)
    {
        newClusterSize[i] = 0;

        for (j = 0; j < N_COORDS; j++)
        {
            newClusters[i][j] =
                (OUT_TYPE)0.0f;
        }
    }


    delta =
        (OUT_TYPE)0.0f;

    loop = 0;
}


/*
 * -------------------------------------------------------------
 * Scalar K-means kernel
 * -------------------------------------------------------------
 *
 * Call kmeans_init() before calling this function.
 *
 * Returns the number of K-means iterations.
 */
__attribute__((noinline, noclone))
int kmeans_scalar(void)
{
    int i;
    int j;
    int index;


    do
    {
        delta =
            (S_OUT_TYPE)0.0f;


        /*
         * =========================================================
         * Assignment step
         * =========================================================
         */
        for (i = 0; i < N_OBJECTS; i++)
        {
            /*
             * Find nearest cluster.
             */
            index =
                find_nearest_cluster(
                    objects_run[i]);


            /*
             * Membership changed.
             */
            if (membership[i] != index)
            {
                delta +=
                    (S_OUT_TYPE)1.0f;
            }


            /*
             * Update membership.
             */
            membership[i] =
                index;


            /*
             * Count this object in the selected cluster.
             */
            newClusterSize[index]++;


            /*
             * Add this object's coordinates to the
             * selected cluster accumulator.
             */
            for (j = 0; j < N_COORDS; j++)
            {
                newClusters[index][j] +=
                    (OUT_TYPE)objects_run[i][j];
            }
        }


        /*
         * =========================================================
         * Update cluster centers
         * =========================================================
         */
        for (i = 0; i < N_CLUSTERS; i++)
        {
            for (j = 0; j < N_COORDS; j++)
            {
                /*
                 * Calculate new centroid.
                 */
                if (newClusterSize[i] > 0)
                {
                    clusters[i][j] =
                        newClusters[i][j] /
                        (OUT_TYPE)newClusterSize[i];
                }


                /*
                 * Reset accumulator.
                 */
                newClusters[i][j] =
                    (OUT_TYPE)0.0f;
            }


            /*
             * Reset cluster size.
             */
            newClusterSize[i] = 0;
        }


        /*
         * Normalize number of changed memberships.
         */
        delta /=
            (S_OUT_TYPE)N_OBJECTS;


        loop++;

    } while (
        (delta > (S_OUT_TYPE)THRESHOLD) &&
        (loop < MAX_ITERATIONS));


    return loop;
}


/*
 * -------------------------------------------------------------
 * Check final cluster centers
 * -------------------------------------------------------------
 *
 * check[] is generated by the golden model in out_ref.h.
 *
 * Expected flattening:
 *
 * check[0] = cluster 0, coord 0
 * check[1] = cluster 0, coord 1
 * ...
 * check[N_COORDS] = cluster 1, coord 0
 *
 * Call this AFTER cycle/energy measurement.
 */
__attribute__((noinline, noclone))
int check_kmeans_result(void)
{
    int errors = 0;
    int c = 0;
    float THR = 0.0005;


    for (int i = 0; i < N_CLUSTERS; i++)
    {
        for (int j = 0; j < N_COORDS; j++)
        {
            const float result =
                (float)clusters[i][j];

            const float reference =
                (float)check[c];

            const float diff =
                fabsf(
                    result -
                    reference);


            if (diff > (float)THR)
            {
                errors++;


                printf(
                    "Error cluster %d coord %d: "
                    "ref %f result %f error %f\r\n",
                    i,
                    j,
                    (double)reference,
                    (double)result,
                    (double)diff);

            }



            printf(
                "Cluster %d coord %d: "
                "ref %f result %f error %f\r\n",
                i,
                j,
                (double)reference,
                (double)result,
                (double)diff);



            c++;
        }
    }


    if (errors == 0)
    {
        printf(
            "TEST PASSED!!\r\n");
    }
    else
    {
        printf(
            "TEST FAILED with %d errors!!\r\n",
            errors);
    }

    return errors;
}


#if !defined(VEC) && fmt_INP == FP32 && fmt_OUT == FP32
/* FP32 MVE only: leave the original scalar/FP16 kernel above intact. */
static __attribute__((always_inline)) inline
float euclid_dist_2_f32_mve(const float *restrict coord1,
                           const float *restrict coord2)
{
    float32x4_t acc = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i <= N_COORDS - 4; i += 4)
    {
        const float32x4_t d = vsubq_f32(vld1q_f32(coord1 + i),
                                       vld1q_f32(coord2 + i));
        acc = vfmaq_f32(acc, d, d);
    }

    /* Same reduction strategy as FP16 MVE, with four lanes. */
    float lanes[4];
    vst1q_f32(lanes, acc);
    float ans = ((lanes[0] + lanes[1]) + lanes[2]) + lanes[3];
    for (; i < N_COORDS; ++i)
    {
        const float d = coord1[i] - coord2[i];
        ans += d * d;
    }
    return ans;
}

static __attribute__((always_inline)) inline
int find_nearest_cluster_f32_mve(const float *restrict object)
{
    int index = 0;
    float min_dist = euclid_dist_2_f32_mve(object, clusters[0]);
    for (int i = 1; i < N_CLUSTERS; ++i)
    {
        const float dist = euclid_dist_2_f32_mve(object, clusters[i]);
        if (dist < min_dist)
        {
            min_dist = dist;
            index = i;
        }
    }
    return index;
}

/* Separate copy of the clustering loop, with only the distance function
 * changed. Initialization, centroid updates and stopping rule are unchanged.
 * Call the existing initialize_inputs() and kmeans_init() before timing. */
__attribute__((noinline, noclone))
int kmeans_mve_f32(void)
{
    int i;
    int j;
    int index;


    do
    {
        delta =
            (S_OUT_TYPE)0.0f;


        /*
         * =========================================================
         * Assignment step
         * =========================================================
         */
        for (i = 0; i < N_OBJECTS; i++)
        {
            /*
             * Find nearest cluster.
             */
            index =
                find_nearest_cluster_f32_mve(
                    objects_run[i]);


            /*
             * Membership changed.
             */
            if (membership[i] != index)
            {
                delta +=
                    (S_OUT_TYPE)1.0f;
            }


            /*
             * Update membership.
             */
            membership[i] =
                index;


            /*
             * Count this object in the selected cluster.
             */
            newClusterSize[index]++;


            /*
             * Add this object's coordinates to the
             * selected cluster accumulator.
             */
            for (j = 0; j < N_COORDS; j++)
            {
                newClusters[index][j] +=
                    (OUT_TYPE)objects_run[i][j];
            }
        }


        /*
         * =========================================================
         * Update cluster centers
         * =========================================================
         */
        for (i = 0; i < N_CLUSTERS; i++)
        {
            for (j = 0; j < N_COORDS; j++)
            {
                /*
                 * Calculate new centroid.
                 */
                if (newClusterSize[i] > 0)
                {
                    clusters[i][j] =
                        newClusters[i][j] /
                        (OUT_TYPE)newClusterSize[i];
                }


                /*
                 * Reset accumulator.
                 */
                newClusters[i][j] =
                    (OUT_TYPE)0.0f;
            }


            /*
             * Reset cluster size.
             */
            newClusterSize[i] = 0;
        }


        /*
         * Normalize number of changed memberships.
         */
        delta /=
            (S_OUT_TYPE)N_OBJECTS;


        loop++;

    } while (
        (delta > (S_OUT_TYPE)THRESHOLD) &&
        (loop < MAX_ITERATIONS));


    return loop;
}
#endif
