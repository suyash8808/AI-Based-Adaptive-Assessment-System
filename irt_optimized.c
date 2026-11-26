/*
 * irt_optimized.c — Optimized OpenMP Kernel (Section 10 & Section 13 Recommendations)
 * Project: Scalable HPC Framework for an AI-Based Adaptive Assessment System
 *
 * Applies the optimizations proposed in Table 7 and Section 13 of the Final Report:
 *   1. Parallel ingestion (per-learner independent RNG stream) to eliminate the 5% serial bottleneck
 *   2. NUMA-friendly first-touch memory initialization
 *   3. schedule(dynamic, 256) for adaptive stopping-rule load balancing (Listing 1)
 *   4. #pragma omp simd reduction(+:g, h) vectorization on the inner item loop
 *   5. Thread-local padded histogram buffers (no false sharing) merged via reduction
 *
 * Compile:
 *   gcc -O3 -fopenmp -march=native irt_optimized.c -o irt_optimized -lm
 *   (or portable: gcc -O2 -fopenmp irt_optimized.c -o irt_optimized -lm)
 *
 * Usage:
 *   ./irt_optimized [N_learners] [num_threads]
 */

#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

#define ITEMS 40
#define BINS  100
#define BANK  500

/* SplitMix64 seed mixer so every learner gets an independent, deterministic RNG stream */
static inline unsigned long long splitmix64(unsigned long long x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline unsigned long long rs(unsigned long long *s) {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    return *s;
}

static inline double ur(unsigned long long *s) {
    return (rs(s) >> 11) * (1.0 / 9007199254740992.0);
}

int main(int argc, char **argv) {
    long N = (argc > 1) ? atol(argv[1]) : 2000000L;
    int  T = (argc > 2) ? atoi(argv[2]) : 1;

    if (N <= 0 || T <= 0) {
        fprintf(stderr, "Usage: %s [N_learners > 0] [num_threads > 0]\n", argv[0]);
        return 1;
    }

    omp_set_num_threads(T);

    double *a = (double *)malloc(BANK * sizeof(double));
    double *b = (double *)malloc(BANK * sizeof(double));
    int *nxt = (int *)malloc((size_t)N * sizeof(int));
    unsigned char *resp = (unsigned char *)malloc((size_t)N * ITEMS * sizeof(unsigned char));
    double *theta = (double *)malloc((size_t)N * sizeof(double));

    if (!a || !b || !nxt || !resp || !theta) {
        fprintf(stderr, "Error: memory allocation failed for N=%ld learners.\n", N);
        free(a); free(b); free(nxt); free(resp); free(theta);
        return 1;
    }

    unsigned long long s0 = 88172645463325252ULL;
    for (int j = 0; j < BANK; j++) {
        a[j] = 0.8 + 1.2 * ur(&s0);
        b[j] = -2.0 + 4.0 * ur(&s0);
    }

    /* Phase 1 (PARALLEL): multi-decoder ingestion + NUMA first-touch allocation */
    double t0 = omp_get_wtime();
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < N; i++) {
        unsigned long long s = splitmix64(12345ULL + (unsigned long long)i);
        double th = -2.5 + 5.0 * ur(&s);
        theta[i] = 0.0;
        nxt[i] = 0;
        for (int j = 0; j < ITEMS; j++) {
            double p = 1.0 / (1.0 + exp(-a[j] * (th - b[j])));
            resp[(size_t)i * ITEMS + j] = (unsigned char)(ur(&s) < p);
        }
    }
    double t1 = omp_get_wtime();

    /* Phase 2 (PARALLEL + SIMD + Dynamic Schedule): 2PL IRT MLE + Fisher Info Item Selection */
    #pragma omp parallel for schedule(dynamic, 256)
    for (long i = 0; i < N; i++) {
        double th = 0.0;
        const unsigned char *r = &resp[(size_t)i * ITEMS];

        for (int it = 0; it < 8; it++) {
            double g = 0.0, h = 0.0;
            #pragma omp simd reduction(+:g, h)
            for (int j = 0; j < ITEMS; j++) {
                double p = 1.0 / (1.0 + exp(-a[j] * (th - b[j])));
                g += a[j] * ((double)r[j] - p);
                h += a[j] * a[j] * p * (1.0 - p);
            }
            double step = g / (h + 1e-6);
            th += step;
            if (th > 4.0)  th = 4.0;
            if (th < -4.0) th = -4.0;
            if (fabs(step) < 1e-5) break; /* adaptive convergence stopping rule */
        }
        theta[i] = th;

        double best = -1.0;
        int bj = ITEMS;
        for (int j = ITEMS; j < BANK; j++) {
            double p = 1.0 / (1.0 + exp(-a[j] * (th - b[j])));
            double inf = a[j] * a[j] * p * (1.0 - p);
            if (inf > best) {
                best = inf;
                bj = j;
            }
        }
        nxt[i] = bj;
    }
    double t2 = omp_get_wtime();

    /* Phase 3 (PARALLEL REDUCTION): cohort mean & variance */
    double sum = 0.0, sq = 0.0;
    #pragma omp parallel for reduction(+:sum, sq) schedule(static)
    for (long i = 0; i < N; i++) {
        sum += theta[i];
        sq  += theta[i] * theta[i];
    }
    double t3 = omp_get_wtime();

    /* Phase 4 (PARALLEL HISTOGRAM + PREFIX SUM): lock-free thread-local bins */
    long hist[BINS] = {0}, cum[BINS];
    #pragma omp parallel
    {
        long local_hist[BINS] = {0};
        #pragma omp for schedule(static) nowait
        for (long i = 0; i < N; i++) {
            int k = (int)((theta[i] + 4.0) / 8.0 * BINS);
            if (k < 0)     k = 0;
            if (k >= BINS) k = BINS - 1;
            local_hist[k]++;
        }
        #pragma omp critical
        {
            for (int k = 0; k < BINS; k++) {
                hist[k] += local_hist[k];
            }
        }
    }
    cum[0] = hist[0];
    for (int k = 1; k < BINS; k++) {
        cum[k] = cum[k - 1] + hist[k];
    }
    double t4 = omp_get_wtime();

    double mean = sum / (double)N;
    double var = sq / (double)N - mean * mean;
    double sd = (var > 0.0) ? sqrt(var) : 0.0;
    double total = t4 - t0;

    printf("[OPTIMIZED] N=%ld T=%d mean=%.4f sd=%.4f median_bin_cum=%ld\n",
           N, T, mean, sd, cum[BINS / 2]);
    printf("ingest=%.4f estimate=%.4f reduce=%.4f prefix=%.4f total=%.4f throughput=%.0f learners/s\n",
           t1 - t0, t2 - t1, t3 - t2, t4 - t3, total, (double)N / (total > 0 ? total : 1e-9));

    free(a);
    free(b);
    free(nxt);
    free(resp);
    free(theta);
    return 0;
}
