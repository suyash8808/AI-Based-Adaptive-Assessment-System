/*
 * irt.c — OpenMP Ability Estimation & Adaptive Item Selection Kernel
 * Project: Scalable HPC Framework for an AI-Based Adaptive Assessment System
 * Course:  High Performance Computing (CCSAI0302) | NIET Greater Noida
 *
 * Implements the 4-phase benchmark described in Sections 6, 10, and Appendix A:
 *   Phase 1 (Serial):             Response ingestion / event decoding
 *   Phase 2 (OpenMP parallel):    2PL IRT Newton-Raphson MLE (8 iterations, 40 items)
 *                                 + Next-item selection via Maximum Fisher Information (500-item bank)
 *   Phase 3 (OpenMP reduction):   Cohort ability statistics (mean, standard deviation)
 *   Phase 4 (Serial):             Histogram + Prefix Sum for cohort percentiles
 *
 * Compile:
 *   gcc -O2 -fopenmp irt.c -o irt -lm
 *
 * Usage:
 *   ./irt [N_learners] [num_threads]
 *   Example: ./irt 200000 1
 *   Benchmark sweep: for T in 1 2 4 8 16; do ./irt 2000000 $T; done
 */

#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

#define ITEMS 40
#define BINS  100
#define BANK  500

/* xorshift64* PRNG for reproducible synthetic 2PL response generation */
static unsigned long long rs(unsigned long long *s) {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    return *s;
}

static double ur(unsigned long long *s) {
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
        free(a);
        free(b);
        free(nxt);
        free(resp);
        free(theta);
        return 1;
    }

    /* Initialize synthetic 2PL item bank: discrimination a in [0.8, 2.0], difficulty b in [-2, 2] */
    unsigned long long s0 = 88172645463325252ULL;
    for (int j = 0; j < BANK; j++) {
        a[j] = 0.8 + 1.2 * ur(&s0);
        b[j] = -2.0 + 4.0 * ur(&s0);
    }

    /* Phase 1 (serial): ingestion — decode/queue learner response events */
    double t0 = omp_get_wtime();
    unsigned long long s = 12345ULL;
    for (long i = 0; i < N; i++) {
        double th = -2.5 + 5.0 * ur(&s);
        for (int j = 0; j < ITEMS; j++) {
            double p = 1.0 / (1.0 + exp(-a[j] * (th - b[j])));
            resp[(size_t)i * ITEMS + j] = (unsigned char)(ur(&s) < p);
        }
    }
    double t1 = omp_get_wtime();

    /* Phase 2 (parallel): per-learner 2PL IRT ability estimation + next-item selection */
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < N; i++) {
        double th = 0.0;
        for (int it = 0; it < 8; it++) {
            double g = 0.0, h = 0.0;
            for (int j = 0; j < ITEMS; j++) {
                double p = 1.0 / (1.0 + exp(-a[j] * (th - b[j])));
                g += a[j] * (resp[(size_t)i * ITEMS + j] - p);
                h += a[j] * a[j] * p * (1.0 - p);
            }
            th += g / (h + 1e-6);
            if (th > 4.0)  th = 4.0;
            if (th < -4.0) th = -4.0;
        }
        theta[i] = th;

        /* Next-item selection: maximum Fisher information over unseen item bank */
        double best = -1.0;
        int bj = 0;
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

    /* Phase 3 (parallel reduction): cohort ability statistics */
    double sum = 0.0, sq = 0.0;
    #pragma omp parallel for reduction(+:sum, sq)
    for (long i = 0; i < N; i++) {
        sum += theta[i];
        sq  += theta[i] * theta[i];
    }
    double t3 = omp_get_wtime();

    /* Phase 4 (serial): histogram + prefix sum -> cohort percentile table */
    long hist[BINS] = {0}, cum[BINS];
    for (long i = 0; i < N; i++) {
        int k = (int)((theta[i] + 4.0) / 8.0 * BINS);
        if (k < 0)     k = 0;
        if (k >= BINS) k = BINS - 1;
        hist[k]++;
    }
    cum[0] = hist[0];
    for (int k = 1; k < BINS; k++) {
        cum[k] = cum[k - 1] + hist[k];
    }
    double t4 = omp_get_wtime();

    double mean = sum / (double)N;
    double var = sq / (double)N - mean * mean;
    double sd = (var > 0.0) ? sqrt(var) : 0.0;

    printf("N=%ld T=%d mean=%.4f sd=%.4f median_bin_cum=%ld\n",
           N, T, mean, sd, cum[BINS / 2]);
    printf("ingest=%.4f estimate=%.4f reduce=%.4f prefix=%.4f total=%.4f\n",
           t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0);

    free(a);
    free(b);
    free(nxt);
    free(resp);
    free(theta);
    return 0;
}
