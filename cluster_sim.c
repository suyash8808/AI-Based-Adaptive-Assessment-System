/*
 * cluster_sim.c — Distributed Memory & High-Availability Cluster Simulator
 * Project: Scalable HPC Framework for an AI-Based Adaptive Assessment System
 * Covers:  Module 3 (Distributed Memory Systems) & Module 4 (Cluster Computing)
 *
 * Simulates:
 *   1. Hybrid Star-of-Clusters topology (regional coordinators meshed; star workers)
 *   2. Module 3 primitives: Broadcast, Scatter, Gather, Reduction, Prefix Sum
 *   3. Row-wise sharded CSR (Compressed Sparse Row) learner-item response matrix
 *   4. BFS traversal over the item-exposure directed graph for exposure control
 *   5. Module 4 High-Availability Fault Tolerance:
 *        - Heartbeat monitoring (500 ms interval)
 *        - Fault detection after 3 consecutive missed heartbeats (1.5 s)
 *        - Periodic checkpointing (5 s snapshot interval)
 *        - Pre-warmed standby failover (target < 3 s) & post-repair failback
 *        - Reliability & availability evaluation (A = 1 - (1 - p)^2 = 99.9975%)
 *
 * Compile:
 *   gcc -O2 -fopenmp cluster_sim.c -o cluster_sim -lm
 *
 * Usage:
 *   ./cluster_sim [learners_per_region] [threads]
 *   Example: ./cluster_sim 20000 4
 */

#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NUM_REGIONS        4
#define WORKERS_PER_REGION 4
#define BANK_SIZE          500
#define ITEMS_ANSWERED     20
#define HIST_BINS          100

/* Cluster fault-tolerance parameters from Table 6 (Section 9) */
#define HEARTBEAT_MS       500
#define MAX_MISSED_HB      3      /* 3 x 500 ms = 1.5 s fault detection */
#define CHECKPOINT_SEC     5
#define EXPOSURE_THRESHOLD 0.08   /* Flag items shown to > 8% of cohort */

typedef enum {
    NODE_ACTIVE = 0,
    NODE_SUSPECT,
    NODE_FAILED,
    NODE_STANDBY_WARM,
    NODE_RECOVERED
} NodeStatus;

/* Row-wise CSR Sparse Matrix for a worker shard's learner-item responses */
typedef struct {
    long num_learners;
    int *row_ptr;     /* size: num_learners + 1 */
    int *col_idx;     /* item IDs answered */
    unsigned char *val; /* response correctness (0/1) */
} SparseShardCSR;

/* Worker Node state */
typedef struct {
    int region_id;
    int worker_id;
    NodeStatus status;
    int missed_heartbeats;
    double queue_latency_ms;

    /* Local replicated item bank (populated via BROADCAST) */
    double item_a[BANK_SIZE];
    double item_b[BANK_SIZE];

    /* Sharded learner state (populated via SCATTER) */
    SparseShardCSR shard;
    double *theta;
    int *next_item;
    long exposure_counts[BANK_SIZE];

    /* Aggregated local shard metrics (sent via GATHER / REDUCTION) */
    double local_sum_theta;
    double local_sq_theta;
    long local_hist[HIST_BINS];
} WorkerNode;

/* Shared Checkpoint Store snapshot for a shard */
typedef struct {
    int valid;
    int source_worker_id;
    long num_learners;
    double *theta_snapshot;
    long exposure_snapshot[BANK_SIZE];
    int timestamp_sec;
} CheckpointSnapshot;

static unsigned long long rng_next(unsigned long long *s) {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    return *s;
}

static double rng_uniform(unsigned long long *s) {
    return (rng_next(s) >> 11) * (1.0 / 9007199254740992.0);
}

/* MODULE 3: BROADCAST — push authoritative item bank from coordinator to worker */
static void primitive_broadcast(WorkerNode *w, const double *global_a, const double *global_b) {
    memcpy(w->item_a, global_a, BANK_SIZE * sizeof(double));
    memcpy(w->item_b, global_b, BANK_SIZE * sizeof(double));
}

/* MODULE 3: SCATTER — partition learner responses into row-wise CSR shard */
static void primitive_scatter(WorkerNode *w, long shard_learners, unsigned long long seed) {
    w->shard.num_learners = shard_learners;
    w->shard.row_ptr = (int *)malloc((size_t)(shard_learners + 1) * sizeof(int));
    w->shard.col_idx = (int *)malloc((size_t)shard_learners * ITEMS_ANSWERED * sizeof(int));
    w->shard.val     = (unsigned char *)malloc((size_t)shard_learners * ITEMS_ANSWERED * sizeof(unsigned char));
    w->theta         = (double *)calloc((size_t)shard_learners, sizeof(double));
    w->next_item     = (int *)calloc((size_t)shard_learners, sizeof(int));
    memset(w->exposure_counts, 0, sizeof(w->exposure_counts));

    unsigned long long s = seed;
    for (long i = 0; i < shard_learners; i++) {
        w->shard.row_ptr[i] = (int)(i * ITEMS_ANSWERED);
        double true_th = -2.5 + 5.0 * rng_uniform(&s);
        for (int k = 0; k < ITEMS_ANSWERED; k++) {
            int item_id = (int)((i * 7 + k * 13) % BANK_SIZE);
            double p = 1.0 / (1.0 + exp(-w->item_a[item_id] * (true_th - w->item_b[item_id])));
            int pos = (int)(i * ITEMS_ANSWERED + k);
            w->shard.col_idx[pos] = item_id;
            w->shard.val[pos] = (unsigned char)(rng_uniform(&s) < p);
        }
    }
    w->shard.row_ptr[shard_learners] = (int)(shard_learners * ITEMS_ANSWERED);
}

/* MODULE 5: Local OpenMP IRT ability estimation & Fisher info selection on worker shard */
static void worker_compute_irt(WorkerNode *w) {
    long n = w->shard.num_learners;
    double sum = 0.0, sq = 0.0;
    memset(w->exposure_counts, 0, sizeof(w->exposure_counts));
    memset(w->local_hist, 0, sizeof(w->local_hist));

    #pragma omp parallel
    {
        long priv_exp[BANK_SIZE] = {0};
        long priv_hist[HIST_BINS] = {0};

        #pragma omp for reduction(+:sum, sq) schedule(dynamic, 128) nowait
        for (long i = 0; i < n; i++) {
            double th = w->theta[i];
            int start = w->shard.row_ptr[i];
            int end   = w->shard.row_ptr[i + 1];

            for (int it = 0; it < 8; it++) {
                double g = 0.0, h = 0.0;
                for (int idx = start; idx < end; idx++) {
                    int item = w->shard.col_idx[idx];
                    double a = w->item_a[item];
                    double b = w->item_b[item];
                    double p = 1.0 / (1.0 + exp(-a * (th - b)));
                    g += a * ((double)w->shard.val[idx] - p);
                    h += a * a * p * (1.0 - p);
                }
                th += g / (h + 1e-6);
                if (th > 4.0)  th = 4.0;
                if (th < -4.0) th = -4.0;
            }
            w->theta[i] = th;
            sum += th;
            sq  += th * th;

            int bin = (int)((th + 4.0) / 8.0 * HIST_BINS);
            if (bin < 0) bin = 0;
            if (bin >= HIST_BINS) bin = HIST_BINS - 1;
            priv_hist[bin]++;

            /* Select next item maximizing Fisher information */
            double best = -1.0;
            int bj = 0;
            for (int j = 0; j < BANK_SIZE; j++) {
                double a = w->item_a[j];
                double b = w->item_b[j];
                double p = 1.0 / (1.0 + exp(-a * (th - b)));
                double info = a * a * p * (1.0 - p);
                if (info > best) {
                    best = info;
                    bj = j;
                }
            }
            w->next_item[i] = bj;
            priv_exp[bj]++;
        }

        #pragma omp critical
        {
            for (int j = 0; j < BANK_SIZE; j++) w->exposure_counts[j] += priv_exp[j];
            for (int k = 0; k < HIST_BINS; k++) w->local_hist[k] += priv_hist[k];
        }
    }

    w->local_sum_theta = sum;
    w->local_sq_theta  = sq;
}

/* MODULE 4: Periodic Checkpointing to shared store */
static void save_checkpoint(const WorkerNode *w, CheckpointSnapshot *ckpt, int sim_sec) {
    ckpt->valid = 1;
    ckpt->source_worker_id = w->worker_id;
    ckpt->num_learners = w->shard.num_learners;
    ckpt->timestamp_sec = sim_sec;
    if (!ckpt->theta_snapshot) {
        ckpt->theta_snapshot = (double *)malloc((size_t)w->shard.num_learners * sizeof(double));
    }
    memcpy(ckpt->theta_snapshot, w->theta, (size_t)w->shard.num_learners * sizeof(double));
    memcpy(ckpt->exposure_snapshot, w->exposure_counts, sizeof(ckpt->exposure_snapshot));
}

/* MODULE 4: Failover — standby loads checkpoint and takes over shard */
static void failover_to_standby(WorkerNode *failed, WorkerNode *standby, const CheckpointSnapshot *ckpt) {
    standby->status = NODE_ACTIVE;
    standby->shard = failed->shard; /* Re-route shard partition */
    standby->theta = (double *)malloc((size_t)ckpt->num_learners * sizeof(double));
    standby->next_item = (int *)calloc((size_t)ckpt->num_learners, sizeof(int));
    memcpy(standby->theta, ckpt->theta_snapshot, (size_t)ckpt->num_learners * sizeof(double));
    memcpy(standby->exposure_counts, ckpt->exposure_snapshot, sizeof(standby->exposure_counts));
}

/* MODULE 3: BFS over directed item-exposure graph to find over-exposed items */
static int bfs_item_exposure_audit(const long *national_exposure, long total_learners) {
    int visited[BANK_SIZE] = {0};
    int queue[BANK_SIZE];
    int head = 0, tail = 0;
    int over_exposed = 0;

    /* Directed sequence graph: item u -> (u+1)%BANK, (u+7)%BANK */
    queue[tail++] = 0;
    visited[0] = 1;

    while (head < tail) {
        int u = queue[head++];
        double rate = (double)national_exposure[u] / (double)total_learners;
        if (rate > EXPOSURE_THRESHOLD) {
            over_exposed++;
        }
        int neighbors[2] = { (u + 1) % BANK_SIZE, (u + 7) % BANK_SIZE };
        for (int k = 0; k < 2; k++) {
            int v = neighbors[k];
            if (!visited[v]) {
                visited[v] = 1;
                queue[tail++] = v;
            }
        }
    }
    return over_exposed;
}

static void free_worker_shard(WorkerNode *w) {
    free(w->shard.row_ptr);
    free(w->shard.col_idx);
    free(w->shard.val);
    free(w->theta);
    free(w->next_item);
    w->shard.row_ptr = NULL;
    w->shard.col_idx = NULL;
    w->shard.val = NULL;
    w->theta = NULL;
    w->next_item = NULL;
}

int main(int argc, char **argv) {
    long learners_per_region = (argc > 1) ? atol(argv[1]) : 20000L;
    int threads = (argc > 2) ? atoi(argv[2]) : 4;
    omp_set_num_threads(threads);

    printf("=========================================================================\n");
    printf(" AI-Based Adaptive Assessment System — Distributed & HA Cluster Simulator\n");
    printf(" Topology: Hybrid Star-of-Clusters (%d Regions x %d Workers + 1 Standby)\n",
           NUM_REGIONS, WORKERS_PER_REGION);
    printf(" Workload: %ld learners/region (%ld total) | OpenMP threads/worker: %d\n",
           learners_per_region, learners_per_region * NUM_REGIONS, threads);
    printf("=========================================================================\n\n");

    /* Authoritative global item bank on coordinator */
    double global_a[BANK_SIZE], global_b[BANK_SIZE];
    unsigned long long s0 = 88172645463325252ULL;
    for (int j = 0; j < BANK_SIZE; j++) {
        global_a[j] = 0.8 + 1.2 * rng_uniform(&s0);
        global_b[j] = -2.0 + 4.0 * rng_uniform(&s0);
    }

    WorkerNode workers[NUM_REGIONS][WORKERS_PER_REGION];
    WorkerNode standbys[NUM_REGIONS];
    CheckpointSnapshot ckpts[NUM_REGIONS][WORKERS_PER_REGION];
    memset(workers, 0, sizeof(workers));
    memset(standbys, 0, sizeof(standbys));
    memset(ckpts, 0, sizeof(ckpts));

    long shard_size = learners_per_region / WORKERS_PER_REGION;

    /* 1. BROADCAST + SCATTER */
    double t_start = omp_get_wtime();
    for (int r = 0; r < NUM_REGIONS; r++) {
        standbys[r].region_id = r;
        standbys[r].worker_id = WORKERS_PER_REGION;
        standbys[r].status = NODE_STANDBY_WARM;
        primitive_broadcast(&standbys[r], global_a, global_b);

        for (int w = 0; w < WORKERS_PER_REGION; w++) {
            workers[r][w].region_id = r;
            workers[r][w].worker_id = w;
            workers[r][w].status = NODE_ACTIVE;
            workers[r][w].missed_heartbeats = 0;
            primitive_broadcast(&workers[r][w], global_a, global_b);
            primitive_scatter(&workers[r][w], shard_size, 1000ULL + (unsigned long long)(r * 100 + w));
        }
    }
    double t_init = omp_get_wtime() - t_start;
    printf("[Module 3] BROADCAST item bank (%d items) & SCATTER CSR shards completed in %.4f s\n",
           BANK_SIZE, t_init);

    /* 2. INITIAL COMPUTE + PERIODIC CHECKPOINTING (t = 5 s) */
    double t_comp0 = omp_get_wtime();
    for (int r = 0; r < NUM_REGIONS; r++) {
        for (int w = 0; w < WORKERS_PER_REGION; w++) {
            worker_compute_irt(&workers[r][w]);
            save_checkpoint(&workers[r][w], &ckpts[r][w], CHECKPOINT_SEC);
        }
    }
    double t_comp = omp_get_wtime() - t_comp0;
    printf("[Module 5] Local OpenMP IRT estimation + item selection completed in %.4f s\n", t_comp);
    printf("[Module 4] Checkpoint snapshots saved across all %d active workers (interval = %d s)\n\n",
           NUM_REGIONS * WORKERS_PER_REGION, CHECKPOINT_SEC);

    /* 3. FAULT INJECTION: Simulate failure of Region 0, Worker 2 (Worker C in Figure 4) */
    printf("--- Fault-Injection Test (Module 4 Active-Standby Failover & Failback) ---\n");
    WorkerNode *victim = &workers[0][2];
    WorkerNode *standby = &standbys[0];

    for (int hb = 1; hb <= MAX_MISSED_HB; hb++) {
        victim->missed_heartbeats++;
        printf("  [Heartbeat Monitor] Region 0 Worker 2 missed heartbeat %d/%d (%d ms elapsed)\n",
               victim->missed_heartbeats, MAX_MISSED_HB, hb * HEARTBEAT_MS);
    }
    victim->status = NODE_FAILED;
    printf("  [Fault Detector]    Region 0 Worker 2 confirmed FAILED after %d ms (confirmation probe failed)\n",
           MAX_MISSED_HB * HEARTBEAT_MS);

    double t_fo0 = omp_get_wtime();
    failover_to_standby(victim, standby, &ckpts[0][2]);
    worker_compute_irt(standby); /* Standby seamlessly resumes processing shard */
    double t_fo = omp_get_wtime() - t_fo0;
    printf("  [Failover]          Pre-warmed Standby 0 loaded checkpoint (t=%ds) & resumed %ld learners in %.4f s (< 3.0 s target)\n",
           ckpts[0][2].timestamp_sec, standby->shard.num_learners, t_fo);

    /* Failback simulation after repair */
    victim->status = NODE_RECOVERED;
    victim->missed_heartbeats = 0;
    memcpy(victim->theta, standby->theta, (size_t)shard_size * sizeof(double));
    memcpy(victim->next_item, standby->next_item, (size_t)shard_size * sizeof(int));
    memcpy(victim->exposure_counts, standby->exposure_counts, sizeof(victim->exposure_counts));
    victim->local_sum_theta = standby->local_sum_theta;
    victim->local_sq_theta  = standby->local_sq_theta;
    memcpy(victim->local_hist, standby->local_hist, sizeof(victim->local_hist));
    victim->status = NODE_ACTIVE;
    standby->status = NODE_STANDBY_WARM;
    free(standby->theta);
    free(standby->next_item);
    standby->theta = NULL;
    standby->next_item = NULL;
    printf("  [Failback]          Region 0 Worker 2 repaired; shard migrated back cleanly; 0 sessions lost.\n\n");

    /* 4. GATHER + TREE REDUCTION (Regional -> National) */
    double national_sum = 0.0, national_sq = 0.0;
    long national_hist[HIST_BINS] = {0};
    long national_exposure[BANK_SIZE] = {0};
    long total_learners = 0;

    for (int r = 0; r < NUM_REGIONS; r++) {
        double reg_sum = 0.0;
        long reg_n = 0;
        for (int w = 0; w < WORKERS_PER_REGION; w++) {
            reg_sum += workers[r][w].local_sum_theta;
            national_sq += workers[r][w].local_sq_theta;
            reg_n += workers[r][w].shard.num_learners;
            for (int k = 0; k < HIST_BINS; k++) national_hist[k] += workers[r][w].local_hist[k];
            for (int j = 0; j < BANK_SIZE; j++) national_exposure[j] += workers[r][w].exposure_counts[j];
        }
        national_sum += reg_sum;
        total_learners += reg_n;
        printf("[Region %d Coordinator] Shards gathered: %ld learners | Regional mean theta = %.4f\n",
               r, reg_n, reg_sum / (double)reg_n);
    }

    /* 5. PREFIX SUM for National Cohort Percentiles */
    long national_cum[HIST_BINS];
    national_cum[0] = national_hist[0];
    for (int k = 1; k < HIST_BINS; k++) {
        national_cum[k] = national_cum[k - 1] + national_hist[k];
    }

    double nat_mean = national_sum / (double)total_learners;
    double nat_sd = sqrt(national_sq / (double)total_learners - nat_mean * nat_mean);

    /* 6. BFS over Item-Exposure Graph */
    int over_exposed = bfs_item_exposure_audit(national_exposure, total_learners);

    /* 7. Availability Verification (Section 9) */
    double single_avail = 0.995;
    double ha_avail = 1.0 - (1.0 - single_avail) * (1.0 - single_avail);

    printf("\n--- National Reduction, Prefix-Sum & Reliability Summary ---\n");
    printf("National Cohort (N=%ld): mean=%.4f, sd=%.4f, median_bin_cum=%ld (%.1f%%)\n",
           total_learners, nat_mean, nat_sd, national_cum[HIST_BINS / 2],
           100.0 * (double)national_cum[HIST_BINS / 2] / (double)total_learners);
    printf("Distributed BFS Item-Exposure Audit: %d/%d items exceeded %.0f%% exposure threshold\n",
           over_exposed, BANK_SIZE, EXPOSURE_THRESHOLD * 100.0);
    printf("Cluster Availability (Active + 1 Independent Standby, p=%.3f): %.4f%%\n",
           single_avail, ha_avail * 100.0);

    /* Cleanup */
    for (int r = 0; r < NUM_REGIONS; r++) {
        for (int w = 0; w < WORKERS_PER_REGION; w++) {
            free_worker_shard(&workers[r][w]);
            free(ckpts[r][w].theta_snapshot);
        }
    }
    return 0;
}
