#!/usr/bin/env bash
# Reproduces Appendix A multi-thread benchmark sweep from HPC_PBL_ProgressReport_3_Final.pdf
# Usage: bash scripts/benchmark.sh [N_learners] [runs_per_thread_count]

set -euo pipefail

N=${1:-200000}
RUNS=${2:-3}
THREADS_LIST=(1 2 4 8 16)
OUT_CSV="benchmark_results.csv"

echo "Compiling irt.c (exact command from Appendix A)..."
gcc -O2 -fopenmp irt.c -o irt -lm

echo "threads,ingest_s,estimate_s,reduce_s,prefix_s,total_s,speedup,efficiency_pct,throughput_k_learners_s" > "$OUT_CSV"

printf "\n%-8s %-10s %-10s %-10s %-10s %-10s %-10s %-12s %-14s\n" \
  "Threads" "Ingest(s)" "Estim(s)" "Reduce(s)" "Prefix(s)" "Total(s)" "Speedup" "Efficiency%" "Throughput(k/s)"
printf "%s\n" "------------------------------------------------------------------------------------------------------"

T1_TOTAL=""

for T in "${THREADS_LIST[@]}"; do
    ING_SUM=0; EST_SUM=0; RED_SUM=0; PRE_SUM=0; TOT_SUM=0
    for ((r=1; r<=RUNS; r++)); do
        OUT=$(./irt "$N" "$T")
        TIMINGS=$(echo "$OUT" | tail -n 1)
        ING=$(echo "$TIMINGS" | sed -E 's/.*ingest=([0-9.]+).*/\1/')
        EST=$(echo "$TIMINGS" | sed -E 's/.*estimate=([0-9.]+).*/\1/')
        RED=$(echo "$TIMINGS" | sed -E 's/.*reduce=([0-9.]+).*/\1/')
        PRE=$(echo "$TIMINGS" | sed -E 's/.*prefix=([0-9.]+).*/\1/')
        TOT=$(echo "$TIMINGS" | sed -E 's/.*total=([0-9.]+).*/\1/')

        ING_SUM=$(awk -v a="$ING_SUM" -v b="$ING" 'BEGIN{printf "%.6f", a+b}')
        EST_SUM=$(awk -v a="$EST_SUM" -v b="$EST" 'BEGIN{printf "%.6f", a+b}')
        RED_SUM=$(awk -v a="$RED_SUM" -v b="$RED" 'BEGIN{printf "%.6f", a+b}')
        PRE_SUM=$(awk -v a="$PRE_SUM" -v b="$PRE" 'BEGIN{printf "%.6f", a+b}')
        TOT_SUM=$(awk -v a="$TOT_SUM" -v b="$TOT" 'BEGIN{printf "%.6f", a+b}')
    done

    ING_AVG=$(awk -v s="$ING_SUM" -v n="$RUNS" 'BEGIN{printf "%.4f", s/n}')
    EST_AVG=$(awk -v s="$EST_SUM" -v n="$RUNS" 'BEGIN{printf "%.4f", s/n}')
    RED_AVG=$(awk -v s="$RED_SUM" -v n="$RUNS" 'BEGIN{printf "%.4f", s/n}')
    PRE_AVG=$(awk -v s="$PRE_SUM" -v n="$RUNS" 'BEGIN{printf "%.4f", s/n}')
    TOT_AVG=$(awk -v s="$TOT_SUM" -v n="$RUNS" 'BEGIN{printf "%.4f", s/n}')

    if [ -z "$T1_TOTAL" ]; then
        T1_TOTAL="$TOT_AVG"
    fi

    SPEEDUP=$(awk -v t1="$T1_TOTAL" -v tn="$TOT_AVG" 'BEGIN{printf "%.2f", t1/tn}')
    EFF=$(awk -v sp="$SPEEDUP" -v t="$T" 'BEGIN{printf "%.1f", (sp/t)*100.0}')
    THRU=$(awk -v n="$N" -v tn="$TOT_AVG" 'BEGIN{printf "%.1f", (n/tn)/1000.0}')

    printf "%-8d %-10s %-10s %-10s %-10s %-10s %-10s %-12s %-14s\n" \
      "$T" "$ING_AVG" "$EST_AVG" "$RED_AVG" "$PRE_AVG" "$TOT_AVG" "${SPEEDUP}x" "${EFF}%" "$THRU"

    echo "$T,$ING_AVG,$EST_AVG,$RED_AVG,$PRE_AVG,$TOT_AVG,$SPEEDUP,$EFF,$THRU" >> "$OUT_CSV"
done

echo -e "\nSaved benchmark results to $OUT_CSV"
echo "Run 'python3 scripts/plot_results.py' to generate Figure 1 performance charts."
