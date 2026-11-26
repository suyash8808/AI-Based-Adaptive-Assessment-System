CC      = gcc
CFLAGS  = -O2 -fopenmp -Wall -Wextra
LDFLAGS = -lm

.PHONY: all benchmark sim test clean

all: irt irt_optimized cluster_sim

irt: irt.c
	$(CC) $(CFLAGS) irt.c -o irt $(LDFLAGS)

irt_optimized: irt_optimized.c
	$(CC) $(CFLAGS) irt_optimized.c -o irt_optimized $(LDFLAGS)

cluster_sim: cluster_sim.c
	$(CC) $(CFLAGS) cluster_sim.c -o cluster_sim $(LDFLAGS)

# Quick thread-consistency check reproducing Appendix B (N=200,000)
test: irt
	@echo "=== Appendix B Verification (N=200,000, T=1 vs T=4) ==="
	./irt 200000 1
	./irt 200000 4

# Run multi-thread sweep matching Appendix A
benchmark: irt
	bash scripts/benchmark.sh

# Run Modules 3 & 4 distributed + fault-tolerance cluster simulation
sim: cluster_sim
	./cluster_sim 20000 4

clean:
	rm -f irt irt_optimized cluster_sim irt.exe irt_optimized.exe cluster_sim.exe benchmark_results.csv performance_plots.png
