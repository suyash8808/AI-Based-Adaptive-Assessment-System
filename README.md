# Scalable HPC Framework for an AI-Based Adaptive Assessment System

A High Performance Computing (HPC) implementation and simulation suite for a national-scale **AI-Based Adaptive Assessment System** capable of estimating learner ability via **2PL Item Response Theory (IRT)** and selecting optimal next questions within a sub-second latency budget.

Built as a Project-Based Learning (PBL) capstone for **High Performance Computing (CCSAI0302)** at **Noida Institute of Engineering and Technology (NIET), Greater Noida**, aligned with **UN SDG 9 (Industry, Innovation, and Infrastructure)** alongside SDGs 4, 10, and 16.

---

## Architecture Overview

To support **1,000,000+ concurrent test-takers** within a **500 ms** response-in to next-item-out budget, the system adopts a **hybrid MIMD regional cluster architecture** with SIMD GPU accelerators and cloud bursting:

1. **Presentation & Decision-Support Layer:** Learner test UI, teacher/admin portal, and national analytics dashboard (human-in-the-loop pedagogical governance).
2. **Ingestion & Load-Balancing Layer:** API gateway, hashed learner-ID load balancer, and event stream queues.
3. **Compute Layer (Regional Clusters):** Active multi-core CPU worker nodes running hybrid **MPI + OpenMP** for IRT ability estimation, **GPU nodes** for NLP answer scoring and proctoring analytics, and **pre-warmed standby nodes** for failover.
4. **Storage & Fault-Tolerance Layer:** Row-wise sharded in-memory learner state (CSR sparse response matrix), replicated 50,000-item bank, and periodic 5-second checkpoint store.
5. **Security & Monitoring Layer:** TLS/at-rest encryption, RBAC, and 500 ms heartbeat monitoring.

---

## Repository Structure

```text
AI-Adaptive-Assessment-HPC/
├── irt.c                   # Primary OpenMP benchmark kernel (exact source from Report Appendix A)
├── irt_optimized.c         # Optimized OpenMP kernel (parallel ingestion, dynamic scheduling, SIMD)
├── cluster_sim.c           # Modules 3 & 4 distributed-memory primitives & HA failover simulator
├── Makefile                # Build, verification, benchmark, and simulation targets
├── scripts/
│   ├── benchmark.sh        # Multi-thread sweep script (Linux / macOS / WSL / Git Bash)
│   ├── benchmark.ps1       # Multi-thread sweep script (Windows PowerShell)
│   └── plot_results.py     # Generates Figure 1 (Phase Profile, Amdahl/Gustafson Speedup, Efficiency)
├── .gitignore
├── LICENSE
└── README.md
```

---

## Quick Start

### Prerequisites
* **C Compiler with OpenMP support:** GCC (`gcc >= 9`) on Linux/macOS or MinGW-w64 / MSYS2 on Windows.
* **Python 3** with `matplotlib` and `numpy` *(optional, for plotting benchmark charts)*.

### 1. Build & Run the Core Benchmark (`irt.c`)

Using the exact command from **Appendix A** of the final report:

```bash
gcc -O2 -fopenmp irt.c -o irt -lm
```

Verify deterministic thread consistency (**Appendix B**, $N = 200,000$):

```bash
./irt 200000 1
./irt 200000 4
```

Expected output verification (identical statistics across thread counts):
```text
N=200000 T=1 mean=-0.0066 sd=1.5322 median_bin_cum=103395
N=200000 T=4 mean=-0.0066 sd=1.5322 median_bin_cum=103395
```

Run the full multi-core scaling sweep:

```bash
for T in 1 2 4 8 16; do ./irt 2000000 $T; done
```

Or use the included `Makefile` and scripts:

```bash
# Build all targets (irt, irt_optimized, cluster_sim)
make all

# Run Appendix B verification check
make test

# Run automated 3-run averaged sweep and export benchmark_results.csv
bash scripts/benchmark.sh 200000 3

# Generate 3-panel performance visualization (performance_plots.png)
python3 scripts/plot_results.py
```

On **Windows (PowerShell)**:
```powershell
.\scripts\benchmark.ps1 -N 200000 -Runs 3
python scripts\plot_results.py
```

### 2. Run the Optimized OpenMP Kernel (`irt_optimized.c`)

Implements the Section 10 & Section 13 recommendations—parallelized ingestion (removing the 5% serial bottleneck), `schedule(dynamic, 256)`, `#pragma omp simd reduction(+:g,h)`, and lock-free thread-local histogramming:

```bash
gcc -O2 -fopenmp irt_optimized.c -o irt_optimized -lm
./irt_optimized 200000 4
```

### 3. Run the Distributed & Fault-Tolerance Cluster Simulator (`cluster_sim.c`)

Simulates the **Hybrid Star-of-Clusters** topology across 4 regions (16 active workers + 4 pre-warmed standbys), executing **Broadcast, Scatter (CSR), Gather, Reduction, Prefix Sum, Distributed BFS item-exposure auditing**, and a live **worker failure injection -> standby failover -> failback recovery** cycle:

```bash
gcc -O2 -fopenmp cluster_sim.c -o cluster_sim -lm
./cluster_sim 20000 4
```

---

## Performance Profile & Scalability Analysis

### Single-Thread Baseline Profile (`irt.c`, $N = 200,000$, 3-run average)

| Phase | Execution Type | Time (s) | Share |
| :--- | :--- | :---: | :---: |
| Ingestion / response decoding | Serial | 0.0412 | 5.0% |
| Ability estimation (2PL IRT) + item selection | Parallel (`omp parallel for`) | 0.7882 | 95.0% |
| Cohort statistics (mean & variance) | Parallel (`reduction`) | 0.0002 | ~0.0% |
| Percentile table (histogram + prefix sum) | Serial | 0.0003 | ~0.0% |
| **Total** | — | **0.8299** | **100%** |

* **Measured Serial Fraction:** $s \approx 0.050$ (Amdahl ceiling $= 1/s = 20\times$)
* **Baseline Single-Thread Throughput:** $\approx 241,000\text{ learners/s}$

### Projected Scaling (Amdahl Strong Scaling vs. Gustafson Weak Scaling)

| Threads / Nodes ($n$) | Amdahl Speedup | Strong-Scaling Efficiency | Gustafson Scaled Speedup | Projected Throughput (k learners/s) |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 1.00x | 100.0% | 1.00x | 241 |
| 2 | 1.90x | 95.2% | 1.95x | 458 |
| 4 | 3.48x | 87.0% | 3.85x | 838 |
| 8 | 5.93x | 74.1% | 7.65x | 1,429 |
| 16 | 9.14x | 57.1% | 15.25x | 2,203 |
| 32 | 12.55x | 39.2% | 30.45x | 3,025 |
| 64 | 15.42x | 24.1% | 60.85x | 3,716 |

---

## Course Module Coverage (Modules 1–5)

* **Modules 1 & 2 (HPC Architectures & Parallelism):** Paradigm comparison (Cluster + Cloud Burst over Grid/Quantum), Flynn's taxonomy (MIMD regional clusters + SIMD GPU/vector units), and hybrid MPI + OpenMP + CUDA model selection.
* **Module 3 (Distributed Memory Systems):** Hybrid star-of-clusters topology, row-wise CSR sparse learner-item partitioning, distributed BFS over the item-exposure graph, and collective communication primitives (`Broadcast`, `Scatter`, `Gather`, `Reduction`, `Prefix Sum`).
* **Module 4 (Cluster Computing & High Availability):** Active-standby cluster design with 500 ms heartbeats, 1.5 s fault detection (3 missed beats), 5 s periodic checkpointing, < 3 s failover, failback controller, and $99.9975\%$ shard availability ($A = 1 - (1 - 0.995)^2$).
* **Module 5 (OpenMP Strategy):** Fork-join parallelism, `schedule(static)` vs `schedule(dynamic, 256)`, lock-free `reduction(+:sum, sq)`, `#pragma omp simd`, and NUMA first-touch locality.

---

## UN SDG Alignment

| SDG | Target | Project Contribution |
| :--- | :--- | :--- |
| **SDG 9** — Industry, Innovation & Infrastructure | 9.1, 9.5 | Fault-tolerant national assessment infrastructure powered by HPC and AI |
| **SDG 4** — Quality Education | 4.1, 4.5 | Real-time adaptive difficulty improves measurement accuracy and learner engagement |
| **SDG 10** — Reduced Inequalities | 10.2 | Elastic regional clusters serve students reliably in under-resourced regions |
| **SDG 16** — Strong Institutions | 16.6 | Consistent national reporting, proctoring analytics, and auditable human-in-the-loop governance |

---

## Team & Academic Context

* **Institute:** Noida Institute of Engineering and Technology (NIET), Greater Noida
* **Program:** B.Tech, Artificial Intelligence and Machine Learning (Section AIML-D, Semester III)
* **Course:** High Performance Computing (`CCSAI0302`)
* **Faculty Mentor:** Ms. Purnima Pal

| Team Member | Roll Number | Role |
| :--- | :--- | :--- |
| **Shrijan Yadav** | `2501331530248` | HPC Industry Analyst |
| **Trishir Agarwal** | `2501331530280` | Computing Architecture Specialist |
| **Vishwesh Singh Visen** | `2501331530295` | Parallel Processing Engineer |
| **Suyash Singh** | `2501331530272` | Network & Reliability Engineer |
| **Syed Azzaman Abbas Rizvi** | `2501331530275` | Performance & Optimization Specialist |

---

## License

This project is released under the [MIT License](LICENSE).
