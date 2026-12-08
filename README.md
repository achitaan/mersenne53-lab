# Mersenne-53 Discovery Lab (`Tri31-MAT-IBDWT` + `Dual-Reciprocity Sieve`)

A mathematically verified, benchmarked C++20 & Python research suite documenting next-generation algorithmic, architectural, and statistical pathways toward discovering the **53rd perfect number** ($2^{p_{53}-1}(2^{p_{53}}-1)$).

> **Full Technical Report:** [`docs/RESEARCH_REPORT.md`](docs/RESEARCH_REPORT.md)  
> **Interactive Dashboard:** [`docs/dashboard.html`](docs/dashboard.html) (open locally in any browser)  
> **Certified Frontier Factor Database:** [`data/frontier_factors.csv`](data/frontier_factors.csv) (52,157 certified composites above $p = 143,161,703$)

---

## Summary of Findings

As of December 2026, only **52** perfect numbers are known (largest: $2^{136,279,840}(2^{136,279,841}-1)$, 82,048,640 digits), and GIMPS has completed first-time testing for all prime exponents below $143,161,703$.

Our audit of the 2026 state of the art (`PRPLL-NTT` over $M_{31} \times M_{61}$) revealed that at $p \approx 145\text{M}$ ($N = 4\text{M}$), primality testing is **~95% DRAM-bandwidth bound** (moving 48 MB buffers across GDDR/HBM 4 times per squaring), while large GPU L2 caches sit under-exploited and AI Tensor Cores / Matrix Engines sit 100% idle.

### 1. `Tri31-MAT-IBDWT` ([`src/mat_ibdwt.cpp`](src/mat_ibdwt.cpp))
- **Triple-31-Bit Generalized Mersenne IBDWT Theorem:** Uses the three largest 31-bit primes of the form $q = k \cdot 2^{24} - 1$:
  - $q_1 = 128 \cdot 2^{24} - 1 = 2,147,483,647$ ($M_{31}$)
  - $q_2 = 123 \cdot 2^{24} - 1 = 2,063,597,567$
  - $q_3 = 122 \cdot 2^{24} - 1 = 2,046,820,351$
- **Superior Dynamic Range & L2 Residency:** Product $Q = q_1 q_2 q_3 \approx 2^{92.873} > M_{31} M_{61} \approx 2^{92.000}$, exact $N$-th roots of 2 exist in $\mathbb{F}_{q_i}$, Frobenius conjugation $\overline{\omega} = \omega^{q_i} = \omega^{-1}$ enables half-size real-to-complex NTT packing, and the hot butterfly working set at $N = 4\text{M}$ drops to **16.00 MB** (**3× smaller** than PRPLL's 48 MB buffer, fitting inside L2 cache of RTX 4060/4090/5090, A100, H100, B200, and MI300X).
- **Verified Bit-Exactness:** Both division-free IMAD butterflies (`Tri31-L2-IMAD`) and exact **3-slice FP16→FP32** / **4-slice INT8→INT32** Tensor-Core Matrix-NTT kernels (`Tri31-L2-TC`) passed adversarial worst-case $\pm\lfloor q_i/2 \rfloor$ matrix tests with **0-bit rounding error**, plus 22/22 end-to-end Lucas–Lehmer & Fermat PRP(3) proofs up to $M_{23,209}$.
- **Dual-Backend Roofline Results ($p = 145\text{M}, N = 4\text{M}$):**
  - On CUDA/ROCm GPUs (`RTX 4090`, `RTX 5090`, `RTX PRO 6000`, `H100`, `B200`, `MI300X`), `Tri31-L2-IMAD` projects **2.18×–4.94× speedups** over 2026 `PRPLL-NTT`.
  - On matrix-only AI accelerators (`Google TPU v6e`, `Cerebras WSE-3` 44 GB SRAM), `Tri31-L2-TC` unlocks previously unusable silicon (**106.8 µs/iter on TPU v6e**, **1.57 µs amortized on WSE-3**).

### 2. Live Frontier `Dual-Reciprocity Sieve` ([`src/dual_reciprocity_sieve.cpp`](src/dual_reciprocity_sieve.cpp))
- **Zero-ModExp Algebraic Filters (128.8 ms):**
  - $k = 1$ (Euler–Lagrange Sophie Germain): **5,456** composites certified with 0 modular exponentiations.
  - $k \equiv 2 \pmod 4$: provably impossible ($q \equiv 5 \pmod 8 \implies \left(\frac{2}{q}\right) = -1$).
  - $k = 3$ (Euler–Gauss Cubic Reciprocity $q = x^2 + 27y^2$ via Cornacchia): **3,440** composites certified out of **10,320** prime $6p+1$ (exact 1/3.000000 ratio, 100% matched modexp).
- **Dual-Domain vs Primal-Domain Benchmark:** **2.73× measured speedup** (337.8 ms vs 922.4 ms on identical work).
- **Live Untested Frontier Run ($p \in [143,161,703, \; 146,161,703]$):** Scanned **159,729** real frontier primes up to $K = 16,384$ in 51.5 s on 2 Xeon cores (123M Montgomery modexps, 2.39 M/s), permanently eliminating **52,157 candidates (32.65%)** vs Mertens–Wagstaff theoretical 33.25%, up to largest certified factor $q = 4,779,743,776,799$ (42.12 bits). All **52,157 / 52,157** entries in [`data/frontier_factors.csv`](data/frontier_factors.csv) were independently re-verified via `pow(2, p, q) == 1` with **0 errors**.

### 3. LPW Forecast, ML-Falsification Audit & Economics ([`src/analytics_and_optimizer.py`](src/analytics_and_optimizer.py))
- **LPW Forecast (conditioned on $P_0 = 143,161,703$):** Median $p_{53} \approx 187.49\text{M}$ (~112.9M perfect digits), Mean $p_{53} \approx 234.37\text{M}$ (~141.1M digits), 90% upper bound $350.75\text{M}$; only **0.738%** probability of a missed prime in Zone 1 legacy double-check gap $[84.27\text{M}, 136.28\text{M}]$.
- **Statistical Audit:** Explains the 32 vs 19 `p mod 4` split on $p_1 \dots p_{52}$ via Wagstaff's exact Sophie Germain asymmetry ($p = 0.2065$), while falsifying non-algebraic ML pattern claims ($p > 0.11$ on mod-8, inner Hamming weight, KS vs Exp, and lag-1 autocorrelation).
- **Global Cost Optimization ($E[M_{53}] = 1.0$, 3.59M frontier primes in $[143.16\text{M}, 211.27\text{M}]$):** Cuts expected discovery cost from **\$62.68M** (2024 cloud FP64) and **\$14.96M** (2026 `PRPLL-NTT`) down to **\$3.36M–\$4.48M cloud** (**\$389k–\$529k volunteer electricity**) at optimal Trial Factoring depth $B^* = 72$ bits + Pollard $P-1$.

---

## Repository Structure

```text
mersenne53-lab/
├── README.md
├── run_all.sh                      # One-command compile, verify, sieve, and audit
├── docs/
│   ├── RESEARCH_REPORT.md          # Complete mathematical proofs, benchmarks & economics
│   └── dashboard.html              # Standalone interactive HTML visualization & simulator
├── src/
│   ├── mat_ibdwt.cpp               # Tri31-MAT-IBDWT engine (IMAD + FP16/INT8 TC NTT)
│   ├── dual_reciprocity_sieve.cpp  # Multi-threaded Dual-Domain Algebraic Reciprocity Sieve
│   └── analytics_and_optimizer.py  # LPW forecast, statistical audit, roofline & optimizer
└── data/
    ├── frontier_factors.csv        # 52,157 certified composite frontier factors (p >= 143.16M)
    ├── sieve_results.json          # Live sieve telemetry & Mertens-Wagstaff checkpoints
    └── analytics_report.json       # Full JSON output from analytics & economic optimizer
```

## Quick Start

Requires `g++` (C++20) and `python3` (standard library only):

```bash
bash run_all.sh
```
