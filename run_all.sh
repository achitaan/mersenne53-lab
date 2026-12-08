#!/usr/bin/env bash
set -euo pipefail

mkdir -p build data

echo "[1/4] Compiling Tri31-MAT-IBDWT & Dual-Reciprocity Sieve..."
g++ -O3 -std=c++20 -march=native -Wall -Wextra src/mat_ibdwt.cpp -o build/mat_ibdwt
g++ -O3 -std=c++20 -march=native -pthread -Wall -Wextra src/dual_reciprocity_sieve.cpp -o build/dual_reciprocity_sieve

echo "[2/4] Running Tri31-MAT-IBDWT Verification Suite..."
./build/mat_ibdwt

echo "[3/4] Running Live Frontier Dual-Reciprocity Sieve (p >= 143,161,703)..."
./build/dual_reciprocity_sieve

echo "[4/4] Running Analytics, Roofline Model & Independent Factor Certification..."
python3 src/analytics_and_optimizer.py
python3 -c "
import csv
n = 0
with open('data/frontier_factors.csv') as f:
    for row in csv.DictReader(f):
        p, k, q = int(row['exponent_p']), int(row['k']), int(row['factor_q'])
        assert q == 2 * k * p + 1 and pow(2, p, q) == 1
        n += 1
print(f'Independent audit passed: {n:,}/{n:,} frontier factors certified.')
"
