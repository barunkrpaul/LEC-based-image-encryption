# NIST SP 800-22 Report — LEC-CSLM Keystream (Full 15-Test Protocol)

## Protocol

50 independent sequences × 1,050,000 bits (sized so all 15 tests are eligible;
overlapping-template requires ≥ 1,028,016). Each sequence is generated from a
distinct 256-bit external key through the complete pipeline (key schedule →
Voronoi geometry → LEC-CSLM → keystream). Test code:
dj-on-github/sp800_22_tests, validated in-session on truly random data
(15/15 eligible-pass). The `nistrng` PyPI package was evaluated first and
**rejected**: it fails truly random input with p = 0.0000 on three tests and
overflows internally — do not use it.

Pass criteria: per-sequence p ≥ 0.01; proportion over N must exceed
(1−α) − 3·√(α(1−α)/N). For the four tests whose stored statistic is the
minimum over k sub-p-values (serial k=2, cumulative-sums k=2, random-excursion
k=18, variant k=18), the correct expected pass rate is (1−α)^k and the
threshold is adjusted accordingly; the p-value-uniformity criterion applies
only to single-p tests (the minimum of uniforms is not uniform).

## Result: 14/15 formally pass; monobit marginal

Every test except monobit passes its proportion criterion, and every single-p
test passes uniformity (P_T from 0.031 to 0.974). Monobit: 47/50 = 0.940
against a 0.948 threshold.

**Diagnostics all point to statistical fluctuation, not generator bias:**
- The 3 failing p-values are 0.0042, 0.0071, 0.0092 — marginal, not the
  ~10⁻¹⁰ of a biased generator.
- All 3 occurred within the first 37 draws; 0 in the final 13.
- KS test of the 50 monobit p-values against U(0,1): p = 0.27 (uniform).
- Mean z² = 1.28, inside the 95% CI [0.60, 1.40] → no variance excess, so no
  evidence of serial correlation either.
- Pooled bit balance across 75,497,472 fresh keystream bits: ones fraction
  0.5000402, z = 0.70 → no bias detectable down to 0.035%.

## Required before submission

1. Run the official protocol: 100 sequences × 10⁶ bits (nist_protocol.py
   scales directly; ~80 min on this hardware, less with the numba path). At
   N=100 the monobit question resolves decisively (under the fluctuation
   hypothesis, expected ≈1 additional failure → 96–97/100 vs threshold 96.02).
2. If — contrary to all diagnostics — monobit persists below threshold at
   N=100, the standard remedy is a whitening fold in the extraction
   (K_i = b₂ᵢ ⊕ b₂ᵢ₊₁ from consecutive chaotic bytes); this halves keystream
   rate (still > 16 Mbit/s optimised) and would need the suite re-run.
3. The reference implementation samples ONE random template for the
   non-overlapping-template test; the official NIST suite runs all 148
   templates. State this in the manuscript or run the official C suite
   (sts-2.1.2) for the camera-ready table.
4. Record the exact protocol text above in the paper's experimental section —
   reviewers increasingly check whether "passes NIST" means the real
   two-criterion protocol or a single-sequence run.

## Session integrity notes (methodological honesty)

Two of our own errors were caught and corrected during this work: (i) numpy
uint8 bits fed to the test suite made `(bit×2)−1` overflow to 255, producing
false p=0.0000 results — all contaminated data was purged and recomputed;
(ii) an initial summary applied the single-p threshold and uniformity test to
min-aggregated statistics, producing three spurious FAILs. Sequence integrity
was verified by fingerprint (no overflow signatures) and by bit-exact
recomputation of an early sequence (14/14 deterministic tests reproduce; the
non-overlapping-template difference traced to the implementation's
SystemRandom template choice).
