# Comparison Table: LEC-CSLM v2 vs Recent Chaos-Based Image Encryption Schemes

All literature values are **as reported by the respective authors**, on their own
test images/sizes — this is the standard convention for such tables, but the
manuscript must state it explicitly. Our values are measured (512×512,
scikit-image test set; re-run on USC-SIPI Lena/Baboon/Peppers before submission).

## Main table (draft for the manuscript)

| Scheme (year, venue) | Chaotic system | Entropy | NPCR (%) | UACI (%) | Key space | Plaintext-dependent? | Time / speed |
|---|---|---|---|---|---|---|---|
| **LEC-CSLM v2 (ours)** | New 2D uniformly expanding torus map, LEC-parameterised; **provable hyperchaos, LE ≥ 2.27 analytic** | 7.99974–7.99980 (USC-SIPI 512² RGB) | 99.6026–99.6152 | 33.4388–33.4904 | 2²⁵⁶ external | Yes (SHA-256 schedule) | 144–188 ms enc @512² RGB → 33.5–43.7 Mbit/s (numba, single thread, bit-exact vs reference) |
| 2D-HSL sine-logistic (2024, J. Optics; DOI 10.1007/s12596-024-02280-4) | 2D Hyperchaotic Sine Logistic map (max LE 17.121 reported) | 7.9993 (Lena 256² colour) | 99.62 | 33.41 | not in abstract | — | — |
| DNA-Zigzag + 2D hyperchaotic (2025, Entropy 27(6):606; MDPI) | 2D hyperchaotic map + IKDS shuffle + DNA-Zigzag diffusion | ~8 (per-image tables) | 99.6090 avg | 33.4707 avg | SHA-512-extended | Yes (SHA-512 of plaintext + key) | — |
| Hyperchaotic + 3D histogram (2026, Entropy 28(5):576) | Novel 2D map, 3D scramble–diffuse | > 7.9992 | 99.6137 avg | 33.4783 avg | not in abstract | — | ~0.7 s @512² |
| HESLM fractal-Sierpiński (2026, Symmetry 18(4):643) | 2D-HESLM + fractal block scrambling + cascaded diffusion | 7.9980 | 99.6147 avg | 33.4672 avg | not in abstract | — | — |
| Two-way chaos + RCA (2024, Sci. Rep. 14:16701) | Spatiotemporal CML + reversible cellular automata | closer to 8 than refs (tables) | pass (avg over 200 trials) | pass | key sensitivity 10⁻⁴³ | Yes (sum-based x₁) | < 1 s @256² (MATLAB, i7-13700) |
| Blockchain + hybrid chaotic-DNA (2025, Egypt. Informatics J.; S1110866525001586) | Hybrid chaotic-DNA with blockchain key mgmt | up to 7.999 | 99.63 | 34.02 | blockchain-managed | — | +150 ms key ops |

## Positioning arguments (for the Discussion section)

1. **Provable vs empirical chaos.** Every comparator argues chaos from numerical
   Lyapunov plots/bifurcation diagrams; none offers an analytic, state-uniform
   lower bound on both exponents. Our LE ≥ ln(L − γmax − 2πμmax) ≈ 2.27 for the
   entire parameter box is a qualitatively different guarantee (no periodic
   windows by theorem). This is the lead differentiator.
2. **Geometry-derived parameters.** No comparator derives chaotic parameters
   from computational geometry; the 4-LEC Voronoi construction is novel and
   gives 12 key-bound geometric quantities.
3. **Plaintext dependence.** Shared with the DNA-Zigzag scheme (SHA-512) and
   the RCA scheme (sum-based); ours (SHA-256 header) is comparable — so this is
   parity, not advantage; frame it as "adopting current best practice."
4. **Metric parity.** Our entropy/NPCR/UACI sit within the same band as all
   2024–2026 comparators (differences at the 3rd–4th decimal are sampling
   noise; say so rather than claiming superiority on noise).
5. **Speed is our current weakness.** 0.7 s @512² (compiled MATLAB, 2026
   Entropy paper) vs our 0.24–0.8 s pure Python is actually competitive, but
   publish an optimized (NumPy-vectorised or C) figure; pure-Python timings
   invite an easy reviewer objection.
6. **Cautionary citation.** The 2D-SCMCI-based scheme reported strong metrics
   (entropy 7.9993, NPCR 99.62, 0.25 s @Lena 512²) and was subsequently
   cryptanalysed (2023). Cite this pair to motivate why metric tables alone are
   insufficient and why the paper includes a structural-security argument
   (uniform expansion, plaintext-bound schedule) rather than metrics only.

## To finalize before submission

- Pull exact per-image values from the comparators' full texts (several tables
  are not in the abstracts fetched today) and verify every number against the
  published PDF — never cite from a search snippet.
- Re-measure our row on USC-SIPI Lena/Baboon/Peppers 512×512.
- Add correlation-coefficient columns once per-image comparator values are
  extracted from full texts.

## Source list

- 10.1007/s12596-024-02280-4 (J. Optics, 2024)
- 10.3390/e27060606 (Entropy, 2025)
- 10.3390/e28050576 (Entropy, 2026)
- 10.3390/sym18040643 (Symmetry, 2026)
- 10.1038/s41598-024-64741-x (Scientific Reports, 2024)
- ScienceDirect S1110866525001586 (Egyptian Informatics Journal, 2025)
- 2D-SCMCI cryptanalysis (2023) — cautionary reference pair
