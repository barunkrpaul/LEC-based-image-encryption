# Phase 0–2 Report: Key Schedule, LEC Geometry, and the LEC-CSLM

## Phase 0 — Plaintext-dependent key schedule

H = SHA-256(K_ext ∥ SHA-256(plain image)), split into K1 (feature-point seed),
K2/K3 (state and phase perturbations), K4 (diffusion IVs). Measured avalanche:
one plaintext bit flip changes 129/256 subkey bits; one key hex digit changes
128/256 (ideal ≈128). The image hash travels as a public ciphertext header;
security rests only on K_ext (Kerckhoffs). This kills the two-time-pad and
chosen-plaintext weaknesses of v1 and propagates to a keystream difference of
≈99.6% for either a one-bit key change or a one-pixel plaintext change.

## Phase 1 — Geometry

30 key-dependent points → Voronoi diagram → the **4 largest empty circles**
(greedy selection over all LEC candidates — Voronoi vertices, boundary
intersections, corners — with a minimum-separation constraint of 0.15·diagonal).
This yields 12 geometric parameters instead of 3, making the computational-
geometry component load-bearing.

## Phase 2 — The LEC-CSLM (final form)

    x_{n+1} = ( L·x_n + γ·x_n(1−x_n) + μ·sin(2π y_n) + β_x ) mod 1
    y_{n+1} = ( L·y_n + γ·y_n(1−y_n) + μ·sin(2π x_n) + β_y ) mod 1

with gain L = 21 (design constant), and μ ∈ [0.5, 1.5], γ ∈ [0.5, 1.9],
β_x, β_y ∈ [0, 1) derived from the four circles' radii/centres folded with
subkeys K2/K3.

**Provable hyperchaos.** The Jacobian is J = [[L+γ(1−2x), 2πμ·cos(2πy)],
[2πμ·cos(2πx), L+γ(1−2y)]]; the mod-1 folding has unit derivative a.e. By
Gershgorin/singular-value bounds, σ_min(J) ≥ L − γ − 2πμ ≥ 21 − 1.9 − 3π ≥ 9.68
for every state and every parameter in the working box, so the map is uniformly
expanding: **attracting orbits cannot exist, and both Lyapunov exponents satisfy
LE ≥ ln(9.68) ≈ 2.27 analytically**. This eliminates periodic windows by
theorem, not by numerical scan — a qualitative advance over the logistic map
and over smooth sine-folded maps.

### Design iterations (documented deliberately — this is the paper's Section 3 story)

1. *Sine-folded coupled logistic* (|sin(π(4x(1−x)+μsin πy+β))|): the validation
   battery found genuine periodic windows (e.g., a period-6 orbit at μ=0.8367,
   LE₁=−0.067) — the same structural disease as the logistic map.
2. *Sine chaotification with gain λ=21*: shrank the windows but a superstable
   absorbing corner survived (x=y=1 fixed with LE₁≈−27 for β=(k+½)/λ), because
   both nonlinear terms vanish simultaneously at the corner. Smooth |sin|
   folding always retains critical points, hence windows dense in parameter
   space.
3. *Uniformly expanding torus form (final)*: dominant linear gain + mod-1
   folding gives the singular-value bound above. Windows are impossible.

## Validation results (all measured, camera 512×512, 256-bit test key)

| Check | Result | Verdict |
|---|---|---|
| Lyapunov sweep, working range (400 μ values) | min LE₂ = 3.011, max LE₁ = 3.071 | PASS (≥ bound 2.27) |
| Adversarial scan (29 β pairs × 3 γ × 30 μ) | worst LE₂ = 2.999 | PASS |
| 0-1 chaos test (Gottwald–Melbourne) | K = 0.9987 | PASS |
| Sample entropy vs logistic | 2.149 vs 0.580 | 3.7× richer |
| Keystream byte entropy (10⁶ bytes) | 7.999811 / 8 | PASS |
| Chi-square uniformity (255 dof) | 261.9 < 293.25 | PASS |
| NIST SP 800-22 subset (7 tests, 8×10⁶ bits) | all p ∈ [0.11, 0.99] | ALL PASS |
| Keystream throughput (pure Python) | 10.4 Mbit/s | baseline |
| Key avalanche → keystream | 99.58 % bytes differ | PASS |
| Plaintext avalanche → keystream | 99.59 % bytes differ | PASS |

Keystream extraction: interleave x/y sequences, K_i = floor(s_i·10¹⁴) mod 256,
1000-iteration burn-in.

## Notes for the manuscript

- The NIST subset here covers 7 of the 15 SP 800-22 tests; before submission,
  run the full official suite (100 sequences × 10⁶ bits with proportion and
  p-value-uniformity analysis) — reviewers increasingly ask for this exact
  protocol.
- Key space: 2²⁵⁶ external key; effective chaotic parameter space to be argued
  from (x0, y0, μ, γ, β_x, β_y) at double precision in the cryptanalysis
  section, alongside a discussion of finite-precision degradation (the uniform
  expansion argument also mitigates dynamical degradation, worth one paragraph).
- Fixed-point vs IEEE-754 reproducibility contract still to be specified in
  Phase 3–4.

## Next: Phase 3–4

2D cross-channel permutation from the (x, y) sequences, keyed two-pass chained
diffusion with K4 IVs, then the full image-level security suite (local Shannon
entropy with critical values, chi-square on cipher histograms, all-black/white,
noise/cropping robustness, comparison table).
