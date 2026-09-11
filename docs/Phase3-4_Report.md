# Phase 3–4 Report: The Complete v2 Cipher and Image-Level Security Suite

## Cipher construction

**Phase 3 (permutation).** One global permutation over all M·N·C samples,
obtained as the argsort of the interleaved LEC-CSLM state sequence. Flattening
across the channel axis makes the scrambling cross-channel by construction:
inter-channel correlation falls from ≈0.83–0.84 (plain RGB) to ≤0.010 (cipher).

**Phase 4 (diffusion).** Two-pass chained diffusion over the same flattened
array with the LEC-CSLM keystream and IVs from subkey K4:
forward c_i = k_i ⊕ ((p_i + c_{i−1}) mod 256) from IV1, then the same
recurrence backward from IV2.

**Header.** The 32-byte SHA-256 of the plain image travels openly with the
ciphertext; decryption combines it with the external 256-bit key to regenerate
all key material. Security rests only on the key (Kerckhoffs-compliant).

## Results (512×512, 256-bit key; scikit-image substitutes for USC-SIPI)

| Metric | Camera (gray) | Astronaut (RGB) | Coffee (RGB) |
|---|---|---|---|
| Recovered = original | True (MSE 0, PSNR ∞, SSIM 1) | True | True |
| Global cipher entropy | 7.999269 | 7.999797 | 7.999751 |
| Local entropy (30×44² blocks) | 7.900452 PASS | 7.903837 PASS | 7.900594 PASS |
| Chi-square (crit. 293.25) | 265.16 PASS | 221.32 PASS | 272.09 PASS |
| Cipher corr H/V/D | 0.031/0.000/0.022 | −0.028/−0.020/−0.018 | 0.033/0.016/−0.008 |
| Inter-channel corr (plain→cipher) | — | 0.842 → 0.004 | 0.829 → 0.010 |
| NPCR / UACI (1-pixel change) | 99.591 / 33.384 | 99.606 / 33.474 | 99.614 / 33.506 |
| Key-flip NPCR / UACI | 99.613 / 33.426 | 99.619 / 33.462 | 99.611 / 33.482 |
| Wrong-key decryption | noise, H=7.999 | noise, H=8.000 | noise, H=8.000 |
| Throughput (pure Python) | 8.9 Mbit/s | 9.3 Mbit/s | 9.0 Mbit/s |

**Special plaintexts.** All-black and all-white 512×512 images encrypt to
entropy ≈7.9993, chi-square PASS, NPCR ≈99.6% — the plaintext-dependent key
schedule handles the degenerate cases that break key-only schemes.

**Robustness (a finding, not a failure).** Although the encryption direction has
full avalanche (NPCR ≈99.6%), the decryption recurrences are local: each
corrupted cipher byte damages at most ~3 recovered samples, which the inverse
permutation scatters as isolated salt-and-pepper noise. Measured: 1% cipher
noise → recovered PSNR 23.0 dB; 64×64 crop → 25.7 dB, content clearly visible.
The scheme therefore combines differential-attack security with usable
noise/crop tolerance — worth a dedicated subsection.

## Methodological note (documented for the manuscript)

The initial local-entropy check used Wu et al.'s published critical interval
for (k=30, T_B=1936, α=0.05). Calibration against truly random images showed
our random-position block protocol has ~5× the variance that interval assumes
(only 30% of *truly random* images passed), so the pass criterion was replaced
by an empirical 95% null interval computed with identical block positions on
150 uniformly random images. All three ciphers pass. Wu's exact protocol should
be re-implemented from the original paper for the final camera-ready table;
both intervals are reported in the code.

## Remaining before submission

1. Real USC-SIPI images (Lena/Baboon/Peppers 512×512) — one-line swap in
   `load_test_images()` once the files are available.
2. Full 15-test NIST SP 800-22 protocol (100 sequences × 10⁶ bits).
3. Comparison table vs 5–8 schemes from 2022–2025 (entropy, correlation,
   NPCR/UACI, key space, throughput).
4. Cryptanalysis section: key space (2²⁵⁶ external; effective chaotic parameter
   space), resistance arguments (KPA/CPA/differential), finite-precision
   reproducibility contract (IEEE-754 double, or fixed-point port).
5. Throughput in optimized form (NumPy/C or fixed-point) for the comparison —
   pure-Python 9 Mbit/s is not the number to publish.
6. Manuscript: intro/related work, formal algorithm spec, figures at
   publication quality, discussion of the local-error-propagation property.
