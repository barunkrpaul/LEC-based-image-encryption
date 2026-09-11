# LEC-CSLM: Provably Hyperchaotic Image Encryption with Voronoi Largest-Empty-Circle Parameter Generation

Reference implementation and full experimental pipeline for the paper:

> B. Kr Paul, U. K. Das, and K. Giri, "A Provably Hyperchaotic Image Encryption Scheme with
> Voronoi Largest-Empty-Circle Parameter Generation and Plaintext-Dependent Key
> Scheduling," *manuscript under preparation*, 2026.

---

## What this is

An image cipher whose two historically weakest links are secured by
construction rather than by measurement:

1. **The chaotic source.** The LEC-CSLM is a 2D map on the torus,

   ```
   x[n+1] = (L·x[n] + γ·x[n](1−x[n]) + μ·sin(2π·y[n]) + βx) mod 1
   y[n+1] = (L·y[n] + γ·y[n](1−y[n]) + μ·sin(2π·x[n]) + βy) mod 1
   ```

   with L = 21. Because the smallest singular value of the Jacobian obeys
   σ_min(J) ≥ L − γ − 2πμ ≥ 9.68 at **every** state and parameter, the map is
   uniformly expanding: attracting orbits cannot exist, and both Lyapunov
   exponents provably exceed ln(9.68) ≈ 2.27. Periodic windows are excluded by
   theorem, not by numerical scan.

2. **The key schedule.** `H = SHA-256(K ‖ SHA-256(P))` binds every keystream to
   its own plaintext, so the chosen-plaintext keystream-recovery attack that
   breaks classical permutation–XOR chaotic ciphers is structurally
   inapplicable. The 32-byte image hash travels as a public header; all security
   rests on the 256-bit key (Kerckhoffs).

Map parameters are derived from the **four largest empty circles** of a
key-dependent Voronoi diagram — a classical computational-geometry object used
here as a key-to-parameter transducer.

## Headline results (USC-SIPI, 512×512×3)

| Metric | Lena | Baboon | Peppers |
|---|---|---|---|
| Exact recovery | ✅ MSE 0, SSIM 1 | ✅ | ✅ |
| Cipher entropy | 7.999766 | 7.999799 | 7.999741 |
| NPCR (%) | 99.6026 | 99.6152 | 99.6118 |
| UACI (%) | 33.4503 | 33.4388 | 33.4904 |
| Inter-channel corr. | 0.828 → 0.013 | 0.429 → 0.016 | 0.543 → 0.017 |
| Throughput (enc) | ~38–42 Mbit/s (Numba, single thread) | | |

Theoretical ideals are NPCR 99.6094 % and UACI 33.4635 %.

Keystreams pass a 50-sequence × 1,050,000-bit, 15-test NIST SP 800-22 protocol
using both official criteria (pass proportion and p-value uniformity). See
[`docs/NIST_Report.md`](docs/NIST_Report.md) for the one marginal result and
its diagnostics — reported honestly rather than omitted.

## Repository layout

```
src/
  lec_cslm_phase02.py       Key schedule, Voronoi/LEC geometry, the LEC-CSLM,
                            and the chaos-validation battery (bifurcation,
                            Lyapunov spectrum, 0-1 test, sample entropy)
  lec_cslm_phase34.py       Full cipher + image-level security suite
  lec_cslm_final_results.py Numba-optimised path + USC-SIPI final results
  nist_protocol.py          Multi-sequence NIST SP 800-22 runner
  legacy/                   v1 prototype (logistic map) kept for the ablation
                            reported in the paper
docs/                       Phase reports, cryptanalysis, comparison table
results/figures/            Figures used in the manuscript
results/logs/               Raw console output of every run
results/nist_results.json   Per-sequence NIST p-values (50 sequences)
data/                       Test images (not tracked; see below)
```

## Installation

```bash
git clone https://github.com/<your-username>/lec-cslm-image-encryption.git
cd lec-cslm-image-encryption
pip install -r requirements.txt
```

Python 3.12. `numba` is optional and needed only for the optimised timing runs.

### Test images

The USC-SIPI images are not redistributed here. Fetch them into `data/`:

```bash
mkdir -p data
BASE=https://raw.githubusercontent.com/mohammadimtiazz/standard-test-images-for-Image-Processing/master/standard_test_images
curl -L -o data/lena.tif    $BASE/lena_color_512.tif
curl -L -o data/baboon.tif  $BASE/mandril_color.tif
curl -L -o data/peppers.tif $BASE/peppers_color.tif
```

Or download them from the official source at https://sipi.usc.edu/database/ and
rename to `lena.tif`, `baboon.tif`, `peppers.tif`.

## Reproducing the paper

```bash
cd src

# Chaos validation: bifurcation, Lyapunov spectrum, 0-1 test, NIST subset  (~10 min)
python3 lec_cslm_phase02.py

# Full cipher + security suite on built-in images                          (~15 min)
python3 lec_cslm_phase34.py

# Final USC-SIPI results with the optimised kernels                        (~1 min)
python3 lec_cslm_final_results.py
```

Figures are written to `results/figures/`. Every number in the manuscript comes
from these three scripts; the archived console output is in `results/logs/`.

### NIST SP 800-22

The runner needs an external reference implementation (not vendored, to respect
its own licence):

```bash
mkdir -p external && cd external
git clone https://github.com/dj-on-github/sp800_22_tests.git
cd ../src

python3 nist_protocol.py 0 10      # sequences 0–9, resumable
python3 nist_protocol.py summary   # proportion + uniformity criteria
```

Results accumulate in `results/nist_results.json`, so the run can be stopped and
resumed. Roughly 50 s per sequence. For the camera-ready table, run 100
sequences.

> **Note.** The `nistrng` PyPI package was evaluated and rejected: it fails
> *truly random* input with p = 0.0000 on three tests. Use the reference
> implementation above.

## Using the cipher

```python
import sys; sys.path.insert(0, "src")
import cv2
from lec_cslm_phase34 import encrypt, decrypt

img = cv2.cvtColor(cv2.imread("data/lena.tif"), cv2.COLOR_BGR2RGB)
key = "3f7a1c9e5b2d8f04a6c3e1795d0b8e2fc4a7d19b6e3f8c25a09d7b4e1f6c3a58"

cipher, header = encrypt(img, key)      # header = SHA-256(plain image)
recovered = decrypt(cipher, key, header)
assert (recovered == img).all()
```

The header is public and must accompany the ciphertext; it reveals nothing
recoverable about the plaintext (preimage resistance) but is required for
decryption.

## Known limitations (stated deliberately)

- **Deterministic encryption.** The same (key, image) always yields the same
  ciphertext, so an adversary can detect *plaintext equality* across
  transmissions. Remedy, at no structural cost: hash a 64-bit per-encryption
  nonce into `H` and carry it in the header. Experiments here use the
  deterministic form for reproducibility.
- **Floating-point contract.** Decryption requires bit-exact keystream
  regeneration. All arithmetic is IEEE-754 binary64, round-to-nearest; the only
  transcendental is `sin`, whose cross-libm rounding is not guaranteed.
  Heterogeneous deployment needs either a bundled correctly-rounded sine or the
  fixed-point (Q1.62) port. The reference and Numba paths are asserted
  bit-exact at runtime on x86-64/glibc.
- **Research code.** This is a research prototype for reproducing the paper, not
  a hardened production cipher. It has not been independently audited.

## Citing

See [`CITATION.cff`](CITATION.cff). Please cite the paper once published.

## Licence

MIT — see [`LICENSE`](LICENSE). The USC-SIPI images and the external SP 800-22
suite carry their own terms.
