# LEC-CSLM: Provably Hyperchaotic Image Encryption with Voronoi Largest-Empty-Circle Parameter Generation

Reference implementation and full experimental pipeline for the paper:

> B. Kr Paul, U. K. Das, and K. Giri, "A Provably Hyperchaotic Image Encryption Scheme with
> Largest Voronoi Circle Parameter Generation and Plaintext-Dependent Key
> Scheduling," manuscript submitted for publication, 2026.

**Version 3 (September 2026): platform-independent.** The key material, and
therefore every keystream and ciphertext, is now bit-identical on every
IEEE-754 platform (x86-64 Linux, Google Colab, Apple Silicon macOS). Version 2
computed the Voronoi geometry and the sine in ordinary floating point; last-bit
differences between platforms (for example Intel/Linux and Apple M1) changed the
key material, so a ciphertext could fail to decrypt on another computer.
Version 3 fixes both sources:

* **Exact geometry.** The 30 feature points lie on a 1/16-pixel lattice and are
  drawn from SHA-256 in counter mode. The largest-empty-circle candidates
  (Voronoi vertices, Voronoi-edge/boundary intersections, corners) are computed
  and compared in exact rational arithmetic; only the four chosen circles are
  converted to floating point, with correctly rounded division and square root.
* **Portable sine.** `sin(2*pi*u)` is evaluated by exact quadrant reduction and a
  fixed Taylor polynomial (degree 23, Horner form) that uses only `+`, `-`, `*`.
  Maximum deviation from the true sine: 7.2e-16.

The version 2 results are kept in `results/archive_v2/` and `docs/archive_v2/`.

## The scheme in brief

1. **Key schedule.** `H = SHA-256(K || SHA-256(P))` binds every keystream to its
   own plaintext; the 32-byte image hash travels as a public header.
2. **Geometry.** Key-derived feature points -> Voronoi diagram -> the four largest
   empty circles -> map parameters (fine-digit folding).
3. **LEC-CSLM map** on the torus, with gain L = 21:

   ```
   x[n+1] = (L*x[n] + g*x[n]*(1-x[n]) + mu*sin(2*pi*y[n]) + bx) mod 1
   y[n+1] = (L*y[n] + g*y[n]*(1-y[n]) + mu*sin(2*pi*x[n]) + by) mod 1
   ```

   The smallest singular value of the Jacobian is at least
   L - g - 2*pi*mu >= 21 - 1.9 - 3*pi = 9.675 > 9.67 for every state and parameter,
   so both Lyapunov exponents exceed ln 9.67 = 2.27 and periodic windows are
   excluded by theorem.
4. **Cipher.** One global cross-channel permutation, then two-pass chained diffusion.

## Headline results (USC-SIPI, 512x512x3, test key)

| Metric | Lena | Baboon | Peppers |
|---|---|---|---|
| Exact recovery | yes | yes | yes |
| Cipher entropy | 7.999774 | 7.999817 | 7.999778 |
| NPCR (%) | 99.6145 | 99.6128 | 99.6115 |
| UACI (%) | 33.4597 | 33.5043 | 33.4652 |
| Inter-channel corr. | 0.828 -> 0.009 | 0.429 -> 0.017 | 0.543 -> 0.018 |

NIST SP 800-22 (official NIST STS 2.1.2, 100 sequences x 1,050,000 bits, all 15
tests, default parameters): 187 of 188 sub-tests pass; one of the 148
non-overlapping templates reached 95/100 (minimum 96). A control run on
`os.urandom` data gave the same outcome, which matches the expected
false-alarm rate (about 0.6 chance failures over 188 sub-tests).

Platform checks (`cross_platform_check.py`, logs in `results/logs/`): the key
material and the Lena ciphertext are bit-identical on the reference x86-64 Linux
system, on a second x86-64 Linux system with different library versions
(Python 3.13, NumPy 2.5, Numba 0.68), and on an arm64 Linux system running on
Apple silicon.

Timing (512x512x3, single thread, median of 20 runs, Numba kernels): 189-205 ms
per image (30.8-33.3 Mbit/s), measured in an arm64 Linux virtual machine on a
MacBook Air; see `results/logs/timing_arm64_linux_vm.txt`.

## Repository layout

```
src/
  lec_cslm_phase02.py        key schedule, exact geometry, LEC-CSLM map with the
                             portable sine, chaos-validation battery
  lec_cslm_phase34.py        full cipher (reference implementation) + metrics
  lec_cslm_final_results.py  Numba kernels (bit-exact with the reference)
  legacy/                    v1 prototype and the old Python NIST runner
reproduce_paper.py           every number in the paper except timings, figures, NIST
make_journal_figures.py      Figs. 1-4 and the graphical abstract (journal format)
nist_sts_protocol.py         100-sequence official NIST STS run + Table 1 (LaTeX)
timing_benchmark_mac.py      timing benchmark (Table 2)
cross_platform_check.py      checks that a computer reproduces the key material
                             and ciphertexts bit for bit
notebooks/                   Google Colab notebooks (figures, NIST test)
results/
  paper_values.json          all numbers from reproduce_paper.py
  figures/                   figures used in the manuscript (PDF + PNG)
  nist_sts/                  official NIST report and per-sequence p-values
  nist_sts_control/          NIST control run on os.urandom data
  logs/                      console output of every run
  archive_v2/                results of version 2 (superseded)
data/                        test images (not tracked; see below)
```

## Installation

```bash
git clone https://github.com/barunkrpaul/LEC-based-image-encryption.git
cd LEC-based-image-encryption
pip install -r requirements.txt
```

### Test images

```bash
mkdir -p data
BASE=https://raw.githubusercontent.com/mohammadimtiazz/standard-test-images-for-Image-Processing/master/standard_test_images
curl -L -o data/lena.tif    $BASE/lena_color_512.tif
curl -L -o data/baboon.tif  $BASE/mandril_color.tif
curl -L -o data/peppers.tif $BASE/peppers_color.tif
```

## Reproducing the paper

```bash
python reproduce_paper.py          # Sections 2-4, about 3 minutes
python make_journal_figures.py     # Figs. 1-4 + graphical abstract, about 1 minute
python cross_platform_check.py     # should end with "ALL SAME"
python timing_benchmark_mac.py     # timings (run on the machine you report)
```

The NIST test needs the official NIST STS 2.1.2 (C code). Build `assess` from
https://csrc.nist.gov/projects/random-bit-generation/documentation-and-software
and run

```bash
python nist_sts_protocol.py --sts /path/to/sts-2.1.2 --n 100
python nist_sts_protocol.py --sts /path/to/sts-2.1.2 --n 100 --control
```

## Using the cipher

```python
import sys; sys.path.insert(0, "src")
import cv2
from lec_cslm_final_results import fast_encrypt, fast_decrypt

img = cv2.cvtColor(cv2.imread("data/lena.tif"), cv2.COLOR_BGR2RGB)
key = "3f7a1c9e5b2d8f04a6c3e1795d0b8e2fc4a7d19b6e3f8c25a09d7b4e1f6c3a58"
cipher, header = fast_encrypt(img, key)     # header = SHA-256(plain image)
assert (fast_decrypt(cipher, key, header) == img).all()
```

## Known limitations

- **Deterministic encryption and public header.** The same (key, image) always
  yields the same ciphertext, and the header is the unkeyed digest SHA-256(P),
  so plaintext equality can be detected and a guessed plaintext can be
  confirmed without the key. Remedy: carry a 64-bit per-encryption nonce in the
  header and replace the public digest by a keyed digest of the nonce and the
  image (for example HMAC-SHA-256 under the key).
- **Floating point.** Version 3 needs only IEEE-754 binary64 arithmetic without
  fused multiply-add contraction, which holds for CPython and for Numba in its
  default mode.
- **Research code.** Not independently audited.

## Licence

MIT. The USC-SIPI images and the NIST STS carry their own terms.
