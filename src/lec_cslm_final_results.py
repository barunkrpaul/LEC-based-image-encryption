"""
Final-results experiment for the LEC-CSLM v2 cipher:

1. REAL USC-SIPI test images (Lena, Baboon/Mandrill, Peppers, 512x512
   colour, downloaded from a public GitHub mirror of the standard set).
2. Numba-JIT optimised keystream generation and chained diffusion,
   giving the publishable throughput figure (the pure-Python numbers
   from lec_cslm_phase34.py remain as the reference implementation).

The optimised kernels are bit-exact re-implementations of the pure
Python ones; equality is asserted at runtime before any measurement.
"""

from __future__ import annotations

import time

import cv2
import matplotlib

matplotlib.use("Agg")
import numpy as np
from numba import njit

import lec_cslm_phase34 as p34
from lec_cslm_phase34 import (chi_square, adjacent_correlation,
                              inter_channel_correlation,
                              local_shannon_entropy, npcr_uaci,
                              recovery_metrics, shannon_entropy,
                              figure_image, derive_cipher_material)
from lec_cslm_phase02 import LAMBDA, HALF_PI, SIN_COEF

# --- repository-relative paths (works from any clone location) ---
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_ROOT = _os.path.dirname(_HERE)
FIG_DIR = _os.path.join(_ROOT, "results", "figures")
DATA_DIR = _os.path.join(_ROOT, "data")
_os.makedirs(FIG_DIR, exist_ok=True)
_os.makedirs(DATA_DIR, exist_ok=True)


# ----------------------------------------------------------------------
# Numba kernels (bit-exact ports of the reference implementation)
# ----------------------------------------------------------------------


_C0 = SIN_COEF[0]
_C1 = SIN_COEF[1]
_C2 = SIN_COEF[2]
_C3 = SIN_COEF[3]
_C4 = SIN_COEF[4]
_C5 = SIN_COEF[5]
_C6 = SIN_COEF[6]
_C7 = SIN_COEF[7]
_C8 = SIN_COEF[8]
_C9 = SIN_COEF[9]
_C10 = SIN_COEF[10]
_C11 = SIN_COEF[11]


@njit(cache=True)
def _psin(u):
    """Portable sin(2 pi u), identical to lec_cslm_phase02.psin."""
    v = 4.0 * u
    q = np.floor(v)
    t = v - q
    if q == 1.0 or q == 3.0:
        t = 1.0 - t
    x = HALF_PI * t
    x2 = x * x
    acc = _C11
    acc = acc * x2 + _C10
    acc = acc * x2 + _C9
    acc = acc * x2 + _C8
    acc = acc * x2 + _C7
    acc = acc * x2 + _C6
    acc = acc * x2 + _C5
    acc = acc * x2 + _C4
    acc = acc * x2 + _C3
    acc = acc * x2 + _C2
    acc = acc * x2 + _C1
    acc = acc * x2 + _C0
    val = acc * x
    return -val if q >= 2.0 else val


@njit(cache=True)
def _iterate_kernel(x0, y0, mu, g, bx, by, length, burn_in, out):
    x, y = x0, y0
    for _ in range(burn_in):
        nx = (LAMBDA * x + g * x * (1.0 - x) + mu * _psin(y) + bx) % 1.0
        y = (LAMBDA * y + g * y * (1.0 - y) + mu * _psin(x) + by) % 1.0
        x = nx
    for i in range(length):
        nx = (LAMBDA * x + g * x * (1.0 - x) + mu * _psin(y) + bx) % 1.0
        y = (LAMBDA * y + g * y * (1.0 - y) + mu * _psin(x) + by) % 1.0
        x = nx
        out[2 * i] = x
        out[2 * i + 1] = y


@njit(cache=True)
def _diffuse_kernel(p, k, iv1, iv2, c):
    n = p.shape[0]
    prev = iv1
    for i in range(n):
        prev = k[i] ^ ((p[i] + prev) & 0xFF)
        c[i] = prev
    prev = iv2
    for i in range(n - 1, -1, -1):
        prev = k[i] ^ ((c[i] + prev) & 0xFF)
        c[i] = prev


@njit(cache=True)
def _undiffuse_kernel(c, k, iv1, iv2, out):
    n = c.shape[0]
    mid = np.empty(n, dtype=np.int64)
    for i in range(n - 1, -1, -1):
        prev = iv2 if i == n - 1 else c[i + 1]
        mid[i] = ((k[i] ^ c[i]) - prev) & 0xFF
    for i in range(n):
        prev = iv1 if i == 0 else mid[i - 1]
        out[i] = ((k[i] ^ mid[i]) - prev) & 0xFF


def fast_material(external_key: str, img_hash: bytes, m: int, n: int,
                  c: int):
    """Same geometry/schedule as the reference, numba sequence kernel."""
    ks = p34._schedule_from_hash(external_key, img_hash)
    import lec_cslm_phase02 as p02
    points = p02.generate_points(ks.k1_point_seed, p34.N_POINTS,
                                 width=n, height=m)
    circles, _ = p02.k_largest_empty_circles(points, width=n, height=m,
                                             k=4)
    params = p02.derive_map_parameters(circles, ks, m, n)
    total = m * n * c
    half = (total + 1) // 2
    buf = np.empty(2 * half)
    _iterate_kernel(params.x0, params.y0, params.mu, params.gamma,
                    params.beta_x, params.beta_y, half, p34.BURN_IN, buf)
    s = buf[:total]
    perm = np.argsort(s, kind="stable")
    keystream = (np.floor(s * 1e14) % 256).astype(np.uint8)
    return perm, keystream, ks


def fast_encrypt(image: np.ndarray, key: str):
    import hashlib
    h = hashlib.sha256(image.tobytes()).digest()
    m, n = image.shape[:2]
    ch = 1 if image.ndim == 2 else image.shape[2]
    perm, keystream, ks = fast_material(key, h, m, n, ch)
    flat = image.ravel()[perm].astype(np.int64)
    out = np.empty_like(flat)
    _diffuse_kernel(flat, keystream.astype(np.int64), ks.k4_ivs[0],
                    ks.k4_ivs[1], out)
    return out.astype(np.uint8).reshape(image.shape), h


def fast_decrypt(cipher: np.ndarray, key: str, header: bytes):
    m, n = cipher.shape[:2]
    ch = 1 if cipher.ndim == 2 else cipher.shape[2]
    perm, keystream, ks = fast_material(key, header, m, n, ch)
    out = np.empty(cipher.size, dtype=np.int64)
    _undiffuse_kernel(cipher.ravel().astype(np.int64),
                      keystream.astype(np.int64), ks.k4_ivs[0],
                      ks.k4_ivs[1], out)
    inv = np.empty_like(out)
    inv[perm] = out
    return inv.astype(np.uint8).reshape(cipher.shape)


# ----------------------------------------------------------------------
# Experiment
# ----------------------------------------------------------------------


def main() -> None:
    key = ("3f7a1c9e5b2d8f04a6c3e1795d0b8e2f"
           "c4a7d19b6e3f8c25a09d7b4e1f6c3a58")
    images = {}
    for name in ("lena", "baboon", "peppers"):
        img = cv2.cvtColor(cv2.imread(_os.path.join(DATA_DIR, f"{name}.tif")),
                           cv2.COLOR_BGR2RGB)
        images[name.capitalize()] = img

    print("=" * 72)
    print("LEC-CSLM v2 — FINAL RESULTS ON REAL USC-SIPI IMAGES "
          "(512x512 colour)")
    print("=" * 72)

    # Bit-exactness of the optimised path vs the reference
    ref_c, ref_h = p34.encrypt(images["Lena"], key)
    fast_c, fast_h = fast_encrypt(images["Lena"], key)
    assert ref_h == fast_h and np.array_equal(ref_c, fast_c), \
        "optimised path diverges from reference"
    print("\nOptimised (numba) path verified bit-exact against the "
          "reference implementation.")

    rows = []
    for i, (name, img) in enumerate(images.items(), 1):
        print(f"\n### {name}  shape={img.shape}")
        # warm (JIT already compiled by the check above)
        t0 = time.perf_counter()
        cipher, header = fast_encrypt(img, key)
        t_enc = time.perf_counter() - t0
        t0 = time.perf_counter()
        recovered = fast_decrypt(cipher, key, header)
        t_dec = time.perf_counter() - t0

        rec = recovery_metrics(img, recovered)
        g_ent = shannon_entropy(cipher)
        l_ent, l_ok = local_shannon_entropy(cipher)
        chi, chi_ok = chi_square(cipher)
        cor_c = adjacent_correlation(cipher)
        icc_p = inter_channel_correlation(img)
        icc_c = inter_channel_correlation(cipher)

        mod = img.copy()
        mod[37, 91, 1] ^= 1
        cmod, _ = fast_encrypt(mod, key)
        npcr, uaci = npcr_uaci(cipher, cmod)

        key2 = key[:-1] + "9"
        wrong = fast_decrypt(cipher, key2, header)
        wrong_ok = not np.array_equal(wrong, img)

        mbits = img.size * 8 / 1e6
        print(f"    Recovered exactly: {rec['identical']}  "
              f"(MSE={rec['mse']}, SSIM={rec['ssim']:.4f})")
        print(f"    Entropy: global={g_ent:.6f}  local={l_ent:.6f} "
              f"[{'PASS' if l_ok else 'FAIL'}]   chi2={chi:.2f} "
              f"[{'PASS' if chi_ok else 'FAIL'}]")
        print(f"    Cipher corr H/V/D = {cor_c['H']:.4f}/"
              f"{cor_c['V']:.4f}/{cor_c['D']:.4f}   "
              f"inter-ch {icc_p:.4f} -> {icc_c:.4f}")
        print(f"    NPCR={npcr:.4f}%  UACI={uaci:.4f}%   "
              f"wrong-key fails={wrong_ok}")
        print(f"    Optimised timing: enc {t_enc * 1000:.1f} ms, "
              f"dec {t_dec * 1000:.1f} ms  "
              f"-> {mbits / t_enc:.1f} Mbit/s enc, "
              f"{mbits / t_dec:.1f} Mbit/s dec")

        figure_image(f"{name} (USC-SIPI 512)", img, cipher, recovered,
                     _os.path.join(FIG_DIR, f"final_fig_{name.lower()}.png"))
        rows.append((name, rec["identical"], g_ent, l_ok, chi_ok,
                     npcr, uaci, wrong_ok, mbits / t_enc))

    ok = all(r[1] and r[3] and r[4] and r[7] for r in rows)
    print("\n" + "=" * 72)
    print("FINAL VERIFICATION (real USC-SIPI images)")
    print(f"  All recovered exactly / all statistical tests pass: {ok}")
    print(f"  NPCR: {min(r[5] for r in rows):.4f}-"
          f"{max(r[5] for r in rows):.4f} %   "
          f"UACI: {min(r[6] for r in rows):.4f}-"
          f"{max(r[6] for r in rows):.4f} %")
    print(f"  Optimised throughput: "
          f"{min(r[8] for r in rows):.1f}-{max(r[8] for r in rows):.1f}"
          f" Mbit/s (numba single-thread)")
    print("=" * 72)


if __name__ == "__main__":
    main()
