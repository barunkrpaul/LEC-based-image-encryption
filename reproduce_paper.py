"""
Reproduces every number reported in the LEC-CSLM paper (version 3,
platform-independent geometry and sine), except the timings
(timing_benchmark_mac.py), the figures (make_journal_figures.py) and the
NIST test (nist_sts_protocol.py).

Run from the repository root (next to src/ and data/):
    python reproduce_paper.py
Writes results/paper_values.json and prints a report.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

import numpy as np

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2  # noqa: E402
from skimage import data, img_as_ubyte  # noqa: E402
from skimage.metrics import peak_signal_noise_ratio  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
import lec_cslm_phase02 as p02  # noqa: E402
import lec_cslm_phase34 as p34  # noqa: E402
import lec_cslm_final_results as fr  # noqa: E402

KEY = ("3f7a1c9e5b2d8f04a6c3e1795d0b8e2f"
       "c4a7d19b6e3f8c25a09d7b4e1f6c3a58")
# Wu et al. (2013) local-entropy critical intervals, k = 30, T_B = 1936
WU = {"0.05": (7.901901305, 7.903037329), "0.01": (7.901722822, 7.903215812),
      "0.001": (7.901515698, 7.903422936)}
OUT: dict = {}


def det_ints(label: str, count: int, bound: int) -> list[int]:
    """Deterministic test positions from SHA-256 (library independent)."""
    out, ctr = [], 0
    while len(out) < count:
        d = hashlib.sha256(f"{label}-{ctr}".encode()).digest()
        ctr += 1
        v = int.from_bytes(d[:8], "big")
        out.append(v % bound)
    return out


def load(name: str) -> np.ndarray:
    img = cv2.imread(os.path.join(ROOT, "data", f"{name}.tif"))
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def section2_3() -> None:
    print("Section 2 and 3 (cameraman plaintext, as in lec_cslm_phase02)")
    camera = img_as_ubyte(data.camera())
    m, n = camera.shape
    ks = p02.derive_key_schedule(KEY, camera)
    cam2 = camera.copy()
    cam2[0, 0] ^= 1
    ks2 = p02.derive_key_schedule(KEY, cam2)
    bits = bin(int.from_bytes(ks.digest, "big") ^
               int.from_bytes(ks2.digest, "big")).count("1")
    pts = p02.generate_points(ks.k1_point_seed, 30, width=n, height=m)
    circ, _ = p02.k_largest_empty_circles(pts, width=n, height=m, k=4)
    par = p02.derive_map_parameters(circ, ks, m, n)
    OUT["subkey_bits_changed"] = bits
    OUT["camera_circles"] = circ.round(6).tolist()
    OUT["camera_params"] = list(par.as_tuple())
    print(f"  one plaintext bit -> {bits}/256 subkey bits change")
    print("  circles:", np.round(circ, 3).tolist())
    print("  params x0,y0,mu,gamma,bx,by:", [round(v, 6) for v in par.as_tuple()])

    mus = np.linspace(0.0, 2.0, 400)
    le = np.array([p02.lyapunov_spectrum(mu, par.gamma, par.beta_x,
                                         par.beta_y, n_iter=1500,
                                         burn_in=300) for mu in mus])
    work = (mus >= p02.MU_MIN) & (mus <= p02.MU_MAX)
    OUT["le_sweep_min_LE2"] = float(le[work, 1].min())
    OUT["le_sweep_max_LE1"] = float(le[work, 0].max())
    OUT["analytic_bound"] = p02.analytic_le_bound()
    print(f"  LE sweep (400 mu): min LE2 = {OUT['le_sweep_min_LE2']:.3f}, "
          f"max LE1 = {OUT['le_sweep_max_LE1']:.3f}, bound "
          f"{OUT['analytic_bound']:.4f}")

    t0 = time.time()
    phi = (5 ** 0.5 - 1) / 2
    worst = np.inf
    for i in range(29):
        bx, by = (i + 0.5) / 29, ((i + 0.5) * phi) % 1.0
        for g in (0.5, 1.2, 1.9):
            for mu in np.linspace(p02.MU_MIN, p02.MU_MAX, 30):
                worst = min(worst, p02.lyapunov_spectrum(
                    mu, g, bx, by, n_iter=1500, burn_in=300)[1])
    OUT["scan_worst_LE2"] = float(worst)
    print(f"  scan 29 phase pairs x 3 gamma x 30 mu (2610): worst LE2 = "
          f"{worst:.3f}  ({time.time() - t0:.0f} s)")

    xs, _ = p02.iterate_lec_cslm(par, 5000)
    OUT["zero_one_K"] = p02.zero_one_test(xs)
    OUT["sampen_lec"] = p02.sample_entropy(xs[:2000])
    OUT["sampen_logistic"] = p02.sample_entropy(
        p02.classic_logistic(0.31, 3.99, 2000))
    ksb = p02.generate_keystream(par, 1_000_000)
    OUT["keystream_entropy"] = p02.byte_entropy(ksb)
    OUT["keystream_chi2"] = p02.chi_square_uniformity(ksb)[0]
    print(f"  0-1 test K = {OUT['zero_one_K']:.4f}; SampEn {OUT['sampen_lec']:.3f}"
          f" vs logistic {OUT['sampen_logistic']:.3f}")
    print(f"  keystream 1e6 bytes: entropy {OUT['keystream_entropy']:.6f}, "
          f"chi2 {OUT['keystream_chi2']:.1f}")
    keystream_chi2_spread()


def keystream_chi2_spread(n_keys: int = 60) -> None:
    """Chi-square p-values of 1e6-byte keystreams for further keys; they
    should be uniformly distributed if the keystream bytes are uniform."""
    from scipy.stats import chi2, kstest
    ps = []
    for i in range(n_keys):
        key = hashlib.sha256(f"chi-{i}".encode()).hexdigest()
        ks = p34._schedule_from_hash(key, hashlib.sha256(b"img").digest())
        pts = p02.generate_points(ks.k1_point_seed, 30, 512, 512)
        circ, _ = p02.k_largest_empty_circles(pts, 512, 512, 4)
        par = p02.derive_map_parameters(circ, ks, 512, 512)
        buf = np.empty(1_000_000)
        fr._iterate_kernel(*par.as_tuple(), 500_000, 1000, buf)
        k = (np.floor(buf * 1e14) % 256).astype(np.uint8)
        obs = np.bincount(k, minlength=256)
        e = k.size / 256
        ps.append(float(chi2.sf(((obs - e) ** 2 / e).sum(), 255)))
    ps = np.array(ps)
    OUT["keystream_chi2_p"] = float(chi2.sf(OUT["keystream_chi2"], 255))
    OUT["chi2_spread"] = {"keys": n_keys, "frac_below_0.05": float(np.mean(ps < 0.05)),
                          "frac_below_0.01": float(np.mean(ps < 0.01)),
                          "ks_uniform_p": float(kstest(ps, "uniform").pvalue)}
    print(f"  keystream chi2 p = {OUT['keystream_chi2_p']:.4f}; over {n_keys} further keys: "
          f"{OUT['chi2_spread']['frac_below_0.05']:.3f} below 0.05, KS uniformity p = "
          f"{OUT['chi2_spread']['ks_uniform_p']:.3f}")


def section4() -> None:
    print("\nSection 4 (USC-SIPI images, fast path)")
    table = {}
    for name in ("lena", "baboon", "peppers"):
        img = load(name)
        c, h = fr.fast_encrypt(img, KEY)
        rec = fr.fast_decrypt(c, KEY, h)
        mod = img.copy()
        mod[37, 91, 1] ^= 1
        cm, _ = fr.fast_encrypt(mod, KEY)
        npcr, uaci = p34.npcr_uaci(c, cm)
        l_ent, l_ok = p34.local_shannon_entropy(c)
        chi, _ = p34.chi_square(c)
        cor = p34.adjacent_correlation(c)
        wrong = fr.fast_decrypt(c, KEY[:-1] + "9", h)
        row = {"exact": bool(np.array_equal(rec, img)),
               "entropy": p34.shannon_entropy(c), "local_entropy": l_ent,
               "local_pass_null": bool(l_ok),
               "local_in_wu": {a: bool(lo <= l_ent <= hi)
                               for a, (lo, hi) in WU.items()},
               "chi2": chi, "corr": cor,
               "interch_plain": p34.inter_channel_correlation(img),
               "interch_cipher": p34.inter_channel_correlation(c),
               "npcr": npcr, "uaci": uaci,
               "wrong_key_entropy": p34.shannon_entropy(wrong),
               "cipher_sha256": hashlib.sha256(c.tobytes()).hexdigest()}
        table[name] = row
        print(f"  {name:<8} exact={row['exact']} H={row['entropy']:.6f} "
              f"local={l_ent:.6f}({'pass' if l_ok else 'FAIL'}; Wu .05 "
              f"{row['local_in_wu']['0.05']}, .01 {row['local_in_wu']['0.01']})"
              f" chi2={chi:.2f}")
        print(f"           corr H/V/D={cor['H']:.4f}/{cor['V']:.4f}/{cor['D']:.4f}"
              f" inter {row['interch_plain']:.4f}->{row['interch_cipher']:.4f}"
              f" NPCR={npcr:.4f} UACI={uaci:.4f} wrongkeyH="
              f"{row['wrong_key_entropy']:.4f}")
    OUT["table2"] = table


def avalanche() -> None:
    print("\nAvalanche (Lena)")
    img = load("lena")
    c0, _ = fr.fast_encrypt(img, KEY)
    k = int(KEY, 16)
    kn, ku = [], []
    for b in det_ints("keybit", 32, 256):
        key2 = format(k ^ (1 << b), "064x")
        c, _ = fr.fast_encrypt(img, key2)
        a, u = p34.npcr_uaci(c0, c)
        kn.append(a)
        ku.append(u)
    pn, pu = [], []
    flat = img.size
    for pos, bit in zip(det_ints("pixel", 16, flat), det_ints("pbit", 16, 8)):
        mod = img.copy().ravel()
        mod[pos] ^= 1 << bit
        c, _ = fr.fast_encrypt(mod.reshape(img.shape), KEY)
        a, u = p34.npcr_uaci(c0, c)
        pn.append(a)
        pu.append(u)
    OUT["avalanche_key"] = {"npcr_mean": float(np.mean(kn)), "npcr_min": float(np.min(kn)),
                            "npcr_std": float(np.std(kn)), "uaci_mean": float(np.mean(ku)),
                            "uaci_min": float(np.min(ku))}
    OUT["avalanche_pixel"] = {"npcr_mean": float(np.mean(pn)), "npcr_min": float(np.min(pn)),
                              "uaci_mean": float(np.mean(pu)), "uaci_min": float(np.min(pu))}
    print("  32 key-bit flips:", {k2: round(v, 4) for k2, v in OUT["avalanche_key"].items()})
    print("  16 pixel-bit flips:", {k2: round(v, 4) for k2, v in OUT["avalanche_pixel"].items()})


def degenerate_and_robustness() -> None:
    print("\nDegenerate plaintexts and robustness")
    out = {}
    for name, img in (("black", np.zeros((512, 512), np.uint8)),
                      ("white", np.full((512, 512), 255, np.uint8))):
        c, h = fr.fast_encrypt(img, KEY)
        mod = img.copy()
        mod[100, 100] ^= 1
        c2, _ = fr.fast_encrypt(mod, KEY)
        npcr, uaci = p34.npcr_uaci(c, c2)
        out[name] = {"entropy": p34.shannon_entropy(c),
                     "chi2": p34.chi_square(c)[0], "npcr": npcr,
                     "exact": bool(np.array_equal(fr.fast_decrypt(c, KEY, h), img))}
        print(f"  all-{name}: " + ", ".join(f"{k2}={v:.4f}" if isinstance(v, float)
                                            else f"{k2}={v}" for k2, v in out[name].items()))
    cam = cv2.resize(img_as_ubyte(data.camera()), (512, 512),
                     interpolation=cv2.INTER_AREA)
    c, h = fr.fast_encrypt(cam, KEY)
    noisy = c.copy().ravel()
    pos = det_ints("noise", int(0.01 * noisy.size), noisy.size)
    val = det_ints("noiseval", len(pos), 256)
    noisy[pos] = val
    p_noise = peak_signal_noise_ratio(cam, fr.fast_decrypt(noisy.reshape(c.shape), KEY, h))
    crop = c.copy()
    crop[:64, :64] = 0
    p_crop = peak_signal_noise_ratio(cam, fr.fast_decrypt(crop, KEY, h))
    out["psnr_noise_1pct"] = float(p_noise)
    out["psnr_crop_64"] = float(p_crop)
    print(f"  1% noise on cipher -> PSNR {p_noise:.2f} dB; 64x64 zeroed -> {p_crop:.2f} dB")
    OUT["degenerate_robustness"] = out


def main() -> None:
    t0 = time.time()
    section2_3()
    section4()
    avalanche()
    degenerate_and_robustness()
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "paper_values.json"), "w") as fh:
        json.dump(OUT, fh, indent=1)
    print(f"\nDone in {time.time() - t0:.0f} s -> results/paper_values.json")


if __name__ == "__main__":
    main()
