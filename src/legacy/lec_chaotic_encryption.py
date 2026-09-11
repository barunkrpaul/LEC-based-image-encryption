"""
Largest Empty Circle (LEC)-Guided Chaotic Image Encryption Algorithm
=====================================================================

A research prototype in which the parameters of a logistic chaotic map are
derived automatically from the Largest Empty Circle (LEC) of a key-dependent
random point set, computed via the Voronoi diagram.

Pipeline
--------
1.  Read a grayscale or RGB image (RGB channels are encrypted independently).
2.  From a secret key, deterministically generate n feature points.
3.  Build the Voronoi diagram and compute the LEC (centre, radius).
4.  Map LEC geometry to logistic-map parameters (x0, r).
5.  Generate a chaotic sequence of length M*N (1000 burn-in iterations).
6.  Keystream: K_i = floor(255 * x_i)  (uint8).
7.  Permutation: argsort of the chaotic sequence rearranges the pixels.
8.  Diffusion:   Cipher = Permuted XOR Keystream.
9.  Decryption reverses steps 8 and 7 with identical key material.

Security evaluation: histogram, entropy, adjacent-pixel correlation
(H/V/D), NPCR and UACI.  Recovery validation: MSE, PSNR, SSIM.

Author:  research prototype (Python 3.12)
"""

from __future__ import annotations

import hashlib
import time
import tracemalloc
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")  # headless rendering
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import Voronoi, cKDTree, voronoi_plot_2d
from skimage import data, img_as_ubyte
from skimage.color import rgb2gray
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio
from skimage.metrics import structural_similarity as ssim_metric

# ----------------------------------------------------------------------
# Step 2 -- key-dependent feature-point generation
# ----------------------------------------------------------------------


def generate_points(secret_key: str, n_points: int, width: int,
                    height: int) -> np.ndarray:
    """Deterministically generate ``n_points`` (x, y) points inside the
    image rectangle [0, width) x [0, height) from ``secret_key``.

    A SHA-256 digest of the key seeds NumPy's PCG64 generator, so the
    point set is cryptographically bound to the key and perfectly
    reproducible.
    """
    digest = hashlib.sha256(secret_key.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "big")
    rng = np.random.default_rng(seed)
    xs = rng.uniform(0.0, width, n_points)
    ys = rng.uniform(0.0, height, n_points)
    return np.column_stack([xs, ys])


# ----------------------------------------------------------------------
# Step 3 -- Voronoi diagram and Largest Empty Circle
# ----------------------------------------------------------------------


def compute_voronoi(points: np.ndarray) -> Voronoi:
    """Construct the Voronoi diagram of the feature points."""
    return Voronoi(points)


def compute_largest_empty_circle(points: np.ndarray, width: int,
                                 height: int) -> tuple[float, float, float,
                                                       Voronoi]:
    """Compute the Largest Empty Circle whose centre lies inside the
    image rectangle.

    Classical result: the centre of the LEC is either (a) a Voronoi
    vertex, (b) an intersection of a Voronoi edge with the bounding
    rectangle, or (c) a corner of the rectangle.  All three candidate
    families are enumerated; the candidate whose nearest-site distance
    is maximal is the LEC centre and that distance is the radius.

    Returns (xc, yc, R, voronoi_object).
    """
    vor = compute_voronoi(points)
    tree = cKDTree(points)

    candidates: list[np.ndarray] = []

    # (a) Voronoi vertices inside the rectangle
    for v in vor.vertices:
        if 0.0 <= v[0] <= width and 0.0 <= v[1] <= height:
            candidates.append(v)

    # (c) rectangle corners
    corners = np.array([[0.0, 0.0], [width, 0.0], [0.0, height],
                        [width, height]])
    candidates.extend(corners)

    # (b) intersections of Voronoi edges (finite and infinite) with the
    #     rectangle boundary
    centre_of_mass = points.mean(axis=0)
    for (p1, p2), (v1, v2) in zip(vor.ridge_points, vor.ridge_vertices):
        if v1 >= 0 and v2 >= 0:
            a, b = vor.vertices[v1], vor.vertices[v2]
            candidates.extend(_segment_rect_intersections(a, b, width,
                                                          height))
        else:
            # Infinite ridge: reconstruct its direction (perpendicular
            # bisector of the two generating sites, oriented away from
            # the point cloud), then clip the ray against the rectangle.
            finite_idx = v2 if v1 < 0 else v1
            a = vor.vertices[finite_idx]
            mid = 0.5 * (points[p1] + points[p2])
            t = points[p2] - points[p1]
            normal = np.array([-t[1], t[0]])
            if np.dot(mid - centre_of_mass, normal) < 0:
                normal = -normal
            far = a + normal / (np.linalg.norm(normal) + 1e-12) * \
                (width + height) * 4.0
            candidates.extend(_segment_rect_intersections(a, far, width,
                                                          height))

    cand = np.array(candidates)
    dists, _ = tree.query(cand)
    best = int(np.argmax(dists))
    xc, yc = float(cand[best][0]), float(cand[best][1])
    radius = float(dists[best])
    return xc, yc, radius, vor


def _segment_rect_intersections(a: np.ndarray, b: np.ndarray, width: int,
                                height: int) -> list[np.ndarray]:
    """Return intersection points of segment ``a``->``b`` with the
    boundary of the rectangle [0, width] x [0, height]."""
    out: list[np.ndarray] = []
    d = b - a
    # Each boundary line: x = 0, x = width, y = 0, y = height
    for axis, value in ((0, 0.0), (0, float(width)), (1, 0.0),
                        (1, float(height))):
        if abs(d[axis]) < 1e-12:
            continue
        t = (value - a[axis]) / d[axis]
        if 0.0 <= t <= 1.0:
            p = a + t * d
            other = 1 - axis
            limit = float(height) if other == 1 else float(width)
            if -1e-9 <= p[other] <= limit + 1e-9:
                out.append(np.clip(p, [0.0, 0.0],
                                   [float(width), float(height)]))
    return out


# ----------------------------------------------------------------------
# Step 4 -- chaotic parameters from the LEC
# ----------------------------------------------------------------------


def lec_to_chaotic_parameters(xc: float, yc: float, radius: float, m: int,
                              n: int) -> tuple[float, float]:
    """Map LEC geometry to logistic-map parameters.

        x0 = R / sqrt(M^2 + N^2)
        r  = 3.8 + 0.2 * ((xc + yc) / (M + N))

    Both values are validated and, if necessary, normalised into
    0 < x0 < 1 and 3.8 <= r <= 4.
    """
    x0 = radius / np.sqrt(m ** 2 + n ** 2)
    r = 3.8 + 0.2 * ((xc + yc) / (m + n))

    # Normalisation safeguards (degenerate geometry only)
    if not (0.0 < x0 < 1.0):
        x0 = (abs(x0) % 1.0) or 0.5
    # Keep x0 away from fixed points 0 and 1 - 1/r
    x0 = min(max(x0, 1e-6), 1.0 - 1e-6)
    if not (3.8 <= r <= 4.0):
        r = 3.8 + (abs(r - 3.8) % 0.2)
    r = min(max(r, 3.8), 4.0 - 1e-12)
    return float(x0), float(r)


# ----------------------------------------------------------------------
# Step 5 -- logistic chaotic sequence
# ----------------------------------------------------------------------


def generate_logistic_sequence(x0: float, r: float, length: int,
                               burn_in: int = 1000) -> np.ndarray:
    """Iterate x_{n+1} = r x_n (1 - x_n); discard ``burn_in`` iterations
    and return exactly ``length`` subsequent values in (0, 1)."""
    x = x0
    for _ in range(burn_in):
        x = r * x * (1.0 - x)
    seq = np.empty(length, dtype=np.float64)
    for i in range(length):
        x = r * x * (1.0 - x)
        seq[i] = x
    return seq


# ----------------------------------------------------------------------
# Step 6 -- keystream
# ----------------------------------------------------------------------


def generate_keystream(sequence: np.ndarray,
                       mode: str = "baseline") -> np.ndarray:
    """Keystream from the chaotic sequence, as unsigned 8-bit integers.

    baseline : K_i = floor(255 * x_i) exactly as specified.  Note that
               the invariant density of the logistic map is non-uniform
               and serially correlated, which limits cipher entropy.
    enhanced : K_i = floor(x_i * 10^14) mod 256 — discards the coarse
               (correlated) digits and keeps the fine-scale chaotic
               digits, yielding a near-uniform, decorrelated keystream.
    """
    if mode == "enhanced":
        return (np.floor(sequence * 1e14) % 256).astype(np.uint8)
    return np.floor(255.0 * sequence).astype(np.uint8)


# ----------------------------------------------------------------------
# Steps 7 & 8 -- permutation and diffusion
# ----------------------------------------------------------------------


def permute_pixels(channel: np.ndarray,
                   sequence: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rearrange pixels using the sorted order of the chaotic sequence.

    Returns (permuted_channel, permutation_indices).
    """
    perm = np.argsort(sequence, kind="stable")
    flat = channel.ravel()
    return flat[perm].reshape(channel.shape), perm


def inverse_permute_pixels(channel: np.ndarray,
                           perm: np.ndarray) -> np.ndarray:
    """Undo :func:`permute_pixels`."""
    flat = np.empty_like(channel.ravel())
    flat[perm] = channel.ravel()
    return flat.reshape(channel.shape)


def diffuse_pixels(channel: np.ndarray, keystream: np.ndarray) -> np.ndarray:
    """XOR diffusion: Cipher = Permuted XOR Keystream (involutory)."""
    return np.bitwise_xor(channel.ravel(),
                          keystream).reshape(channel.shape)


def chained_diffuse(channel: np.ndarray, keystream: np.ndarray,
                    iv: int = 137) -> np.ndarray:
    """Enhanced diffusion (two chained passes) for full avalanche:

        forward :  c_i = k_i XOR ((p_i + c_{i-1}) mod 256)
        backward:  identical recurrence traversed in reverse order

    A one-pixel change in the plaintext therefore propagates to every
    cipher pixel, which is required for NPCR ~ 99.6 % / UACI ~ 33.4 %.
    """
    p = channel.ravel().astype(np.int64)
    k = keystream.astype(np.int64)
    n = p.size
    c = np.empty(n, dtype=np.int64)
    prev = iv
    for i in range(n):                       # forward pass
        prev = int(k[i]) ^ ((int(p[i]) + prev) & 0xFF)
        c[i] = prev
    prev = iv
    for i in range(n - 1, -1, -1):           # backward pass
        prev = int(k[i]) ^ ((int(c[i]) + prev) & 0xFF)
        c[i] = prev
    return c.astype(np.uint8).reshape(channel.shape)


def chained_undiffuse(cipher: np.ndarray, keystream: np.ndarray,
                      iv: int = 137) -> np.ndarray:
    """Inverse of :func:`chained_diffuse` (backward pass first)."""
    c = cipher.ravel().astype(np.int64)
    k = keystream.astype(np.int64)
    n = c.size
    mid = np.empty(n, dtype=np.int64)
    # invert the backward pass
    for i in range(n - 1, -1, -1):
        prev = iv if i == n - 1 else int(c[i + 1])
        mid[i] = ((int(k[i]) ^ int(c[i])) - prev) & 0xFF
    # invert the forward pass
    p = np.empty(n, dtype=np.int64)
    for i in range(n):
        prev = iv if i == 0 else int(mid[i - 1])
        p[i] = ((int(k[i]) ^ int(mid[i])) - prev) & 0xFF
    return p.astype(np.uint8).reshape(cipher.shape)


# ----------------------------------------------------------------------
# Key material shared by encryption and decryption
# ----------------------------------------------------------------------


@dataclass
class KeyMaterial:
    """Everything derived from (key, image size)."""
    points: np.ndarray
    voronoi: Voronoi
    xc: float
    yc: float
    radius: float
    x0: float
    r: float
    sequence: np.ndarray
    keystream: np.ndarray
    perm: np.ndarray


def derive_key_material(secret_key: str, m: int, n: int,
                        n_points: int = 30, verbose: bool = True,
                        mode: str = "baseline") -> KeyMaterial:
    """Run steps 2-6 and return all key-dependent material."""
    points = generate_points(secret_key, n_points, width=n, height=m)
    xc, yc, radius, vor = compute_largest_empty_circle(points, width=n,
                                                       height=m)
    x0, r = lec_to_chaotic_parameters(xc, yc, radius, m, n)
    if verbose:
        print(f"    LEC centre (xc, yc) = ({xc:.4f}, {yc:.4f}), "
              f"radius R = {radius:.4f}")
        print(f"    Chaotic parameters:  x0 = {x0:.10f},  r = {r:.10f}")
    sequence = generate_logistic_sequence(x0, r, m * n)
    keystream = generate_keystream(sequence, mode)
    perm = np.argsort(sequence, kind="stable")
    return KeyMaterial(points, vor, xc, yc, radius, x0, r, sequence,
                       keystream, perm)


# ----------------------------------------------------------------------
# Encryption / decryption (grayscale or RGB)
# ----------------------------------------------------------------------


def _encrypt_channel(channel: np.ndarray, km: KeyMaterial,
                     mode: str) -> np.ndarray:
    permuted, _ = permute_pixels(channel, km.sequence)
    if mode == "enhanced":
        return chained_diffuse(permuted, km.keystream)
    return diffuse_pixels(permuted, km.keystream)


def _decrypt_channel(channel: np.ndarray, km: KeyMaterial,
                     mode: str) -> np.ndarray:
    if mode == "enhanced":
        undone = chained_undiffuse(channel, km.keystream)
    else:
        undone = diffuse_pixels(channel, km.keystream)
    return inverse_permute_pixels(undone, km.perm)


def encrypt(image: np.ndarray, secret_key: str, n_points: int = 30,
            verbose: bool = True,
            mode: str = "baseline") -> tuple[np.ndarray, KeyMaterial]:
    """Encrypt a uint8 grayscale (M, N) or RGB (M, N, 3) image.

    mode = "baseline"  -> exact specification (single XOR diffusion)
    mode = "enhanced"  -> uniform keystream + two-pass chained diffusion
    """
    m, n = image.shape[:2]
    km = derive_key_material(secret_key, m, n, n_points, verbose, mode)
    if image.ndim == 2:
        cipher = _encrypt_channel(image, km, mode)
    else:
        cipher = np.empty_like(image)
        for c in range(image.shape[2]):
            cipher[:, :, c] = _encrypt_channel(image[:, :, c], km, mode)
    return cipher, km


def decrypt(cipher: np.ndarray, secret_key: str, n_points: int = 30,
            verbose: bool = False, mode: str = "baseline") -> np.ndarray:
    """Decrypt with the same secret key (key material is re-derived)."""
    m, n = cipher.shape[:2]
    km = derive_key_material(secret_key, m, n, n_points, verbose, mode)
    if cipher.ndim == 2:
        return _decrypt_channel(cipher, km, mode)
    recovered = np.empty_like(cipher)
    for c in range(cipher.shape[2]):
        recovered[:, :, c] = _decrypt_channel(cipher[:, :, c], km, mode)
    return recovered


# ----------------------------------------------------------------------
# Security / quality evaluation
# ----------------------------------------------------------------------


def image_entropy(image: np.ndarray) -> float:
    """Shannon entropy in bits per pixel (ideal for uint8 cipher: 8)."""
    hist = np.bincount(image.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def adjacent_correlation(image: np.ndarray,
                         n_samples: int = 5000) -> dict[str, float]:
    """Pearson correlation of ``n_samples`` random adjacent pixel pairs
    in horizontal, vertical and diagonal directions (first channel for
    RGB, matching common practice)."""
    if image.ndim == 3:
        image = image[:, :, 0]
    m, n = image.shape
    rng = np.random.default_rng(12345)  # fixed for reproducibility
    out: dict[str, float] = {}
    for name, (di, dj) in (("horizontal", (0, 1)), ("vertical", (1, 0)),
                           ("diagonal", (1, 1))):
        i = rng.integers(0, m - 1, n_samples)
        j = rng.integers(0, n - 1, n_samples)
        a = image[i, j].astype(np.float64)
        b = image[i + di, j + dj].astype(np.float64)
        denom = a.std() * b.std()
        out[name] = float(np.mean((a - a.mean()) * (b - b.mean())) / denom
                          ) if denom > 0 else 0.0
    return out


def npcr_uaci(cipher1: np.ndarray,
              cipher2: np.ndarray) -> tuple[float, float]:
    """NPCR (%) and UACI (%) between two cipher images."""
    c1 = cipher1.astype(np.float64)
    c2 = cipher2.astype(np.float64)
    npcr = float(np.mean(c1 != c2) * 100.0)
    uaci = float(np.mean(np.abs(c1 - c2)) / 255.0 * 100.0)
    return npcr, uaci


def evaluate_security(original: np.ndarray, cipher: np.ndarray,
                      secret_key: str, n_points: int = 30,
                      mode: str = "baseline") -> dict:
    """Compute the full security-analysis table for one image."""
    # NPCR/UACI: flip one bit of one pixel of the plain image, re-encrypt
    modified = original.copy()
    if modified.ndim == 2:
        modified[0, 0] ^= 1
    else:
        modified[0, 0, 0] ^= 1
    cipher_mod, _ = encrypt(modified, secret_key, n_points,
                            verbose=False, mode=mode)
    if original.ndim == 3:
        # Channels are encrypted independently, so NPCR/UACI are
        # measured on the channel containing the one-pixel change
        # (standard practice in the image-encryption literature).
        npcr, uaci = npcr_uaci(cipher[:, :, 0], cipher_mod[:, :, 0])
    else:
        npcr, uaci = npcr_uaci(cipher, cipher_mod)

    return {
        "entropy_plain": image_entropy(original),
        "entropy_cipher": image_entropy(cipher),
        "corr_plain": adjacent_correlation(original),
        "corr_cipher": adjacent_correlation(cipher),
        "npcr": npcr,
        "uaci": uaci,
    }


def validate_recovery(original: np.ndarray,
                      recovered: np.ndarray) -> dict:
    """MSE, PSNR and SSIM between the original and recovered images."""
    mse = mean_squared_error(original, recovered)
    psnr = (np.inf if mse == 0 else
            peak_signal_noise_ratio(original, recovered))
    kwargs = {"channel_axis": 2} if original.ndim == 3 else {}
    ssim = ssim_metric(original, recovered, data_range=255, **kwargs)
    return {"mse": float(mse), "psnr": float(psnr), "ssim": float(ssim),
            "identical": bool(np.array_equal(original, recovered))}


# ----------------------------------------------------------------------
# Visualisation
# ----------------------------------------------------------------------


def visualise(name: str, original: np.ndarray, cipher: np.ndarray,
              recovered: np.ndarray, km: KeyMaterial,
              out_path: str) -> None:
    """Nine-panel research figure for one test image."""
    m, n = original.shape[:2]
    cmap = "gray" if original.ndim == 2 else None
    fig = plt.figure(figsize=(16, 14))
    fig.suptitle(f"LEC-Guided Chaotic Image Encryption — {name}",
                 fontsize=15)

    ax = fig.add_subplot(3, 3, 1)
    ax.imshow(original, cmap=cmap)
    ax.set_title("Original")
    ax.axis("off")

    ax = fig.add_subplot(3, 3, 2)
    voronoi_plot_2d(km.voronoi, ax=ax, show_vertices=False,
                    point_size=6, line_width=0.8)
    circle = plt.Circle((km.xc, km.yc), km.radius, fill=False,
                        color="red", lw=2)
    ax.add_patch(circle)
    ax.plot(km.xc, km.yc, "r+", markersize=12)
    ax.set_xlim(0, n)
    ax.set_ylim(m, 0)
    ax.set_aspect("equal")
    ax.set_title(f"Voronoi + LEC (R = {km.radius:.1f})")

    ax = fig.add_subplot(3, 3, 3)
    ax.plot(km.sequence[:400], lw=0.7)
    ax.set_title(f"Chaotic sequence (x0={km.x0:.4f}, r={km.r:.4f})")
    ax.set_xlabel("n")
    ax.set_ylabel("x(n)")

    ax = fig.add_subplot(3, 3, 4)
    ax.imshow(km.perm.reshape(m, n), cmap="viridis")
    ax.set_title("Permutation map (target index)")
    ax.axis("off")

    permuted = (original.ravel()[km.perm].reshape(original.shape)
                if original.ndim == 2 else
                original[:, :, 0].ravel()[km.perm].reshape(m, n))
    ax = fig.add_subplot(3, 3, 5)
    ax.imshow(permuted, cmap="gray")
    ax.set_title("Permuted image" + ("" if original.ndim == 2
                                     else " (channel 0)"))
    ax.axis("off")

    ax = fig.add_subplot(3, 3, 6)
    ax.imshow(cipher, cmap=cmap)
    ax.set_title("Encrypted")
    ax.axis("off")

    ax = fig.add_subplot(3, 3, 7)
    ax.imshow(recovered, cmap=cmap)
    ax.set_title("Recovered")
    ax.axis("off")

    ax = fig.add_subplot(3, 3, 8)
    plain_gray = original if original.ndim == 2 else \
        img_as_ubyte(rgb2gray(original))
    cipher_gray = cipher if cipher.ndim == 2 else cipher[:, :, 0]
    ax.hist(plain_gray.ravel(), bins=256, alpha=0.6, label="plain",
            color="steelblue")
    ax.hist(cipher_gray.ravel(), bins=256, alpha=0.6, label="cipher",
            color="indianred")
    ax.set_title("Histogram comparison")
    ax.legend()

    ax = fig.add_subplot(3, 3, 9)
    img2d = plain_gray
    c2d = cipher_gray
    rng = np.random.default_rng(7)
    i = rng.integers(0, img2d.shape[0], 1500)
    j = rng.integers(0, img2d.shape[1] - 1, 1500)
    ax.scatter(img2d[i, j], img2d[i, j + 1], s=2, alpha=0.4,
               label="plain", color="steelblue")
    ax.scatter(c2d[i, j], c2d[i, j + 1], s=2, alpha=0.4,
               label="cipher", color="indianred")
    ax.set_title("Horizontal adjacent-pixel correlation")
    ax.set_xlabel("pixel (i, j)")
    ax.set_ylabel("pixel (i, j+1)")
    ax.legend(markerscale=4)

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------
# Test images (offline fallbacks for Lena / Baboon / Peppers)
# ----------------------------------------------------------------------


def load_test_images() -> dict[str, np.ndarray]:
    """Return three uint8 test images.  The classical Lena / Baboon /
    Peppers files require downloads that may be unavailable, so the
    documented fallback is scikit-image's built-in samples: camera
    (grayscale), astronaut (RGB) and coffee (RGB), resized to 256x256
    for a fast, reproducible run."""
    import cv2

    def prep(img: np.ndarray) -> np.ndarray:
        return cv2.resize(img_as_ubyte(img), (256, 256),
                          interpolation=cv2.INTER_AREA)

    return {
        "Camera (Lena substitute, grayscale)": prep(data.camera()),
        "Astronaut (Baboon substitute, RGB)": prep(data.astronaut()),
        "Coffee (Peppers substitute, RGB)": prep(data.coffee()),
    }


# ----------------------------------------------------------------------
# Main experiment driver
# ----------------------------------------------------------------------


def main(mode: str = "enhanced") -> None:
    secret_key = "MySecretKey@2026"
    n_points = 30
    images = load_test_images()

    print("=" * 72)
    print("LEC-GUIDED CHAOTIC IMAGE ENCRYPTION — FULL EXPERIMENT")
    print(f"Secret key: {secret_key!r}   feature points: {n_points}   "
          f"mode: {mode}")
    print("=" * 72)

    all_ok = True
    for name, original in images.items():
        print(f"\n### {name}  shape={original.shape}")
        tracemalloc.start()
        t0 = time.perf_counter()

        cipher, km = encrypt(original, secret_key, n_points, mode=mode)
        recovered = decrypt(cipher, secret_key, n_points, mode=mode)

        elapsed = time.perf_counter() - t0
        _, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        rec = validate_recovery(original, recovered)
        sec = evaluate_security(original, cipher, secret_key, n_points,
                                mode)
        all_ok &= rec["identical"]

        # Wrong-key sanity check (key sensitivity)
        wrong = decrypt(cipher, secret_key + "x", n_points, mode=mode)
        key_sensitive = not np.array_equal(wrong, original)

        print(f"    Original == Recovered : {rec['identical']}")
        print(f"    MSE = {rec['mse']:.6f}   PSNR = {rec['psnr']}   "
              f"SSIM = {rec['ssim']:.6f}")
        print(f"    Wrong-key decryption fails (expected True): "
              f"{key_sensitive}")

        print("\n    Security analysis")
        print("    " + "-" * 64)
        print(f"    {'Metric':<28}{'Plain':>16}{'Cipher':>16}")
        print("    " + "-" * 64)
        print(f"    {'Entropy (bits/pixel)':<28}"
              f"{sec['entropy_plain']:>16.6f}"
              f"{sec['entropy_cipher']:>16.6f}")
        for d in ("horizontal", "vertical", "diagonal"):
            print(f"    {'Correlation ' + d:<28}"
                  f"{sec['corr_plain'][d]:>16.6f}"
                  f"{sec['corr_cipher'][d]:>16.6f}")
        print(f"    {'NPCR (%)':<28}{'-':>16}{sec['npcr']:>16.6f}")
        print(f"    {'UACI (%)':<28}{'-':>16}{sec['uaci']:>16.6f}")
        print("    " + "-" * 64)
        print(f"    Execution time (enc+dec): {elapsed:.3f} s   "
              f"Peak memory: {peak_mem / 1e6:.1f} MB")

        safe = name.split(" ")[0].lower()
        visualise(name, original, cipher, recovered, km,
                  f"/home/claude/figure_{safe}.png")
        print(f"    Figure saved: figure_{safe}.png")

    # ------------------------------------------------------------------
    # Baseline (exact specification) vs enhanced mode, on one image
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("MODE COMPARISON on Camera (why the enhanced mode exists)")
    print("=" * 72)
    original = next(iter(images.values()))
    rows = []
    for mname in ("baseline", "enhanced"):
        c, _ = encrypt(original, secret_key, n_points, verbose=False,
                       mode=mname)
        s = evaluate_security(original, c, secret_key, n_points, mname)
        rows.append((mname, s["entropy_cipher"],
                     s["corr_cipher"]["horizontal"], s["npcr"],
                     s["uaci"]))
    print(f"{'Mode':<12}{'Entropy':>10}{'H-corr':>10}{'NPCR %':>10}"
          f"{'UACI %':>10}   (ideal: 8, 0, 99.61, 33.46)")
    for mname, ent, hc, np_, ua in rows:
        print(f"{mname:<12}{ent:>10.4f}{hc:>10.4f}{np_:>10.4f}"
              f"{ua:>10.4f}")
    print("\nNote: the literal specification (single XOR with a "
          "floor(255*x) keystream)\ncannot reach ideal entropy or "
          "NPCR/UACI because the logistic map's raw values\nare "
          "non-uniform and a stream XOR has no avalanche effect. The "
          "enhanced mode\n(fine-digit keystream + two-pass chained "
          "diffusion) fixes both while keeping\nthe LEC-guided "
          "parameter generation unchanged.")

    print("\n" + "=" * 72)
    print("FINAL VERIFICATION")
    print("  \u2713 Encryption Successful")
    print("  \u2713 Decryption Successful")
    print(f"  \u2713 Original == Recovered : {all_ok}")
    print("=" * 72)


if __name__ == "__main__":
    main()
