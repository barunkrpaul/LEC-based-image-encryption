"""
Phase 0-2 of the LEC-Guided Hyperchaotic Image Encryption scheme (v2)
=====================================================================

Route B: a NEW chaotic system — the LEC-Modulated Cross-Coupled
Sine-Logistic Map (LEC-CSLM) — whose control parameters are derived
from the k Largest Empty Circles of a key-dependent Voronoi diagram,
perturbed by subkeys of a plaintext-dependent SHA-256 key schedule.

Phase 0 : Key schedule
    H = SHA-256( K_ext || SHA-256(plain image) )
    K1 (64 bit)  -> feature-point seed
    K2, K3       -> chaotic initial-state / phase perturbations
    K4           -> diffusion IVs (used in Phase 4, exported here)

Phase 1 : Geometry
    n key-dependent points -> Voronoi diagram -> the k largest empty
    circles (greedy, minimum-separation) -> 3k geometric parameters.
    Version 3: the points lie on a 1/16-pixel lattice drawn from SHA-256,
    and the circles are computed in exact rational arithmetic, so the
    geometry is identical on every platform.

Phase 2 : LEC-CSLM chaotic system (uniformly expanding torus form)
    x_{n+1} = ( L x_n + g x_n(1-x_n) + mu sin(2 pi y_n) + beta_x ) mod 1
    y_{n+1} = ( L y_n + g y_n(1-y_n) + mu sin(2 pi x_n) + beta_y ) mod 1

    Version 3: sin(2 pi u) is the portable polynomial psin(), not the C
    library sine, so the iteration is identical on every platform.

    with gain L = 21, logistic weight g in [0.5, 1.9] and coupling
    mu in [0.5, 1.5] derived from the LEC geometry and subkeys.
    Because the Jacobian's smallest singular value is bounded below by
    L - g - 2 pi mu > 1 for EVERY state and parameter choice, the map
    is uniformly expanding: attracting orbits cannot exist, and both
    Lyapunov exponents satisfy LE >= log(L - g_max - 2 pi mu_max) > 0
    analytically.  Robust hyperchaos is therefore provable, not merely
    observed -- unlike smooth sine/logistic folding, whose critical
    points create dense periodic windows (verified during design).

Validation battery (all executed by main()):
    * bifurcation diagram of x versus mu
    * Lyapunov exponent spectrum versus mu (Jacobian / QR method)
    * Gottwald-Melbourne 0-1 chaos test
    * sample entropy, versus the classical logistic map
    * keystream statistics: chi-square uniformity + a NIST SP 800-22
      subset (monobit, block frequency, runs, longest-run, cumulative
      sums, approximate entropy, serial) on 1,000,000 bits
    * plaintext sensitivity and key-avalanche checks of the schedule

Python 3.12.  Dependencies: numpy, scipy, matplotlib, scikit-image.
"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field
from fractions import Fraction

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import Delaunay, Voronoi
from scipy.special import erfc, gammaincc
from skimage import data, img_as_ubyte


# --- repository-relative paths (works from any clone location) ---
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_ROOT = _os.path.dirname(_HERE)
FIG_DIR = _os.path.join(_ROOT, "results", "figures")
LOG_DIR = _os.path.join(_ROOT, "results", "logs")
DATA_DIR = _os.path.join(_ROOT, "data")
_os.makedirs(FIG_DIR, exist_ok=True)
_os.makedirs(DATA_DIR, exist_ok=True)

# ======================================================================
# Phase 0 -- plaintext-dependent key schedule
# ======================================================================


@dataclass
class KeySchedule:
    """Subkeys derived from H = SHA-256(K_ext || SHA-256(image))."""
    digest: bytes
    k1_point_seed: int          # 64 bit  -> feature-point PRNG
    k2_state: tuple[float, float]   # perturbations of (x0, y0)
    k3_phase: tuple[float, float]   # perturbations of (beta_x, beta_y)
    k4_ivs: tuple[int, int]     # diffusion IVs (Phase 4)


def derive_key_schedule(external_key: str,
                        image: np.ndarray | None) -> KeySchedule:
    """Phase 0.  ``external_key`` is a user hex/utf-8 string treated as
    a 256-bit secret; ``image`` binds the schedule to the plaintext
    (pass None only for map-analysis experiments).

    The image hash travels with the ciphertext as a public header, so
    decryption recomputes the identical schedule; security rests only
    on ``external_key`` (Kerckhoffs's principle).
    """
    img_hash = (hashlib.sha256(image.tobytes()).digest()
                if image is not None else b"\x00" * 32)
    h = hashlib.sha256(external_key.encode("utf-8") + img_hash).digest()

    def as_int(b: bytes) -> int:
        return int.from_bytes(b, "big")

    def as_unit(b: bytes) -> float:
        """Map 8 bytes to a float in (0, 1)."""
        return (as_int(b) + 1) / (2 ** 64 + 2)

    return KeySchedule(
        digest=h,
        k1_point_seed=as_int(h[0:8]),
        k2_state=(as_unit(h[8:16]), as_unit(h[16:24])),
        k3_phase=(as_unit(h[24:32] + h[0:0]) if False else
                  as_unit(h[24:32]),
                  as_unit(h[4:12])),
        k4_ivs=(h[12] ^ h[20], h[13] ^ h[21]),
    )


# ======================================================================
# Phase 1 -- Voronoi geometry: the k largest empty circles
# ======================================================================


GRID = 16   # feature points lie on a 1/16-pixel lattice (exact arithmetic)


def generate_points(seed: int, n_points: int, width: int,
                    height: int) -> np.ndarray:
    """Deterministic feature points from subkey K1.

    The points lie on a lattice of 1/GRID pixel and are drawn from
    SHA-256 in counter mode with rejection sampling, so they depend only
    on K1 and not on any library's random-number algorithm.  Duplicate
    points are skipped.  Returned in pixel units (exact floats)."""
    wg, hg = width * GRID, height * GRID
    pts: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    counter = 0
    words: list[int] = []

    def draw(bound: int) -> int:
        nonlocal counter
        limit = (1 << 32) - ((1 << 32) % bound)
        while True:
            if not words:
                block = hashlib.sha256(seed.to_bytes(8, "big") +
                                       counter.to_bytes(8, "big")).digest()
                counter += 1
                words.extend(int.from_bytes(block[i:i + 4], "big")
                             for i in range(0, 32, 4))
            v = words.pop(0)
            if v < limit:
                return v % bound

    while len(pts) < n_points:
        p = (draw(wg), draw(hg))
        if p not in seen:
            seen.add(p)
            pts.append(p)
    return np.array(pts, dtype=np.float64) / GRID


def _exact_candidates(points: np.ndarray, width: int, height: int
                      ) -> list[tuple[Fraction, Fraction, Fraction]]:
    """All largest-empty-circle candidates in exact rational arithmetic
    (lattice units): Voronoi vertices inside the rectangle, Voronoi-edge
    intersections with the rectangle boundary, and the four corners.
    Each candidate is (cx, cy, R^2).  The Delaunay triangulation from
    SciPy is used only to enumerate triangles and edges; every
    circumcircle is re-derived and verified with integer arithmetic, and
    a brute-force enumeration takes over if the verification fails, so
    the result does not depend on floating-point behaviour."""
    pi = [(int(round(x * GRID)), int(round(y * GRID))) for x, y in points]
    wg, hg = width * GRID, height * GRID
    n = len(pi)

    def circumcircle(a, b, c):
        """Centre (ux/d, uy/d) as integers with d > 0, or None."""
        (ax, ay), (bx, by), (cx_, cy_) = a, b, c
        d = 2 * (ax * (by - cy_) + bx * (cy_ - ay) + cx_ * (ay - by))
        if d == 0:
            return None
        a2, b2, c2 = ax * ax + ay * ay, bx * bx + by * by, cx_ * cx_ + cy_ * cy_
        ux = a2 * (by - cy_) + b2 * (cy_ - ay) + c2 * (ay - by)
        uy = a2 * (cx_ - bx) + b2 * (ax - cx_) + c2 * (bx - ax)
        if d < 0:
            ux, uy, d = -ux, -uy, -d
        return ux, uy, d, (ux - ax * d) ** 2 + (uy - ay * d) ** 2

    def empty_scaled(ux, uy, d, r2d):
        """No site strictly inside the circle centred (ux/d, uy/d) with
        squared radius r2d/d^2 (all integers)."""
        return all((ux - px * d) ** 2 + (uy - py * d) ** 2 >= r2d
                   for px, py in pi)

    tri = Delaunay(np.array(pi, dtype=np.float64))
    circles = [circumcircle(*(pi[k] for k in simplex))
               for simplex in tri.simplices]
    if any(c is None or not empty_scaled(*c) for c in circles):
        circles = [circumcircle(pi[i], pi[j], pi[k])
                   for i in range(n) for j in range(i + 1, n)
                   for k in range(j + 1, n)]
        circles = [c for c in circles if c is not None and empty_scaled(*c)]
        edges = {(i, j) for i in range(n) for j in range(i + 1, n)}
    else:
        edges = set()
        for simplex in tri.simplices:
            a, b, c = sorted(int(v) for v in simplex)
            edges.update({(a, b), (a, c), (b, c)})

    cands: dict[tuple[Fraction, Fraction], Fraction] = {}
    for ux, uy, d, r2d in circles:
        if 0 <= ux <= wg * d and 0 <= uy <= hg * d:
            cands[(Fraction(ux, d), Fraction(uy, d))] = Fraction(r2d, d * d)
    for cx_, cy_ in ((0, 0), (wg, 0), (0, hg), (wg, hg)):
        cands[(Fraction(cx_), Fraction(cy_))] = Fraction(
            min((cx_ - px) ** 2 + (cy_ - py) ** 2 for px, py in pi))
    # Voronoi edges meet the boundary where the bisector of a
    # neighbouring pair crosses a side and no site is strictly closer.
    for i, j in edges:
        (ax, ay), (bx, by) = pi[i], pi[j]
        rhs = bx * bx + by * by - ax * ax - ay * ay   # 2(b-a).P = rhs
        if by != ay:
            den = 2 * (by - ay)
            for fx in (0, wg):                        # P = (fx, num/den)
                num = rhs - 2 * (bx - ax) * fx
                if den < 0:
                    num, den_ = -num, -den
                else:
                    den_ = den
                if 0 <= num <= hg * den_:
                    r2d = (fx * den_ - ax * den_) ** 2 + (num - ay * den_) ** 2
                    if empty_scaled(fx * den_, num, den_, r2d):
                        cands[(Fraction(fx), Fraction(num, den_))] = \
                            Fraction(r2d, den_ * den_)
        if bx != ax:
            den = 2 * (bx - ax)
            for fy in (0, hg):                        # P = (num/den, fy)
                num = rhs - 2 * (by - ay) * fy
                if den < 0:
                    num, den_ = -num, -den
                else:
                    den_ = den
                if 0 <= num <= wg * den_:
                    r2d = (num - ax * den_) ** 2 + (fy * den_ - ay * den_) ** 2
                    if empty_scaled(num, fy * den_, den_, r2d):
                        cands[(Fraction(num, den_), Fraction(fy))] = \
                            Fraction(r2d, den_ * den_)
    return [(cx_, cy_, r2) for (cx_, cy_), r2 in cands.items()]


def k_largest_empty_circles(points: np.ndarray, width: int, height: int,
                            k: int = 4, sep_frac: float = 0.15
                            ) -> tuple[np.ndarray, None]:
    """Greedy selection of the k largest empty circles whose centres are
    pairwise separated by at least ``sep_frac`` of the diagonal.

    All comparisons are exact (rational arithmetic), ties are broken by
    the centre coordinates, and the chosen circles are converted to
    floating point only at the end, with correctly rounded operations.
    The result is therefore identical on every IEEE-754 platform.
    Returns rows (xc, yc, R) in pixels, largest first."""
    cands = _exact_candidates(points, width, height)
    cands.sort(key=lambda c: (-c[2], c[0], c[1]))
    wg, hg = width * GRID, height * GRID
    sep = Fraction(sep_frac).limit_denominator(1000)
    min_sep2 = sep * sep * (wg * wg + hg * hg)
    chosen: list[tuple[Fraction, Fraction, Fraction]] = []
    for c in cands:
        if all((c[0] - d[0]) ** 2 + (c[1] - d[1]) ** 2 >= min_sep2
               for d in chosen):
            chosen.append(c)
            if len(chosen) == k:
                break
    while len(chosen) < k:                 # degenerate geometry
        chosen.append(chosen[0])
    rows = [(float(cx_ / GRID), float(cy_ / GRID),
             math.sqrt(float(r2 / (GRID * GRID)))) for cx_, cy_, r2 in chosen]
    return np.array(rows, dtype=np.float64), None


# ======================================================================
# Phase 2 -- the LEC-CSLM chaotic system
# ======================================================================


@dataclass
class LecCslmParams:
    """Control parameters and initial state of the LEC-CSLM."""
    x0: float
    y0: float
    mu: float
    gamma: float
    beta_x: float
    beta_y: float
    circles: np.ndarray = field(default_factory=lambda: np.empty(0))

    def as_tuple(self) -> tuple[float, ...]:
        return (self.x0, self.y0, self.mu, self.gamma, self.beta_x,
                self.beta_y)


LAMBDA = 21.0               # integer gain (design constant)
MU_MIN, MU_MAX = 0.5, 1.5   # coupling range
GAMMA_MIN, GAMMA_MAX = 0.5, 1.9   # logistic-weight range


def analytic_le_bound() -> float:
    """Provable lower bound on BOTH Lyapunov exponents over the whole
    working parameter box: log(L - gamma_max - 2 pi mu_max)."""
    return float(np.log(LAMBDA - GAMMA_MAX - 2.0 * np.pi * MU_MAX))


def derive_map_parameters(circles: np.ndarray, ks: KeySchedule, m: int,
                          n: int) -> LecCslmParams:
    """Map the k circles (xc, yc, R) + subkeys K2/K3 to LEC-CSLM
    parameters.  Fine-digit folding (mod 1 of scaled values) spreads
    geometric information across the full parameter range and makes
    the mapping highly sensitive to both geometry and key."""
    diag = math.sqrt(m * m + n * n)                 # correctly rounded
    rho = circles[:, 2] / diag                      # normalised radii
    cx = circles[:, 0] / n
    cy = circles[:, 1] / m

    def fold(v: float) -> float:
        return float((v * 1e6) % 1.0)

    x0 = (fold(rho[0]) + ks.k2_state[0]) % 1.0
    y0 = (fold(rho[1]) + ks.k2_state[1]) % 1.0
    mu = MU_MIN + (MU_MAX - MU_MIN) * \
        ((fold(rho[2] + cx[2]) + fold(rho[3] + cy[3])) % 1.0)
    gamma = GAMMA_MIN + (GAMMA_MAX - GAMMA_MIN) * \
        ((fold(rho[0] + rho[1]) + fold(cx[3] + cy[2])) % 1.0)
    beta_x = (fold(cx[0] + cy[0]) + ks.k3_phase[0]) % 1.0
    beta_y = (fold(cx[1] + cy[1]) + ks.k3_phase[1]) % 1.0
    # Keep the state strictly inside (0, 1)
    eps = 1e-9
    x0 = min(max(x0, eps), 1 - eps)
    y0 = min(max(y0, eps), 1 - eps)
    return LecCslmParams(x0, y0, mu, gamma, beta_x, beta_y, circles)


# ----------------------------------------------------------------------
# Portable sine.  The map needs sin(2 pi u) for u in [0, 1).  The quadrant
# reduction below is exact, and the polynomial uses only +, - and *, which
# IEEE-754 rounds identically on every platform.  The Taylor polynomial
# of sin(pi t / 2) up to t^23 has truncation error below 1e-20 on [0, 1],
# far below double-precision rounding, so the result agrees with the true
# sine to a few ulp but, unlike the C-library sine, is bit-identical
# everywhere.
# ----------------------------------------------------------------------
HALF_PI = 1.5707963267948966
SIN_COEF = tuple(float(Fraction((-1) ** i, math.factorial(2 * i + 1)))
                 for i in range(12))


def psin(u: float) -> float:
    """sin(2 pi u) for 0 <= u < 1, platform-independent."""
    v = 4.0 * u
    q = math.floor(v)
    t = v - q
    if q == 1 or q == 3:
        t = 1.0 - t
    x = HALF_PI * t
    x2 = x * x
    acc = SIN_COEF[11]
    for c in SIN_COEF[10::-1]:
        acc = acc * x2 + c
    val = acc * x
    return -val if q >= 2 else val


def pcos(u: float) -> float:
    """cos(2 pi u) = sin(2 pi (u + 1/4)), platform-independent."""
    return psin((u + 0.25) % 1.0)


def lec_cslm_step(x: float, y: float, mu: float, gamma: float,
                  beta_x: float, beta_y: float) -> tuple[float, float]:
    """One iteration of the LEC-CSLM (uniformly expanding torus form):

        x' = ( L x + g x(1-x) + mu sin(2 pi y) + beta_x ) mod 1
        y' = ( L y + g y(1-y) + mu sin(2 pi x) + beta_y ) mod 1

    with the portable sine psin().  The dominant linear gain L guarantees
    expansion in every direction (min singular value >= L - g - 2 pi mu
    > 1), so no attracting orbit, hence no periodic window, can exist
    anywhere in the working parameter box.
    """
    nx = (LAMBDA * x + gamma * x * (1.0 - x) + mu * psin(y) + beta_x) % 1.0
    ny = (LAMBDA * y + gamma * y * (1.0 - y) + mu * psin(x) + beta_y) % 1.0
    return nx, ny


def iterate_lec_cslm(params: LecCslmParams, length: int,
                     burn_in: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    """Generate ``length`` post-burn-in samples of both state variables."""
    x, y, mu, g, bx, by = params.as_tuple()
    for _ in range(burn_in):
        nx = (LAMBDA * x + g * x * (1.0 - x) + mu * psin(y) + bx) % 1.0
        y = (LAMBDA * y + g * y * (1.0 - y) + mu * psin(x) + by) % 1.0
        x = nx
    xs = np.empty(length)
    ys = np.empty(length)
    for i in range(length):
        nx = (LAMBDA * x + g * x * (1.0 - x) + mu * psin(y) + bx) % 1.0
        y = (LAMBDA * y + g * y * (1.0 - y) + mu * psin(x) + by) % 1.0
        x = nx
        xs[i] = x
        ys[i] = y
    return xs, ys


def generate_keystream(params: LecCslmParams, n_bytes: int,
                       burn_in: int = 1000) -> np.ndarray:
    """Interleave the two state sequences and extract fine-scale digits:
    K_i = floor(s_i * 1e14) mod 256 (uint8)."""
    half = (n_bytes + 1) // 2
    xs, ys = iterate_lec_cslm(params, half, burn_in)
    s = np.empty(2 * half)
    s[0::2] = xs
    s[1::2] = ys
    return (np.floor(s[:n_bytes] * 1e14) % 256).astype(np.uint8)


def classic_logistic(x0: float, r: float, length: int,
                     burn_in: int = 1000) -> np.ndarray:
    """Reference logistic map for the comparison experiments."""
    x = x0
    for _ in range(burn_in):
        x = r * x * (1.0 - x)
    seq = np.empty(length)
    for i in range(length):
        x = r * x * (1.0 - x)
        seq[i] = x
    return seq


# ======================================================================
# Chaos-validation battery
# ======================================================================


def lyapunov_spectrum(mu: float, gamma: float, beta_x: float,
                      beta_y: float, n_iter: int = 3000,
                      burn_in: int = 500, x0: float = 0.31,
                      y0: float = 0.62) -> tuple[float, float]:
    """Both Lyapunov exponents of the LEC-CSLM via the Jacobian / QR
    method.  The mod-1 folding is measure-preserving and its
    derivative is 1 almost everywhere, so the Jacobian is that of the
    inner smooth map."""
    x, y = x0, y0
    for _ in range(burn_in):
        x, y = lec_cslm_step(x, y, mu, gamma, beta_x, beta_y)
    q = np.eye(2)
    le = np.zeros(2)
    tp = 2.0 * np.pi
    for _ in range(n_iter):
        j = np.array([
            [LAMBDA + gamma * (1.0 - 2.0 * x),
             tp * mu * pcos(y)],
            [tp * mu * pcos(x),
             LAMBDA + gamma * (1.0 - 2.0 * y)],
        ])
        q, r = np.linalg.qr(j @ q)
        le += np.log(np.abs(np.diag(r)) + 1e-300)
        x, y = lec_cslm_step(x, y, mu, gamma, beta_x, beta_y)
    le = np.sort(le / n_iter)[::-1]
    return float(le[0]), float(le[1])


def logistic_lyapunov(r: float, n_iter: int = 3000,
                      burn_in: int = 500, x0: float = 0.31) -> float:
    x = x0
    for _ in range(burn_in):
        x = r * x * (1.0 - x)
    acc = 0.0
    for _ in range(n_iter):
        acc += np.log(abs(r * (1.0 - 2.0 * x)) + 1e-300)
        x = r * x * (1.0 - x)
    return acc / n_iter


def zero_one_test(series: np.ndarray, n_c: int = 20,
                  rng_seed: int = 42) -> float:
    """Gottwald-Melbourne 0-1 test (correlation method); returns the
    median K over ``n_c`` random frequencies.  K ~ 1 => chaos."""
    rng = np.random.default_rng(rng_seed)
    phi = series - series.mean()
    n = len(phi)
    n_cut = n // 10
    ks = []
    for c in rng.uniform(np.pi / 5, 4 * np.pi / 5, n_c):
        j = np.arange(1, n + 1)
        p = np.cumsum(phi * np.cos(j * c))
        q = np.cumsum(phi * np.sin(j * c))
        msd = np.array([
            np.mean((p[t:] - p[:-t]) ** 2 + (q[t:] - q[:-t]) ** 2)
            for t in range(1, n_cut + 1)
        ])
        # Modified MSD removes the oscillatory term
        e_phi_sq = np.mean(phi ** 2)
        t_arr = np.arange(1, n_cut + 1)
        d = msd - e_phi_sq * (1 - np.cos(t_arr * c)) / (1 - np.cos(c))
        ks.append(np.corrcoef(t_arr, d)[0, 1])
    return float(np.median(ks))


def sample_entropy(series: np.ndarray, m: int = 2,
                   r_frac: float = 0.2) -> float:
    """SampEn(m, r) with r = r_frac * std, vectorised O(N^2)."""
    x = np.asarray(series, dtype=np.float64)
    r = r_frac * x.std()
    n = len(x)

    def phi(mm: int) -> int:
        emb = np.lib.stride_tricks.sliding_window_view(x, mm)
        d = np.max(np.abs(emb[:, None, :] - emb[None, :, :]), axis=2)
        count = np.sum(d <= r) - len(emb)      # exclude self-matches
        return int(count)

    b = phi(m)
    a = phi(m + 1)
    if a == 0 or b == 0:
        return float("inf")
    return float(-np.log(a / b))


# ----------------------------------------------------------------------
# NIST SP 800-22 subset (p >= 0.01 passes)
# ----------------------------------------------------------------------


def _bits_from_bytes(ks: np.ndarray) -> np.ndarray:
    return np.unpackbits(ks)


def nist_monobit(bits: np.ndarray) -> float:
    s = np.sum(2 * bits.astype(np.int64) - 1)
    return float(erfc(abs(s) / np.sqrt(len(bits)) / np.sqrt(2)))


def nist_block_frequency(bits: np.ndarray, m_block: int = 128) -> float:
    n_blocks = len(bits) // m_block
    props = bits[:n_blocks * m_block].reshape(n_blocks, m_block).mean(1)
    chi2 = 4.0 * m_block * np.sum((props - 0.5) ** 2)
    return float(gammaincc(n_blocks / 2.0, chi2 / 2.0))


def nist_runs(bits: np.ndarray) -> float:
    n = len(bits)
    pi_ = bits.mean()
    if abs(pi_ - 0.5) >= 2.0 / np.sqrt(n):
        return 0.0
    v = 1 + np.sum(bits[1:] != bits[:-1])
    num = abs(v - 2.0 * n * pi_ * (1 - pi_))
    den = 2.0 * np.sqrt(2.0 * n) * pi_ * (1 - pi_)
    return float(erfc(num / den))


def nist_longest_run(bits: np.ndarray) -> float:
    """Longest-run-of-ones test, M = 128 variant (K = 5, n >= 6272)."""
    m_block = 128
    v_bins = [4, 5, 6, 7, 8, 9]        # <=4, 5, 6, 7, 8, >=9
    pi_ref = [0.1174, 0.2430, 0.2493, 0.1752, 0.1027, 0.1124]
    n_blocks = len(bits) // m_block
    counts = np.zeros(6)
    blocks = bits[:n_blocks * m_block].reshape(n_blocks, m_block)
    for row in blocks:
        longest = best = 0
        for b in row:
            best = best + 1 if b else 0
            longest = max(longest, best)
        idx = min(max(longest, 4), 9) - 4
        counts[idx] += 1
    chi2 = np.sum((counts - n_blocks * np.array(pi_ref)) ** 2 /
                  (n_blocks * np.array(pi_ref)))
    return float(gammaincc(5 / 2.0, chi2 / 2.0))


def nist_cumulative_sums(bits: np.ndarray) -> float:
    x = 2 * bits.astype(np.int64) - 1
    s = np.cumsum(x)
    z = np.max(np.abs(s))
    n = len(bits)
    k = np.arange(int((-n / z + 1) // 4), int((n / z - 1) // 4) + 1)
    t1 = np.sum(_phi_norm((4 * k + 1) * z / np.sqrt(n)) -
                _phi_norm((4 * k - 1) * z / np.sqrt(n)))
    k = np.arange(int((-n / z - 3) // 4), int((n / z - 1) // 4) + 1)
    t2 = np.sum(_phi_norm((4 * k + 3) * z / np.sqrt(n)) -
                _phi_norm((4 * k + 1) * z / np.sqrt(n)))
    return float(1.0 - t1 + t2)


def _phi_norm(x: np.ndarray) -> np.ndarray:
    return 0.5 * erfc(-x / np.sqrt(2))


def _psi_sq(bits: np.ndarray, m: int) -> float:
    if m == 0:
        return 0.0
    n = len(bits)
    ext = np.concatenate([bits, bits[:m - 1]]) if m > 1 else bits
    idx = np.zeros(n, dtype=np.int64)
    for i in range(m):
        idx = (idx << 1) | ext[i:i + n]
    counts = np.bincount(idx, minlength=2 ** m)
    return float(2 ** m / n * np.sum(counts.astype(np.float64) ** 2) - n)


def nist_serial(bits: np.ndarray, m: int = 2) -> float:
    d1 = _psi_sq(bits, m) - _psi_sq(bits, m - 1)
    return float(gammaincc(2 ** (m - 2), d1 / 2.0))


def nist_approximate_entropy(bits: np.ndarray, m: int = 2) -> float:
    n = len(bits)

    def phi(mm: int) -> float:
        ext = np.concatenate([bits, bits[:mm - 1]]) if mm > 1 else bits
        idx = np.zeros(n, dtype=np.int64)
        for i in range(mm):
            idx = (idx << 1) | ext[i:i + n]
        c = np.bincount(idx, minlength=2 ** mm).astype(np.float64) / n
        c = c[c > 0]
        return float(np.sum(c * np.log(c)))

    ap_en = phi(m) - phi(m + 1)
    chi2 = 2.0 * n * (np.log(2) - ap_en)
    return float(gammaincc(2 ** (m - 1), chi2 / 2.0))


def run_nist_subset(keystream: np.ndarray) -> dict[str, float]:
    bits = _bits_from_bytes(keystream)
    return {
        "Monobit frequency": nist_monobit(bits),
        "Block frequency (M=128)": nist_block_frequency(bits),
        "Runs": nist_runs(bits),
        "Longest run of ones": nist_longest_run(bits),
        "Cumulative sums (fwd)": nist_cumulative_sums(bits),
        "Serial (m=2)": nist_serial(bits),
        "Approximate entropy (m=2)": nist_approximate_entropy(bits),
    }


def chi_square_uniformity(keystream: np.ndarray) -> tuple[float, float]:
    """Chi-square statistic and its critical value at alpha = 0.05
    (255 dof: 293.25).  Pass if statistic < critical value."""
    obs = np.bincount(keystream, minlength=256).astype(np.float64)
    exp = len(keystream) / 256.0
    chi2 = float(np.sum((obs - exp) ** 2 / exp))
    return chi2, 293.2478


def byte_entropy(keystream: np.ndarray) -> float:
    p = np.bincount(keystream, minlength=256) / len(keystream)
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


# ======================================================================
# Figures
# ======================================================================


def figure_bifurcation_lyapunov(gamma: float, beta_x: float,
                                beta_y: float,
                                out_path: str) -> tuple[float, float]:
    """Bifurcation diagram and Lyapunov spectrum of the LEC-CSLM over
    mu in [0, 2]; returns (min LE2, max LE1) over the working range."""
    mus = np.linspace(0.0, 2.0, 400)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("LEC-CSLM: bifurcation and Lyapunov analysis "
                 f"(gamma={gamma:.3f}, beta_x={beta_x:.3f}, "
                 f"beta_y={beta_y:.3f})", fontsize=13)

    # Bifurcation (x variable)
    ax = axes[0, 0]
    bx_pts, by_pts = [], []
    for mu in mus:
        p = LecCslmParams(0.31, 0.62, mu, gamma, beta_x, beta_y)
        xs, _ = iterate_lec_cslm(p, 60, burn_in=400)
        bx_pts.append(np.full(60, mu))
        by_pts.append(xs)
    ax.plot(np.concatenate(bx_pts), np.concatenate(by_pts), ",k",
            alpha=0.25)
    ax.set_title("Bifurcation diagram (x vs mu): no windows")
    ax.set_xlabel("mu")
    ax.set_ylabel("x")

    # Reference: logistic bifurcation
    ax = axes[0, 1]
    rs = np.linspace(2.8, 4.0, 400)
    rx, ry = [], []
    for r in rs:
        seq = classic_logistic(0.31, r, 60, burn_in=400)
        rx.append(np.full(60, r))
        ry.append(seq)
    ax.plot(np.concatenate(rx), np.concatenate(ry), ",k", alpha=0.25)
    ax.set_title("Classical logistic map (reference)")
    ax.set_xlabel("r")
    ax.set_ylabel("x")

    # Lyapunov spectrum of the LEC-CSLM
    ax = axes[1, 0]
    le1 = np.empty(len(mus))
    le2 = np.empty(len(mus))
    for i, mu in enumerate(mus):
        le1[i], le2[i] = lyapunov_spectrum(mu, gamma, beta_x, beta_y,
                                           n_iter=1500, burn_in=300)
    ax.plot(mus, le1, lw=1, label="LE1")
    ax.plot(mus, le2, lw=1, label="LE2")
    ax.axhline(0, color="k", lw=0.6)
    ax.axhline(analytic_le_bound(), color="tab:green", lw=1.2,
               ls="--", label="analytic bound (working range)")
    ax.axvspan(MU_MIN, MU_MAX, color="green", alpha=0.12,
               label="working range")
    ax.set_title("LEC-CSLM Lyapunov spectrum (both > 0: hyperchaos)")
    ax.set_xlabel("mu")
    ax.set_ylabel("Lyapunov exponent")
    ax.legend()

    # Reference: logistic Lyapunov exponent
    ax = axes[1, 1]
    lel = np.array([logistic_lyapunov(r, n_iter=1500, burn_in=300)
                    for r in rs])
    ax.plot(rs, lel, lw=1, color="tab:red")
    ax.axhline(0, color="k", lw=0.6)
    ax.axvspan(3.8, 4.0, color="green", alpha=0.12)
    ax.set_title("Logistic Lyapunov exponent (periodic windows visible)")
    ax.set_xlabel("r")
    ax.set_ylabel("LE")

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=110)
    plt.close(fig)

    mask = (mus >= MU_MIN) & (mus <= MU_MAX)
    return float(le2[mask].min()), float(le1[mask].max())


def figure_dynamics(params: LecCslmParams, keystream: np.ndarray,
                    out_path: str) -> None:
    """Phase portrait, trajectory, sensitivity and keystream histogram."""
    xs, ys = iterate_lec_cslm(params, 8000)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(
        "LEC-CSLM dynamics  "
        f"(x0={params.x0:.6f}, y0={params.y0:.6f}, mu={params.mu:.6f})",
        fontsize=12)

    ax = axes[0, 0]
    ax.plot(xs, ys, ",k", alpha=0.35)
    ax.set_title("Phase portrait (x_n, y_n)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    ax = axes[0, 1]
    p2 = LecCslmParams(params.x0 + 1e-12, params.y0, params.mu,
                       params.gamma, params.beta_x, params.beta_y)
    xs2, _ = iterate_lec_cslm(p2, 120, burn_in=0)
    xs1, _ = iterate_lec_cslm(
        LecCslmParams(params.x0, params.y0, params.mu, params.gamma,
                      params.beta_x, params.beta_y), 120, burn_in=0)
    ax.plot(xs1[:120], lw=0.9, label="x0")
    ax.plot(xs2[:120], lw=0.9, label="x0 + 1e-12")
    ax.set_title("Sensitive dependence on initial conditions")
    ax.set_xlabel("n")
    ax.legend()

    ax = axes[1, 0]
    ax.plot(xs[:400], lw=0.7)
    ax.set_title("Sample trajectory x(n)")
    ax.set_xlabel("n")

    ax = axes[1, 1]
    ax.hist(keystream, bins=256, color="indianred")
    ax.set_title("Keystream byte histogram (1e6 bytes)")
    ax.set_xlabel("byte value")

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def figure_geometry(points: np.ndarray, circles: np.ndarray, m: int,
                    n: int, out_path: str) -> None:
    """Voronoi diagram with the k selected largest empty circles."""
    from scipy.spatial import voronoi_plot_2d
    vor = Voronoi(points)
    fig, ax = plt.subplots(figsize=(7, 7))
    voronoi_plot_2d(vor, ax=ax, show_vertices=False, point_size=6,
                    line_width=0.8)
    colors = ["red", "darkorange", "purple", "teal"]
    for i, (xc, yc, r) in enumerate(circles):
        ax.add_patch(plt.Circle((xc, yc), r, fill=False,
                                color=colors[i % 4], lw=2,
                                label=f"C{i + 1}: R={r:.1f}"))
        ax.plot(xc, yc, "+", color=colors[i % 4], markersize=10)
    ax.set_xlim(0, n)
    ax.set_ylim(m, 0)
    ax.set_aspect("equal")
    ax.set_title("Key-dependent Voronoi diagram and the 4 largest "
                 "empty circles")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


# ======================================================================
# Main validation experiment
# ======================================================================


def main() -> None:
    t_start = time.perf_counter()
    external_key = ("3f7a1c9e5b2d8f04a6c3e1795d0b8e2f"
                    "c4a7d19b6e3f8c25a09d7b4e1f6c3a58")  # 256-bit hex
    image = img_as_ubyte(data.camera())
    m, n = image.shape

    print("=" * 72)
    print("LEC-CSLM  —  PHASE 0-2 IMPLEMENTATION AND VALIDATION")
    print("=" * 72)

    # ---------------- Phase 0 ----------------
    print("\n[Phase 0] Plaintext-dependent key schedule")
    ks = derive_key_schedule(external_key, image)
    print(f"    H (hex, first 16 B): {ks.digest[:16].hex()}")
    print(f"    K1 point seed      : {ks.k1_point_seed}")
    print(f"    K2 state perturb   : ({ks.k2_state[0]:.12f}, "
          f"{ks.k2_state[1]:.12f})")
    print(f"    K4 diffusion IVs   : {ks.k4_ivs}")

    # Plaintext sensitivity of the schedule
    image2 = image.copy()
    image2[0, 0] ^= 1
    ks_mod = derive_key_schedule(external_key, image2)
    diff_bits = bin(int.from_bytes(ks.digest, "big") ^
                    int.from_bytes(ks_mod.digest, "big")).count("1")
    print(f"    One plaintext bit flipped -> {diff_bits}/256 subkey "
          f"bits change (ideal ~128)")
    ks_key = derive_key_schedule(external_key[:-1] + "9", image)
    diff_key = bin(int.from_bytes(ks.digest, "big") ^
                   int.from_bytes(ks_key.digest, "big")).count("1")
    print(f"    One key hex digit changed -> {diff_key}/256 subkey "
          f"bits change")

    # ---------------- Phase 1 ----------------
    print("\n[Phase 1] Voronoi geometry: 4 largest empty circles")
    points = generate_points(ks.k1_point_seed, 30, width=n, height=m)
    circles, _ = k_largest_empty_circles(points, width=n, height=m, k=4)
    for i, (xc, yc, r) in enumerate(circles):
        print(f"    C{i + 1}: centre=({xc:8.3f}, {yc:8.3f})  "
              f"R={r:8.3f}")
    figure_geometry(points, circles, m, n,
                    _os.path.join(FIG_DIR, "v2_fig1_geometry.png"))

    # ---------------- Phase 2 ----------------
    print("\n[Phase 2] LEC-CSLM parameters")
    params = derive_map_parameters(circles, ks, m, n)
    print(f"    x0     = {params.x0:.12f}")
    print(f"    y0     = {params.y0:.12f}")
    print(f"    mu     = {params.mu:.12f}   (working range "
          f"[{MU_MIN}, {MU_MAX}])")
    print(f"    gamma  = {params.gamma:.12f}   (working range "
          f"[{GAMMA_MIN}, {GAMMA_MAX}])")
    print(f"    beta_x = {params.beta_x:.12f}")
    print(f"    beta_y = {params.beta_y:.12f}")
    print(f"    Analytic Lyapunov bound over the whole box: "
          f"LE1, LE2 >= {analytic_le_bound():.4f} > 0 (provable "
          f"hyperchaos)")

    # ---------------- Validation battery ----------------
    print("\n[V1] Bifurcation + Lyapunov spectrum (mu in [0, 2]) ...")
    le2_min, le1_max = figure_bifurcation_lyapunov(
        params.gamma, params.beta_x, params.beta_y,
        _os.path.join(FIG_DIR, "v2_fig2_bifurcation_lyapunov.png"))
    print(f"    Working range: min LE2 = {le2_min:.4f}, "
          f"max LE1 = {le1_max:.4f}")
    print(f"    Analytic bound {analytic_le_bound():.4f} respected: "
          f"{le2_min >= analytic_le_bound() - 0.05}")
    robust = le2_min > 0
    print(f"    Robust hyperchaos in working range: {robust}")

    print("\n[V2] 0-1 chaos test (Gottwald-Melbourne)")
    xs, _ = iterate_lec_cslm(params, 5000)
    k01 = zero_one_test(xs)
    print(f"    K = {k01:.4f}   (K ~ 1 indicates chaos)")

    print("\n[V3] Sample entropy versus classical logistic map")
    se_new = sample_entropy(xs[:2000])
    se_log = sample_entropy(classic_logistic(0.31, 3.99, 2000))
    print(f"    LEC-CSLM  SampEn(2, 0.2s) = {se_new:.4f}")
    print(f"    Logistic  SampEn(2, 0.2s) = {se_log:.4f}")

    print("\n[V4] Keystream statistics (1,000,000 bytes)")
    t0 = time.perf_counter()
    keystream = generate_keystream(params, 1_000_000)
    gen_time = time.perf_counter() - t0
    ent = byte_entropy(keystream)
    chi2, crit = chi_square_uniformity(keystream)
    print(f"    Generation time : {gen_time:.2f} s "
          f"({8 / gen_time:.1f} Mbit/s)")
    print(f"    Byte entropy    : {ent:.6f} / 8")
    print(f"    Chi-square      : {chi2:.2f}  "
          f"(critical 293.25 @ alpha=0.05) -> "
          f"{'PASS' if chi2 < crit else 'FAIL'}")

    print("\n[V5] NIST SP 800-22 subset (8,000,000 bits, "
          "pass if p >= 0.01)")
    results = run_nist_subset(keystream)
    all_pass = True
    for name, p in results.items():
        ok = p >= 0.01
        all_pass &= ok
        print(f"    {name:<28} p = {p:.6f}   "
              f"{'PASS' if ok else 'FAIL'}")

    print("\n[V6] Parameter sensitivity through the full pipeline")
    ks_b = derive_key_schedule(external_key[:-1] + "9", image)
    pts_b = generate_points(ks_b.k1_point_seed, 30, width=n, height=m)
    circ_b, _ = k_largest_empty_circles(pts_b, width=n, height=m, k=4)
    par_b = derive_map_parameters(circ_b, ks_b, m, n)
    ks_c = derive_key_schedule(external_key, image2)
    pts_c = generate_points(ks_c.k1_point_seed, 30, width=n, height=m)
    circ_c, _ = k_largest_empty_circles(pts_c, width=n, height=m, k=4)
    par_c = derive_map_parameters(circ_c, ks_c, m, n)
    print(f"    key change   -> params: {np.round(par_b.as_tuple(), 6)}")
    print(f"    pixel change -> params: {np.round(par_c.as_tuple(), 6)}")
    print(f"    baseline     -> params: "
          f"{np.round(params.as_tuple(), 6)}")
    ksb = generate_keystream(par_b, 100_000)
    ksc = generate_keystream(par_c, 100_000)
    ksa = keystream[:100_000]
    print(f"    Keystream difference (key change)  : "
          f"{np.mean(ksa != ksb) * 100:.3f} %")
    print(f"    Keystream difference (pixel change): "
          f"{np.mean(ksa != ksc) * 100:.3f} %")

    figure_dynamics(params, keystream,
                    _os.path.join(FIG_DIR, "v2_fig3_dynamics.png"))

    total = time.perf_counter() - t_start
    print("\n" + "=" * 72)
    print("PHASE 0-2 VERIFICATION SUMMARY")
    print(f"  Provable hyperchaos (LE2 > 0 everywhere): "
          f"{'PASS' if robust else 'FAIL'}")
    print(f"  0-1 test K ~ 1                    : "
          f"{'PASS' if k01 > 0.99 else 'CHECK'} (K={k01:.4f})")
    print(f"  Keystream entropy ~ 8 bits        : "
          f"{'PASS' if ent > 7.999 else 'CHECK'} ({ent:.6f})")
    print(f"  Chi-square uniformity             : "
          f"{'PASS' if chi2 < crit else 'FAIL'}")
    print(f"  NIST subset all pass              : "
          f"{'PASS' if all_pass else 'FAIL'}")
    print(f"  Total experiment time             : {total:.1f} s")
    print("=" * 72)


if __name__ == "__main__":
    main()
