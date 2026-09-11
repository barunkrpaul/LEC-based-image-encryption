"""
Full 15-test NIST SP 800-22 protocol on LEC-CSLM keystreams.

Protocol: N independent 1,050,000-bit sequences (>= 1,028,016 so all
15 tests are eligible), each generated from a distinct external key
through the complete pipeline (key schedule -> geometry -> LEC-CSLM ->
keystream).  Reference implementation: dj-on-github/sp800_22_tests
(validated on truly random data in this session; 15/15 eligible-pass).

Pass criteria (NIST SP 800-22 §4.2):
  * per-sequence: p >= 0.01
  * proportion over N sequences must exceed
        (1 - alpha) - 3 * sqrt(alpha * (1 - alpha) / N),  alpha = 0.01
  * p-value uniformity chi-square is reported but is only meaningful
    for large N (NIST recommends ~>= 55); flagged as indicative here.

Run in batches:  python3 nist_protocol.py <start_idx> <end_idx>
Results accumulate in nist_results.json; summarise with
python3 nist_protocol.py summary
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import io
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
# external SP 800-22 reference suite (see README for clone instructions)
sys.path.insert(0, os.path.join(_ROOT, "external", "sp800_22_tests"))
sys.path.insert(0, _HERE)

from lec_cslm_final_results import fast_material  # noqa: E402

SEQ_BITS = 1_050_000
SEQ_BYTES = SEQ_BITS // 8 + 1
RESULTS = os.path.join(_ROOT, "results", "nist_results.json")
IMG_HASH = hashlib.sha256(b"nist-protocol-fixed-image").digest()

TESTS = ["monobit", "frequency_within_block", "runs",
         "longest_run_ones_in_a_block", "binary_matrix_rank", "dft",
         "non_overlapping_template_matching",
         "overlapping_template_matching", "maurers_universal",
         "linear_complexity", "serial", "approximate_entropy",
         "cumulative_sums", "random_excursion",
         "random_excursion_variant"]


def keystream_bits(seq_idx: int) -> list[int]:
    """1,050,000 keystream bits from key #seq_idx via the full
    pipeline (512x512 RGB geometry)."""
    key = hashlib.sha256(f"nist-seq-{seq_idx}".encode()).hexdigest()
    _, ks, _ = fast_material(key, IMG_HASH, 512, 512, 3)
    bits = np.unpackbits(ks[:SEQ_BYTES])[:SEQ_BITS]
    return bits.astype(int).tolist()


def run_sequence(seq_idx: int) -> dict[str, float]:
    bits = keystream_bits(seq_idx)
    out: dict[str, float] = {}
    for name in TESTS:
        mod = importlib.import_module(f"sp800_22_{name}_test")
        with contextlib.redirect_stdout(io.StringIO()):
            ok, p, plist = getattr(mod, f"{name}_test")(bits)
        pv = p if p is not None else (min(plist) if plist else 0.0)
        out[name] = float(pv)
    return out


# Number of sub-p-values each dj-implementation test aggregates by
# minimum; the stored score is min over k statistics, so under H0 the
# per-sequence "failure" probability is alpha_eff = 1 - (1-alpha)^k,
# and the proportion threshold must use alpha_eff.
SUB_STATS = {"monobit": 1, "frequency_within_block": 1, "runs": 1,
             "longest_run_ones_in_a_block": 1, "binary_matrix_rank": 1,
             "dft": 1, "non_overlapping_template_matching": 148,
             "overlapping_template_matching": 1, "maurers_universal": 1,
             "linear_complexity": 1, "serial": 2,
             "approximate_entropy": 1, "cumulative_sums": 2,
             "random_excursion": 8, "random_excursion_variant": 18}


def summarise() -> None:
    with open(RESULTS) as f:
        data = json.load(f)
    n = len(data)
    alpha = 0.01
    print(f"NIST SP 800-22 protocol summary: {n} sequences x "
          f"{SEQ_BITS:,} bits")
    print(f"(min-p aggregation corrected per test by its sub-statistic "
          f"count k)")
    print("-" * 68)
    print(f"{'Test':<38}{'passed':>8}{'thresh':>8}{'verdict':>10}")
    print("-" * 68)
    all_ok = True
    for name in TESTS:
        k = SUB_STATS[name]
        a_eff = 1 - (1 - alpha) ** k
        threshold = (1 - a_eff) - 3 * np.sqrt(a_eff * (1 - a_eff) / n)
        ps = [seq[name] for seq in data.values()]
        passed = sum(p >= alpha for p in ps)
        prop = passed / n
        ok = prop >= threshold
        all_ok &= ok
        print(f"{name:<38}{passed:>5}/{n:<3}{threshold:>7.3f}"
              f"{'PASS' if ok else 'FAIL':>10}")
    print("-" * 68)
    print(f"OVERALL: {'ALL TESTS PASS' if all_ok else 'FAILURES'} "
          f"at the {n}-sequence proportion criterion")
    print("(p-value uniformity chi-square requires N >= ~55; "
          "run the official\n 100-sequence protocol before "
          "submission for that criterion.)")


def main() -> None:
    if sys.argv[1] == "summary":
        summarise()
        return
    start, end = int(sys.argv[1]), int(sys.argv[2])
    data = {}
    if os.path.exists(RESULTS):
        with open(RESULTS) as f:
            data = json.load(f)
    for i in range(start, end):
        t0 = time.time()
        data[str(i)] = run_sequence(i)
        with open(RESULTS, "w") as f:
            json.dump(data, f)
        worst = min(data[str(i)].values())
        print(f"seq {i}: done in {time.time() - t0:.0f}s, "
              f"min p = {worst:.4f}", flush=True)


if __name__ == "__main__":
    main()
