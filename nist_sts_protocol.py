"""
Official NIST SP 800-22 protocol (NIST STS 2.1.2) on LEC-CSLM keystreams,
and the LaTeX code for Table 1 of the paper.

Place this file in the root of the LEC-based-image-encryption repository
(next to src/). It needs the compiled NIST STS program `assess`
(the Colab notebook downloads and builds it).

    python nist_sts_protocol.py --sts /path/to/sts-2.1.2 --n 100

Protocol (unchanged from src/nist_protocol.py):
    sequence i uses the external key SHA-256("nist-seq-i"), i = 0..N-1,
    and the fixed image hash SHA-256("nist-protocol-fixed-image");
    the keystream comes from the complete pipeline (key schedule ->
    Voronoi geometry -> LEC-CSLM -> byte extraction) for a 512x512x3 image;
    --control runs the same suite on os.urandom bits as a validation;
    each sequence is the first 1,050,000 keystream bits (MSB first).
All 15 tests are run with the NIST default parameters at alpha = 0.01.

Outputs (folder nist_sts_results/):
    lec_keystreams.bin        the tested bits (N records of 131,252 bytes)
    finalAnalysisReport.txt   the official NIST report
    experiments.zip           per-sequence p-values of every test
    nist_summary.json         parsed results
    table1_nist.tex           Table 1, ready to paste into main.tex
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
from lec_cslm_final_results import fast_material  # noqa: E402

SEQ_BITS = 1_050_000
SEQ_BYTES = SEQ_BITS // 8                 # 131,250 bytes of keystream
# STS reads binary input in 4-byte words and drops the unused part of the
# last word of each stream, so every record is padded to a multiple of 4.
RECORD_BYTES = 4 * math.ceil(SEQ_BYTES / 4)   # 131,252
IMG_HASH = hashlib.sha256(b"nist-protocol-fixed-image").digest()
ALPHA = 0.01

# Paper names, in the order of SP 800-22, with the STS report names.
TESTS = [
    ("Frequency (monobit)", "Frequency"),
    ("Block frequency", "BlockFrequency"),
    ("Cumulative sums", "CumulativeSums"),
    ("Runs", "Runs"),
    ("Longest run of ones", "LongestRun"),
    ("Binary matrix rank", "Rank"),
    ("Discrete Fourier transform", "FFT"),
    ("Non-overlapping template", "NonOverlappingTemplate"),
    ("Overlapping template", "OverlappingTemplate"),
    ("Maurer's universal", "Universal"),
    ("Approximate entropy", "ApproximateEntropy"),
    ("Random excursions", "RandomExcursions"),
    ("Random excursions variant", "RandomExcursionsVariant"),
    ("Serial", "Serial"),
    ("Linear complexity", "LinearComplexity"),
]


def write_keystreams(path: str, n_seq: int) -> None:
    t0 = time.time()
    with open(path, "wb") as fh:
        for i in range(n_seq):
            key = hashlib.sha256(f"nist-seq-{i}".encode()).hexdigest()
            _, ks, _ = fast_material(key, IMG_HASH, 512, 512, 3)
            fh.write(ks[:RECORD_BYTES].tobytes())
    print(f"wrote {n_seq} sequences x {SEQ_BITS:,} bits to {path} "
          f"({time.time() - t0:.0f} s)")


def run_sts(sts_dir: str, data_path: str, n_seq: int) -> str:
    """Run `assess` non-interactively: input file, all 15 tests, default
    parameters, n_seq bitstreams, binary format."""
    answers = f"0\n{os.path.abspath(data_path)}\n1\n0\n{n_seq}\n1\n"
    t0 = time.time()
    proc = subprocess.run(["./assess", str(SEQ_BITS)], cwd=sts_dir,
                          input=answers, text=True, capture_output=True)
    # assess returns an undefined exit status, so check its message instead
    if "Statistical Testing Complete" not in proc.stdout:
        print(proc.stdout[-3000:], proc.stderr[-3000:])
        raise RuntimeError("NIST STS did not finish; see the output above")
    print(f"NIST STS finished in {(time.time() - t0) / 60:.1f} min")
    return os.path.join(sts_dir, "experiments", "AlgorithmTesting",
                        "finalAnalysisReport.txt")


LINE = re.compile(r"^\s*((?:\d+\s+){10})([0-9.]+)\s*(\*?)\s+"
                  r"(\d+)/(\d+)\s*(\*?)\s+(\w+)\s*$")


def parse_report(path: str) -> dict:
    """Return {sts_name: [(p_T, passed, total, flagged), ...]} with one
    entry per sub-test. `flagged` is True when NIST STS marked the line
    with '*' (proportion or uniformity outside the acceptance range)."""
    rows: dict[str, list[tuple[float, int, int, bool]]] = {}
    for line in open(path).read().splitlines():
        m = LINE.match(line)
        if m:
            rows.setdefault(m.group(7), []).append(
                (float(m.group(2)), int(m.group(4)), int(m.group(5)),
                 bool(m.group(3) or m.group(6))))
    return rows


def min_pass(n: int) -> int:
    """Minimum number of passing sequences, computed as NIST STS 2.1.2 does
    (assess.c): (p - 3 sqrt(p alpha / n)) n with p = 1 - alpha, truncated
    to an integer. For n = 100 this is 96."""
    p = 1 - ALPHA
    return int((p - 3 * math.sqrt(p * ALPHA / n)) * n)


def summarise(rows: dict) -> list[dict]:
    out = []
    for paper_name, sts_name in TESTS:
        subs = rows.get(sts_name, [])
        if not subs:
            out.append({"test": paper_name, "missing": True})
            continue
        props = [p / t for _, p, t, _ in subs]
        k = int(np.argmin(props))
        n = subs[k][2]
        ok = [(p >= min_pass(t)) and (pt >= 1e-4) for pt, p, t, _ in subs]
        flags = [f for *_, f in subs]
        # our reading of the criteria must agree with the NIST report
        assert all(o == (not f) for o, f in zip(ok, flags)), sts_name
        out.append({
            "test": paper_name, "sub_tests": len(subs),
            "worst_passed": subs[k][1], "worst_total": n,
            "min_pass": min_pass(n),
            "min_P_T": min(pt for pt, *_ in subs),
            "sub_tests_passing": sum(ok),
            "verdict": "pass" if all(ok) else "fail",
        })
    return out


def latex_table(summary: list[dict], n_seq: int, re_n: int) -> str:
    lines = [
        r"\begin{table*}[!t]",
        rf"\caption{{NIST SP 800-22 results (NIST STS 2.1.2), {n_seq} "
        r"sequences $\times$ 1{,}050{,}000 bits, $\alpha=0.01$}",
        r"\label{tab:nist}",
        r"\centering",
        r"\begin{threeparttable}",
        r"\footnotesize",
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r"Test & Sub-tests passed & Lowest passing count & Minimum & "
        r"Lowest $P$-value$_T$\\",
        r"\midrule",
    ]
    for s in summary:
        if s.get("missing"):
            lines.append(rf"{s['test']} & not run & -- & -- & --\\")
            continue
        lines.append(
            rf"{s['test']} & {s['sub_tests_passing']}/{s['sub_tests']} & "
            rf"{s['worst_passed']}/{s['worst_total']} & "
            rf"{s['min_pass']}/{s['worst_total']} & {s['min_P_T']:.4f}\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\vskip3pt",
        r"{\raggedright\fontsize{7.5}{9}\selectfont A sub-test passes when "
        r"the number of sequences with $p\ge\alpha$ reaches the minimum "
        r"$\lfloor N(p-3\sqrt{p\alpha/N})\rfloor$ with $p=1-\alpha$, as "
        r"computed by NIST STS, and $P$-value$_T\ge0.0001$. The lowest "
        r"passing count and the lowest $P$-value$_T$ are taken over the "
        r"sub-tests of each test. The random excursion tests use only the "
        rf"{re_n} sequences with at least 500 cycles, as SP 800-22 "
        r"prescribes.\par}",
        r"\end{threeparttable}",
        r"\end{table*}",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sts", required=True,
                    help="folder that contains the compiled assess program")
    ap.add_argument("--n", type=int, default=100, help="number of sequences")
    ap.add_argument("--out", default=None)
    ap.add_argument("--control", action="store_true",
                    help="test os.urandom bits instead (validation run)")
    args = ap.parse_args()
    if args.out is None:
        args.out = os.path.join(ROOT, "nist_sts_control" if args.control
                                else "nist_sts_results")
    os.makedirs(args.out, exist_ok=True)

    if args.control:
        data = os.path.join(args.out, "urandom.bin")
        with open(data, "wb") as fh:
            fh.write(os.urandom(args.n * RECORD_BYTES))
        print(f"control run: {args.n} sequences from os.urandom")
    else:
        data = os.path.join(args.out, "lec_keystreams.bin")
        write_keystreams(data, args.n)
    report = run_sts(args.sts, data, args.n)
    shutil.copy(report, os.path.join(args.out, "finalAnalysisReport.txt"))
    shutil.make_archive(os.path.join(args.out, "experiments"), "zip",
                        os.path.join(args.sts, "experiments",
                                     "AlgorithmTesting"))

    rows = parse_report(report)
    summary = summarise(rows)
    re_n = rows.get("RandomExcursions", [(0, 0, 0)])[0][2]
    import platform
    import scipy
    import numba
    env = {"platform": platform.platform(), "machine": platform.machine(),
           "python": platform.python_version(), "numpy": np.__version__,
           "scipy": scipy.__version__, "numba": numba.__version__}
    print("Environment:", env)
    with open(os.path.join(args.out, "nist_summary.json"), "w") as fh:
        json.dump({"environment": env, "sequences": args.n, "bits": SEQ_BITS,
                   "random_excursion_sequences": re_n,
                   "tests": summary}, fh, indent=1)
    table = latex_table(summary, args.n, re_n)
    with open(os.path.join(args.out, "table1_nist.tex"), "w") as fh:
        fh.write(table)

    print(f"\n{'Test':<28}{'sub':>5}{'worst':>10}{'min':>9}"
          f"{'min P_T':>9}  result")
    for s in summary:
        if s.get("missing"):
            print(f"{s['test']:<28} missing")
            continue
        print(f"{s['test']:<28}{s['sub_tests']:>5}"
              f"{s['worst_passed']:>6}/{s['worst_total']:<3}"
              f"{s['min_pass']:>5}/{s['worst_total']:<3}"
              f"{s['min_P_T']:>9.4f}  "
              f"{s['verdict']} ({s['sub_tests_passing']}/{s['sub_tests']})")
    print(f"\nRandom excursion tests used {re_n} of {args.n} sequences "
          f"(J >= 500 cycles).")
    print(f"LaTeX table written to {args.out}/table1_nist.tex")


if __name__ == "__main__":
    main()
