"""
Timing benchmark for the LEC-CSLM paper, to be run on the authors' own
computer (MacBook with Apple M1) in the macOS Terminal, NOT in Colab.

Place this file in the root of the LEC-based-image-encryption repository
(next to src/ and data/) and run:

    python3 timing_benchmark_mac.py

What it does
  1. Prints the machine details needed for the paper (chip, cores, memory,
     macOS, Python, NumPy, Numba).
  2. Checks that this computer produces exactly the same ciphertexts as the
     ones reported in the paper (SHA-256 of each cipher image).
  3. Times encryption and decryption of Lena, Baboon, and Peppers
     (512 x 512 x 3), single thread, 20 runs each after a warm-up run,
     and reports the median.
  4. Prints the lines to paste into Table 2, the abstract, and Section 6.

Before running: close other apps and keep the laptop on mains power.
"""
from __future__ import annotations

import hashlib
import os
import platform
import statistics
import subprocess
import sys
import time
import urllib.request

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
# single-thread measurement, as stated in the paper
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[var] = "1"

import cv2  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numba  # noqa: E402
import lec_cslm_final_results as fr  # noqa: E402

KEY = ("3f7a1c9e5b2d8f04a6c3e1795d0b8e2f"
       "c4a7d19b6e3f8c25a09d7b4e1f6c3a58")
RUNS = 20
BASE = ("https://raw.githubusercontent.com/mohammadimtiazz/"
        "standard-test-images-for-Image-Processing/master/"
        "standard_test_images")
FILES = {"lena": "lena_color_512.tif", "baboon": "mandril_color.tif",
         "peppers": "peppers_color.tif"}
# SHA-256 of the cipher images behind the numbers in the paper
# (version 3: platform-independent, so every computer must match)
PAPER_CIPHER = {
    "lena": "13de0edf48bf4493260c8301b54e8a51"
            "b47d83bf5f1a8f5caebfab11766ec8fe",
    "baboon": "12ee40b0822218f52d79a7bd8ff5d8f4"
            "227152a81d07a2f39c9fd6743c0b3ebe",
    "peppers": "63451b200618de4bff2d388d7dbc2656"
            "e01bc1029fff209f900331c42132acc5",
}


def sysctl(name: str) -> str:
    try:
        return subprocess.run(["sysctl", "-n", name], capture_output=True,
                              text=True).stdout.strip()
    except OSError:
        return ""


def machine_details() -> dict:
    mem = sysctl("hw.memsize")
    return {
        "chip": sysctl("machdep.cpu.brand_string") or platform.processor(),
        "cores": sysctl("hw.ncpu"),
        "performance cores": sysctl("hw.perflevel0.physicalcpu"),
        "efficiency cores": sysctl("hw.perflevel1.physicalcpu"),
        "memory (GB)": f"{int(mem) / 2**30:.0f}" if mem.isdigit() else "",
        "macOS": platform.mac_ver()[0],
        "architecture": platform.machine(),
        "Python": platform.python_version(),
        "NumPy": np.__version__,
        "Numba": numba.__version__,
        "OpenCV": cv2.__version__,
    }


def load(name: str) -> np.ndarray:
    os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
    path = os.path.join(ROOT, "data", f"{name}.tif")
    if not os.path.exists(path):
        urllib.request.urlretrieve(f"{BASE}/{FILES[name]}", path)
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)


def timed(fn, *args) -> list[float]:
    out = []
    for _ in range(RUNS):
        t0 = time.perf_counter()
        fn(*args)
        out.append(time.perf_counter() - t0)
    return out


def main() -> None:
    info = machine_details()
    print("Machine")
    for k, v in info.items():
        print(f"  {k:<18} {v}")

    rows = {}
    identical_all = True
    for name in ("lena", "baboon", "peppers"):
        img = load(name)
        cipher, header = fr.fast_encrypt(img, KEY)          # warm-up + JIT
        rec = fr.fast_decrypt(cipher, KEY, header)
        assert np.array_equal(rec, img), "decryption failed"
        digest = hashlib.sha256(cipher.tobytes()).hexdigest()
        same = digest == PAPER_CIPHER[name]
        identical_all &= same
        enc = timed(fr.fast_encrypt, img, KEY)
        dec = timed(fr.fast_decrypt, cipher, KEY, header)
        mbit = img.size * 8 / 1e6
        rows[name] = (statistics.median(enc) * 1e3,
                      statistics.median(dec) * 1e3,
                      mbit / statistics.median(enc),
                      min(enc) * 1e3, max(enc) * 1e3, same)
        print(f"\n{name.capitalize()}: ciphertext identical to the paper: "
              f"{'YES' if same else 'NO'}")
        print(f"  encryption  median {rows[name][0]:.1f} ms "
              f"(min {rows[name][3]:.1f}, max {rows[name][4]:.1f}) -> "
              f"{rows[name][2]:.1f} Mbit/s")
        print(f"  decryption  median {rows[name][1]:.1f} ms")

    t = [rows[n][0] for n in rows]
    thr = [rows[n][2] for n in rows]
    print("\n" + "=" * 72)
    print("PASTE INTO THE PAPER")
    print("=" * 72)
    print("Table 2 rows:")
    print(r"Enc.\ time (ms) & " +
          " & ".join(f"{rows[n][0]:.1f}" for n in rows) + r"\\")
    print(r"Dec.\ time (ms) & " +
          " & ".join(f"{rows[n][1]:.1f}" for n in rows) + r"\\")
    print(r"Throughput (Mbit/s) & " +
          " & ".join(f"{rows[n][2]:.1f}" for n in rows) + r"\\")
    print(f"\nAbstract and Section 6: {min(t):.0f}--{max(t):.0f} ms "
          f"({min(thr):.1f}--{max(thr):.1f} Mbit/s)")
    print(f"\nHardware sentence: {info['chip']}, {info['cores']} cores "
          f"({info['performance cores']} performance + "
          f"{info['efficiency cores']} efficiency), {info['memory (GB)']} GB "
          f"memory, macOS {info['macOS']}, Python {info['Python']}, NumPy "
          f"{info['NumPy']}, Numba {info['Numba']}; median of {RUNS} "
          f"single-thread runs.")
    if identical_all:
        print("\nAll ciphertexts are bit-identical to the paper's, so the "
              "security metrics in the paper also hold on this computer.")
    else:
        print("\nWARNING: at least one ciphertext differs from the paper's. "
              "Check that the version 3 code is in use (run "
              "cross_platform_check.py) and send this output back.")


if __name__ == "__main__":
    main()
