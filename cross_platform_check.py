"""
Cross-platform check for the LEC-CSLM cipher, version 3
(platform-independent geometry and sine).

Follows the cipher step by step and compares every intermediate value,
and the final Lena ciphertext, with the reference values from x86-64
Linux. With version 3, every line should say "same" on any computer.

Run it in the repository folder (next to src/) or inside src/:
    macOS Terminal:  python3 cross_platform_check.py
    Google Colab:    !python cross_platform_check.py
It takes about one minute. Send the whole output back.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sys
import urllib.request

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = HERE if os.path.exists(os.path.join(HERE, "lec_cslm_phase02.py")) \
    else os.path.join(HERE, "src")
ROOT = os.path.dirname(SRC)
sys.path.insert(0, SRC)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import scipy  # noqa: E402
import numba  # noqa: E402
import lec_cslm_phase02 as p02  # noqa: E402
import lec_cslm_phase34 as p34  # noqa: E402
import lec_cslm_final_results as fr  # noqa: E402

KEY = ("3f7a1c9e5b2d8f04a6c3e1795d0b8e2f"
       "c4a7d19b6e3f8c25a09d7b4e1f6c3a58")
URL = ("https://raw.githubusercontent.com/mohammadimtiazz/"
       "standard-test-images-for-Image-Processing/master/"
       "standard_test_images/lena_color_512.tif")
REF = json.loads('{"files":{"lec_cslm_phase02.py":"289c3957ffe2474d2875a2af93e4891a5ddf933dd8393bd79d0e9576c7e4f43f","lec_cslm_phase34.py":"6641ede554cf88414d03d2dde62b8800d5e8d7255ae5a7ac7f3f841329fac564","lec_cslm_final_results.py":"8c0904216a348a9b662e76ead5734d7bb321f11793f460669441331845e544bb"},"plain":"01f8ff0e23a809255ae52a9857a7aeb0f89d92610205fef29c36c3d359ac3339","cases":{"Lena (paper test key)":{"key":"3f7a1c9e5b2d8f04a6c3e1795d0b8e2fc4a7d19b6e3f8c25a09d7b4e1f6c3a58","img_hash":"01f8ff0e23a809255ae52a9857a7aeb0f89d92610205fef29c36c3d359ac3339","H":"ac60702e2acd10f5eb0ad1a29b26ed1b5456a54f72efb196853609c776642efe","points":["0x1.7410000000000p+8","0x1.8320000000000p+7","0x1.22c0000000000p+8","0x1.ba80000000000p+8","0x1.7380000000000p+5","0x1.9020000000000p+7","0x1.b330000000000p+8","0x1.2d80000000000p+6","0x1.6d20000000000p+7","0x1.2d80000000000p+5","0x1.6960000000000p+8","0x1.c9a0000000000p+8","0x1.3bd0000000000p+8","0x1.3300000000000p+5","0x1.ecd0000000000p+8","0x1.e570000000000p+8","0x1.8680000000000p+5","0x1.8e10000000000p+8","0x1.deb0000000000p+8","0x1.f310000000000p+8","0x1.0fc0000000000p+7","0x1.8bd0000000000p+8","0x1.7980000000000p+8","0x1.a680000000000p+6","0x1.4900000000000p+8","0x1.b480000000000p+7","0x1.5a00000000000p+5","0x1.1ef0000000000p+8","0x1.b310000000000p+8","0x1.a580000000000p+6","0x1.d000000000000p+3","0x1.2d30000000000p+8","0x1.e630000000000p+8","0x1.0640000000000p+6","0x1.bd70000000000p+8","0x1.9400000000000p+2","0x1.a040000000000p+6","0x1.39b0000000000p+8","0x1.d960000000000p+7","0x1.01a0000000000p+7","0x1.0970000000000p+8","0x1.a000000000000p+0","0x1.de20000000000p+7","0x1.87f0000000000p+8","0x1.7f40000000000p+6","0x1.2f40000000000p+8","0x1.05b0000000000p+8","0x1.b650000000000p+8","0x1.2210000000000p+8","0x1.7d00000000000p+5","0x1.1400000000000p+3","0x1.ab00000000000p+7","0x1.0370000000000p+8","0x1.28c0000000000p+7","0x1.9040000000000p+6","0x1.b270000000000p+8","0x1.9f80000000000p+6","0x1.8700000000000p+5","0x1.6e30000000000p+8","0x1.e410000000000p+8"],"circles":["0x1.0000000000000p+9","0x1.3295aab405b38p+8","0x1.67c21f6903c2fp+7","0x0.0p+0","0x1.0000000000000p+9","0x1.efd026fb8229ap+6","0x1.b599a9dbf1955p+7","0x1.0f50f7b32427bp+8","0x1.e93eb9312dbb1p+6","0x1.5e388cfb18b75p+8","0x1.5141b9ddc5b6dp+8","0x1.e3892c5c74132p+6"],"params":["0x1.e7c08b29d9378p-3","0x1.c44272df977d8p-3","0x1.2cd68fa600000p+0","0x1.0ca6ddea4cccdp-1","0x1.46657f8cecc86p-1","0x1.566887af58569p-3"],"prefix":{"1":"0b3d564d317d2903","2":"11f872b299ff4eae","4":"0c90d0817d691c3a","8":"f9d5ad7c903f4309","16":"5e210bf4f0714ef2","32":"3bd037dc2a5085b0","64":"dcb0a2aac751c468","128":"25feb33ef9f8e5ec","256":"0cc965b9861f2605","512":"a6b3abf7e89a9074","1024":"79dcf85af0bac2df","2048":"3b2381ea124b5ef7","4096":"6071cee752490ff7","8192":"38da1ce30893170d","16384":"6dbdc5d66747bf51","32768":"aacf2ebacb5a2bb3","65536":"05679f5466c4b90b","131072":"40dffe213a030d0e","262144":"45f92ad1ef0e3dd8","524288":"fb6996c457384937","1048576":"a6cf51404924b815","786432":"a6cf51404924b815"}},"NIST sequence 42":{"key":"14a4f5509edbd06e85645511fc0e724ddd8b865fc7435746d06997429bab297a","img_hash":"21951fa3217d8bc7d024ba5491f753b80fab576f28fecbc0c934c4d389c3b97a","H":"ad60290a0da790d287b4a63363a7fb3144bd54c0b9e5d8d8aca8bfbe0edaaad9","points":["0x1.cab0000000000p+8","0x1.fc80000000000p+8","0x1.5500000000000p+8","0x1.18e0000000000p+7","0x1.5110000000000p+8","0x1.f8c0000000000p+6","0x1.c600000000000p+8","0x1.0d60000000000p+7","0x1.fc30000000000p+8","0x1.3ba0000000000p+8","0x1.f5c0000000000p+8","0x1.cfa0000000000p+7","0x1.0940000000000p+6","0x1.dcc0000000000p+7","0x1.ee30000000000p+8","0x1.3da0000000000p+7","0x1.6400000000000p+5","0x1.ca00000000000p+8","0x1.5980000000000p+5","0x1.c200000000000p+7","0x1.e6a0000000000p+7","0x1.5a80000000000p+5","0x1.5b80000000000p+8","0x1.1b60000000000p+7","0x1.8430000000000p+8","0x1.3b20000000000p+7","0x1.18f0000000000p+8","0x1.5c00000000000p+2","0x1.f1c0000000000p+8","0x1.f6c0000000000p+7","0x1.f810000000000p+8","0x1.f980000000000p+5","0x1.7200000000000p+8","0x1.6040000000000p+6","0x1.f1b0000000000p+8","0x1.5950000000000p+8","0x1.3ec0000000000p+7","0x1.e900000000000p+5","0x1.c1c0000000000p+7","0x1.d900000000000p+6","0x1.5900000000000p+4","0x1.31a0000000000p+8","0x1.e840000000000p+6","0x1.c5e0000000000p+8","0x1.4740000000000p+7","0x1.ac40000000000p+6","0x1.1900000000000p+8","0x1.0300000000000p+6","0x1.f640000000000p+6","0x1.9980000000000p+6","0x1.42d0000000000p+8","0x1.7850000000000p+8","0x1.3e60000000000p+7","0x1.8990000000000p+8","0x1.3750000000000p+8","0x1.0c80000000000p+8","0x1.e8e0000000000p+8","0x1.1d50000000000p+8","0x1.7840000000000p+7","0x1.d9b0000000000p+8"],"circles":["0x0.0p+0","0x0.0p+0","0x1.440414847c227p+7","0x1.3e5dfbf60576fp+8","0x1.0000000000000p+9","0x1.0f854604a214cp+7","0x1.751c0fb949c61p+7","0x1.0fcc7f43a8748p+8","0x1.f3348785ff5bep+6","0x1.a37aacf9e5536p+8","0x1.9ce0288e14e1dp+8","0x1.9d66d91150277p+6"],"params":["0x1.14ec5129c74ffp-1","0x1.dc3251eee7976p-2","0x1.18d9fd1b80000p+0","0x1.52a7d3d0b3333p+0","0x1.59517f7c1db55p-1","0x1.b12dde890f695p-1"],"prefix":{"1":"c729a2a434e98f11","2":"c496b3cc39c097d1","4":"8fd32f577a2ead14","8":"3f492a2e6e5466cf","16":"b778f30053beea84","32":"476661fb46b2991e","64":"71c8ed314a45e183","128":"0044c78685063309","256":"22c3c5bf707ea849","512":"b076cdcd33e69d5f","1024":"b6c921c7c26bbb20","2048":"9efaf4d5fad7260d","4096":"71e110a3d2395dfe","8192":"aec6c3f549c21f1a","16384":"c24f381c27df9c5f","32768":"3e05b92410e5d738","65536":"34eea04c55849048","131072":"4a98cd359548319e","262144":"dea996d935702fe1","524288":"33e49041c2fb0d49","1048576":"710c6223fa0c8d04","786432":"710c6223fa0c8d04"}}},"args":"9105536637e22e65","psin":"fa94863ea6d3aceb","lena_cipher":"13de0edf48bf4493260c8301b54e8a51b47d83bf5f1a8f5caebfab11766ec8fe"}')
BAD: list[str] = []


def say(tag: str, ok: bool, detail: str = "") -> bool:
    print(f"  [{'same' if ok else 'DIFFERENT':>9}] {tag}  {detail}")
    if not ok:
        BAD.append(tag)
    return ok


def run_case(name: str, ref: dict) -> None:
    print(f"\n--- {name} ---")
    ks = p34._schedule_from_hash(ref["key"], bytes.fromhex(ref["img_hash"]))
    say("key schedule (SHA-256)", ks.digest.hex() == ref["H"])
    pts = p02.generate_points(ks.k1_point_seed, 30, width=512, height=512)
    say("30 feature points (SHA-256 lattice)",
        [float(v).hex() for v in pts.ravel()] == ref["points"])
    rp = np.array([float.fromhex(v) for v in ref["points"]]).reshape(30, 2)
    circ, _ = p02.k_largest_empty_circles(rp, 512, 512, 4)
    say("4 largest empty circles (exact arithmetic)",
        [float(v).hex() for v in circ.ravel()] == ref["circles"])
    rc = np.array([float.fromhex(v) for v in ref["circles"]]).reshape(4, 3)
    par = p02.derive_map_parameters(rc, ks, 512, 512)
    say("map parameters", [float(v).hex() for v in par.as_tuple()]
        == ref["params"])
    rpar = [float.fromhex(v) for v in ref["params"]]
    total = 512 * 512 * 3
    buf = np.empty(2 * ((total + 1) // 2))
    fr._iterate_kernel(*rpar, (total + 1) // 2, p34.BURN_IN, buf)
    last_ok, first_diff = 0, None
    for n in sorted(int(k) for k in ref["prefix"]):
        if hashlib.sha256(buf[:n].tobytes()).hexdigest()[:16] == ref["prefix"][str(n)]:
            last_ok = n
        else:
            first_diff = n
            break
    say("LEC-CSLM iteration, all 786,432 values", first_diff is None,
        "" if first_diff is None else
        f"identical up to value {last_ok:,}, different by value {first_diff:,}")


def main() -> None:
    print("Machine:", platform.platform(), "|", platform.machine())
    print("Versions: Python", platform.python_version(), "| NumPy",
          np.__version__, "| SciPy", scipy.__version__, "| Numba",
          numba.__version__, "| OpenCV", cv2.__version__)
    print("Code folder:", SRC)

    print("\n--- Code and image ---")
    for fname, digest in REF["files"].items():
        with open(os.path.join(SRC, fname), "rb") as fh:
            say(f"{fname} is the version 3 code",
                hashlib.sha256(fh.read()).hexdigest() == digest)
    path = None
    for d in (os.path.join(ROOT, "data"), os.path.join(SRC, "data"), HERE):
        if os.path.exists(os.path.join(d, "lena.tif")):
            path = os.path.join(d, "lena.tif")
            break
    if path is None:
        path = os.path.join(HERE, "lena.tif")
        urllib.request.urlretrieve(URL, path)
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    say("Lena pixels as read by OpenCV",
        hashlib.sha256(img.tobytes()).hexdigest() == REF["plain"])

    for name, ref in REF["cases"].items():
        run_case(name, ref)

    print("\n--- Portable sine on 1,000,000 test arguments ---")
    args = (np.arange(1_000_000, dtype=np.float64) * 0.6180339887498949) % 1.0
    say("test arguments", hashlib.sha256(args.tobytes()).hexdigest()[:16]
        == REF["args"])
    ps = np.array([p02.psin(float(a)) for a in args])
    nb = np.array([fr._psin(float(a)) for a in args])
    say("psin (Python)", hashlib.sha256(ps.tobytes()).hexdigest()[:16] == REF["psin"])
    say("psin inside Numba", hashlib.sha256(nb.tobytes()).hexdigest()[:16] == REF["psin"])

    print("\n--- End to end ---")
    ref_c, _ = p34.encrypt(img, KEY)
    fast_c, h = fr.fast_encrypt(img, KEY)
    say("reference and Numba paths agree on this computer",
        np.array_equal(ref_c, fast_c))
    say("Lena ciphertext equals the paper's",
        hashlib.sha256(fast_c.tobytes()).hexdigest() == REF["lena_cipher"])
    say("decryption recovers Lena exactly",
        np.array_equal(fr.fast_decrypt(fast_c, KEY, h), img))

    print("\n" + "=" * 72)
    if not BAD:
        print("ALL SAME: this computer produces exactly the paper's key "
              "material and ciphertexts.")
    else:
        print("DIFFERENCES FOUND in:", "; ".join(BAD))
    print("=" * 72)


if __name__ == "__main__":
    main()
