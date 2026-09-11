# Cryptanalysis and Security Discussion (manuscript section draft)

## Threat model

We assume the Kerckhoffs setting: the adversary knows the complete algorithm —
the LEC-CSLM map, the geometry construction, the permutation and diffusion
structure — and is limited only by ignorance of the 256-bit external key K.
We consider ciphertext-only, known-plaintext (KPA), chosen-plaintext (CPA),
chosen-ciphertext (CCA), differential, and brute-force adversaries, as well as
attacks specific to chaos-based ciphers: parameter estimation, phase-space
reconstruction, and exploitation of finite-precision dynamical degradation.

## Key space

The external key is 256 bits, giving a brute-force space of 2²⁵⁶ ≈ 1.16×10⁷⁷,
far beyond the 2¹⁰⁰ threshold conventionally cited as sufficient against
exhaustive search. The derived chaotic state (x₀, y₀, μ, γ, β_x, β_y) occupies
six IEEE-754 doubles whose usable granularity exceeds 2⁵⁰ values per
parameter, so the derived space does not bottleneck the external space; the
effective security level is that of the key and of SHA-256, namely 2²⁵⁶
against preimage search. Because every subkey is a segment of a single SHA-256
digest, related-key structure is inherited from the hash: our measurement over
32 independent single-bit key flips gives a cipher NPCR of 99.6085% on average
(minimum 99.5925%, standard deviation 0.008), indistinguishable from the
theoretical expectation 99.6094% for independent random ciphers, so no
related-key regularity is observable at the ciphertext level.

## Known- and chosen-plaintext attacks

The classical break of permutation–XOR chaotic ciphers is keystream recovery:
an adversary who obtains (or chooses) one plaintext under a fixed key XORs it
against its ciphertext, recovers the keystream and permutation, and decrypts
every other image encrypted under that key. This attack is structurally
inapplicable here because the key schedule is plaintext-dependent:
H = SHA-256(K ∥ SHA-256(P)) seeds the feature points, the map parameters, the
permutation, and the keystream, so the keystream of one image is valid for
that image only. A CPA adversary encrypting the all-zero image learns the
keystream of the all-zero image and nothing transferable; our all-black and
all-white experiments (Section X) confirm ciphers of full entropy (7.9993)
and standard NPCR under one-bit modification. Two-time-pad conditions cannot
arise, since two distinct plaintexts never share a keystream even under the
same external key.

## Chosen-ciphertext behaviour

Decryption of a modified or adversarial ciphertext under the correct key
yields, by the local error propagation of the inverse recurrences, a
plaintext-domain image whose damaged samples are scattered by the inverse
permutation; no oracle relation between chosen ciphertext perturbations and
key material is created, because the key material depends only on (K, header)
and never on the ciphertext content. Decryption under a wrong key (one hex
digit changed) produces noise of entropy 7.9993–7.9998 with no residual
structure, measured on all test images.

## Differential attack

A differential adversary requires the cipher difference induced by controlled
plaintext differences to be biased. Measured over 16 random single-bit pixel
flips on Lena 512² RGB, the full-cipher NPCR is 99.6042% on average (min
99.5948%) and UACI 33.4459% (min 33.3906%), both bracketing the theoretical
ideals (99.6094%, 33.4635%); the same holds for every USC-SIPI test image and
for the degenerate all-black/all-white plaintexts. Two mechanisms produce
this: the SHA-256 avalanche regenerates the entire keystream and permutation
from any plaintext change, and the two-pass chained diffusion propagates any
residual difference across all M·N·C samples in both directions.

## Determinism and the ciphertext header (limitation and remedy)

The 32-byte header SHA-256(P) travels publicly. By preimage resistance it
reveals nothing recoverable about P; however, it does make encryption
deterministic: the same image under the same key always yields the same
header and ciphertext, so an adversary can detect plaintext equality across
transmissions. Where this matters, the scheme extends to probabilistic
encryption at no structural cost by hashing a per-encryption 64-bit random
nonce alongside the image, H = SHA-256(K ∥ SHA-256(P) ∥ nonce), with the
nonce transmitted in the header. We state this as a deployment option; all
experiments in this paper use the deterministic form for reproducibility.

## Attacks on the chaotic core

Parameter-estimation and phase-space-reconstruction attacks on chaotic
ciphers assume the adversary can observe or reconstruct map trajectories.
Here the observable keystream byte is K_i = ⌊s_i·10¹⁴⌋ mod 256 — the 47th
and lower significant bits of the state — while the coarse trajectory
information that reconstruction techniques exploit is discarded; recovering
s_i from K_i requires inverting a 2⁴⁶-fold information loss per sample.
Even a full-state oracle would then face inverting SHA-256 to reach the key.
The mod-1 folding additionally makes the map non-invertible with 21+
preimages per state component, so backward iteration is exponentially
ambiguous.

Finite-precision dynamical degradation — the collapse of digital chaos onto
short cycles — is the remaining structural concern for any chaos-based
design. Three factors bound its impact here. First, uniform expansion
(σ_min(J) ≥ 9.68 everywhere) precludes the attracting short cycles that
degrade contracting or window-bearing maps; pseudo-orbits in IEEE-754 double
precision inherit the expansion of the exact map. Second, the exposure per
schedule instance is small: one (key, image) pair consumes at most M·N·C ≈
7.9×10⁵ samples of a state space of roughly 2¹⁰⁴ representable pairs, after
which the next image reseeds the trajectory through SHA-256; no trajectory is
ever long enough for cycle entry to be plausible, and our 50×1.05M-bit NIST
protocol (Section Y) shows no periodicity signature (DFT, serial, and
linear-complexity tests all pass). Third, the 1000-iteration burn-in
eliminates transient correlation with the seed.

## Reproducibility contract

Decryption requires bit-exact regeneration of the keystream, so the
floating-point contract must be explicit: all arithmetic is IEEE-754 binary64
with round-to-nearest-even, and the only transcendental call is sin(), whose
correctly-rounded behaviour is not guaranteed across libm implementations.
Our reference and numba implementations agree bit-exactly on x86-64/glibc
(asserted at runtime). For heterogeneous deployment the paper specifies two
options: ship a table-free correctly-rounded sine (e.g., a CRLibm-style
implementation) with the cipher, or use the fixed-point port of the map in
which sin is replaced by a Q1.62 polynomial evaluated identically on all
platforms. This contract, stated explicitly, addresses the reproducibility
objection that reviewers correctly raise against floating-point chaotic
ciphers.

## Summary table (for the manuscript)

| Attack | Mechanism of resistance | Evidence |
|---|---|---|
| Brute force | 2²⁵⁶ key space | key-space analysis |
| KPA / CPA keystream reuse | plaintext-bound SHA-256 schedule | all-black/white tests; per-image keystream |
| Differential | schedule avalanche + two-pass diffusion | NPCR 99.60±0.01 over 48 flip experiments |
| Related-key | SHA-256 subkey derivation | 32-flip key avalanche, no bias |
| Wrong-key decryption | full keystream divergence | noise, entropy ≥ 7.9993 |
| Phase-space reconstruction | fine-digit extraction (≥2⁴⁶ info loss/sample) + mod-1 non-invertibility | construction |
| Dynamical degradation | provable uniform expansion; ≤7.9×10⁵ samples per seed | LE bound; NIST 50×1.05M bits |
| Plaintext-equality leak (limitation) | none in deterministic mode | nonce extension specified |
