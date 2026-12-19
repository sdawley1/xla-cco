#!/usr/bin/env python3

"""
Single home of every numerical tolerance used by the test suite.

Oracle tolerances must come from this file. Test-local literals are
permitted only for analytic or round-trip checks.

Samuel J. Dawley
11/2026
"""

# ============================================================
# CONSTANTS
# ============================================================

# Energy is a sum of M positive terms; summation-order differences stay ~1e3 ulp.
RTOL_KERNEL_E: float = 1e-12
# Forces add a trig-weighted sum of M vectors, so cancellation costs ~2 digits.
RTOL_KERNEL_F: float = 1e-10
# Central finite differences with h ~ 1e-6 are accurate to ~h^2 + eps/h ~ 1e-6.
ATOL_FD: float = 1e-6
# Descent trajectories amplify roundoff mildly over O(1e3) steps (energy level).
TRAJ_RTOL_E: float = 1e-9
# FD roundoff: energy and phase rounding (eps*theta) give C*eps*(E+theta*dE/dtheta),
# divided by h in the stencil; the factor 8 covers summation and the two evaluations.
FD_ROUNDOFF_C: float = 8.0
# Central-difference truncation is (h^2/6)|E_sss|; |E_sss| <= (2 pi n_max)^3 sum(w)
# N^2 / V (loose: only the 2(N-1) pair terms containing particle i depend on s_i).
FD_TRUNC_C: float = 1.0 / 6.0

# Descent iterates vs the transcribed C++ loop: both use the same arithmetic up to
# summation order of the energy sums (~1e-16 relative), times step 1e-3 per move.
ATOL_DESCENT_ITERATE: float = 1e-14
# L-BFGS pass-schedule equivalence (3 passes vs 3 restarts): the only difference is
# the s -> x -> s round trip, ~1 ulp per pass amplified over a short run.
ATOL_PASS_RESTART_S: float = 1e-8
# vmap vs unbatched execution: XLA fuses/reduces batched dots in a different order,
# so lanes differ at ~1 ulp per step (measured 1e-15 on s after 150 descent steps).
ATOL_VMAP_S: float = 1e-12
# Same effect on energies and gradient norms (cancellation in |g| costs ~2 digits).
RTOL_VMAP_E: float = 1e-9

# Per-config absolute floor for kernel energy checks: C_E eps sqrt(N M E_i), the
# cancellation scale of M unit-weight terms; measured max ratio 1.0 over the
# kernel test configs; 4x headroom.
C_E: float = 4.0
# Grad-sum roundoff: each particle gradient is a sum whose terms reach
# (4 pi n_max / V) sum(w) N before cancellation (|rho| <= N); N such terms add
# with error ~ C eps each, and the factor 8 covers summation order and trig error.
GRAD_SUM_C: float = 8.0
# Absolute floor for the grad-sum check when every term is tiny.
GRAD_SUM_FLOOR: float = 1e-14

# ----- molecular dynamics (xla_cco.dynamics) -----
# P1 placeholders: each MD task replaces a value only with a derivation here.
# Verlet on a harmonic oscillator follows the exact discrete map; only roundoff
# (~1e-16 per step, grown linearly over <= 1e4 steps) separates them.
ATOL_MD_VERLET_EXACT: float = 1e-12
# Global error ratio for dt -> dt/2 is 4 for a second-order method; +-0.3 allows
# the O(dt^4) correction at the dt used in the order test.
MD_ORDER_RATIO_TOL: float = 0.3
# Family-wise false-alarm rate of every statistical MD test (Bonferroni over the
# m comparisons of one test: z_crit = Phi^-1(1 - MD_FAMILY_ALPHA / (2 m))).
MD_FAMILY_ALPHA: float = 1e-3
# Smallest relative bias the statistical validations must detect with z >= 6.
MD_BIAS_DETECT: float = 0.05
# ----- molecular dynamics: T1 (integrators and thermal sampling) -----
# Time reversal of Verlet (fixed-seed unit test only, |r| <= 10; for any |r| see
# MD_REVERSE_ULPS_PER_STEP): forward and backward maps cancel up to ~1 ulp of
# |r| <= 10 per step and coordinate (1e-15), grown at most linearly by the smooth
# stealthy force over <= 200 steps: 200 * 2e-15 ~ 4e-13 < 1e-12.
ATOL_MD_REVERSE: float = 1e-12
# Verlet vs a NumPy Cartesian oracle in a 32 x 16 sqrt(3) cell: same products up to
# summation order (~1 ulp of |r| <= 60, i.e. 7e-15 per step) on a stable linear map,
# random-walk growth over 500 steps: sqrt(500) * 7e-15 ~ 2e-13 < 1e-12.
ATOL_MD_CART_ORACLE: float = 1e-12
# Verlet energy on a harmonic oscillator: the map conserves exactly
# v^2 + (1 - (w h)^2 / 4) w^2 x^2, so E oscillates about its time mean <E> with
# max |E - <E>| / <E> = (w h)^2 / (8 - (w h)^2) <= 1.1 (w h)^2 / 8 for w h <= 0.85.
MD_VERLET_ENERGY_FACTOR: float = 1.1
# COM removal: each v_i - mean rounds by <= eps |v_i| / 2 and the check's own sum
# adds as much again, so |sum_i v_i| <= n eps max|v| (factor 1, both bounds summed).
MD_COM_ROUNDOFF_C: float = 1.0
# Spec form for the reference draws (n = 16, T = 1): the n eps max|v| bound is
# 16 * 2.2e-16 * 5 ~ 1.8e-14 worst case, but the roundoff is a random walk of 16
# terms (~4 * 2.2e-16 * 1 ~ 1e-15); measured max over 2000 draws is ~4e-15.
ATOL_MD_COM: float = 1e-14
# Blocked (Flyvbjerg-Petersen) z-score bound for BAOAB <x^2> = T / w^2: one
# comparison per configuration, P(|z| > 4) = 6e-5 under the null (< MD_FAMILY_ALPHA).
MD_BLOCK_Z: float = 4.0
# Kolmogorov-Smirnov acceptance threshold (spec: p > 1e-3 per component; the draws
# are seeded, so a pass is deterministic).
MD_KS_PVALUE: float = 1e-3
# Harmonic draws have no component along zero modes: the null-space projection is
# the eigh rounding eps * lambda_max / lambda_min(nonzero) <~ 1e-12 (condition
# <= 1e4 in the test systems) times |displacement|; 1e-9 leaves 1000x headroom.
RTOL_MD_ZERO_MODE: float = 1e-9
# Cartesian Hessian vs jax.hessian of r -> Phi(r inv(B)): the same sums in another
# order, cancellation in the diagonal blocks costs ~3 digits (relative to max|H|).
RTOL_MD_HESSIAN: float = 1e-12
# Quadratic form dr K dr^T of a harmonic draw vs |xi|^2: eigh of K (condition
# <= (40 / 0.5)^2 * cond(C) * (1 + |shear|)^2 ~ 7e4 in the property test) gives a
# relative error ~ eps * cond ~ 1.5e-11; 1e-8 leaves ~1000x headroom.
RTOL_MD_QUADFORM: float = 1e-8
# Blocked-error self-test: the returned maximum over levels with >= 128 blocks has
# per-level relative sd <= sqrt(2 / 127) = 0.125, so it stays within ~2.8 sd = 0.35
# of the true standard error (one-sided upward bias by construction).
MD_BLOCK_SE_RTOL: float = 0.35
# One Verlet step on O(1) values (|x| <= 1.5): <= 4 roundings of eps/2 |x| each,
# ~7e-16 < 1e-15 (the NumPy check repeats the same operations).
ATOL_MD_ONE_STEP: float = 1e-15
# Sums of n d <= 33 squares in different orders (JAX vs NumPy): <= n d eps ~ 7e-15.
RTOL_MD_KE: float = 1e-14
# sqrt(T) x vs sqrt(T) x from another (correctly rounded) sqrt: identical on CPU;
# 4 ulps allow one extra rounding in sqrt and in the product on other backends.
MD_SQRT_T_ULPS: float = 4.0
# COM shift vs x - mean(x): mean summation order differs by <= eps max|x| and the
# subtraction rounds by <= eps max|x|; factor 4 (times eps max|x|) leaves 2x room.
MD_COM_SHIFT_C: float = 4.0
# Free-particle drift r + dt/2 v + dt/2 v' vs r + dt/2 (v + v'): <= 4 roundings of
# eps/2 times (|r| + dt |v|) each; factor 8 (times eps * scale) leaves 4x room.
MD_DRIFT_IDENTITY_C: float = 8.0
# Time reversal at any |r| (property test, D-020): roundoff of ~1 ulp of max(1, |r|)
# per step, amplified by the chaotic flow over the 2 n forward/backward steps. The
# bound C * 2 n * eps * max(1, |r|) with C = 16 (= 1280 eps |r| at n = 40) covers the
# measured worst: 17 eps |r| over 8000 runs at dt <= 0.02 (the property domain) and
# 538 eps |r| at the dt = 0.05 Hypothesis repro (the largest of 8000 dt = 0.05 runs).
MD_REVERSE_ULPS_PER_STEP: float = 16.0

# ----- MD observables and the energy extension (T2) -----
# Winding vs batten2008_winding.cumulative_winding and vs analytic rotations: each
# step is atan2 of the product rho_new conj(rho_old), rounded to <= ~2 ulp(pi)
# ~ 1e-15 (the reference takes np.angle of the same product, the analytic path
# rounds its phase by eps * omega t <= 1e-14); over the <= 400 steps of those
# tests the sums drift by <= 4e-13, so 1e-12 leaves 2.5x headroom.
ATOL_MD_WINDING: float = 1e-12
# The accumulators also round each addition by <= eps W / 2 at magnitude W (and the
# reference sums turns, then multiplies by 2 pi): over F <= 400 steps that is
# <= F eps / 2 ~ 4.4e-14 relative (measured 3.8e-15 at W ~ 470 rad); 1e-13.
RTOL_MD_WINDING: float = 1e-13
# wave_densities (k . r) vs collective_density (2 pi n . s, s = r inv(B)): the two
# phases differ by the rounding of r inv(B) and of n 2 pi inv(B)^T, a few eps
# |theta| with |theta| <= 2 pi max|n| d max|s| <= 2 pi * 4 * 3 * 4 ~ 300 in the
# tests (unwrapped s up to 4), i.e. <= ~2e-13 per particle; the check scales the
# bound by N (atol = ATOL_MD_WAVE_PER_PARTICLE * N), 5x headroom.
ATOL_MD_WAVE_PER_PARTICLE: float = 1e-12
# Phase-table rho vs trig rho: a table factor z^p (cumulative product) carries
# ~p eps relative error and z itself eps 2 pi |s| (as does the trig phase), so one
# (k, j) term is off by <= (1 + 2 pi |s|) n_max d eps; N terms add. The check uses
# atol = C eps N (1 + 2 pi) n_max d, i.e. the |s| <= 1 form, with C = 4 covering
# |s| <= 2 of the tests (measured error <= 1.83 such units even at |s| <= 20).
TABLE_RHO_C: float = 4.0
# Rice formula <|theta'|> = sigma_rho' / sigma_rho, and zero mean net winding of
# the same paths: the plan's 3 sigma criterion per fixed-seed z-test (false alarm
# 0.27% per seed; measured z SD 1.00 over 12 seeds).
MD_RICE_Z: float = 3.0
# center_of_mass vs np.mean: two summation orders of n = 9 values |r| <= 12 differ
# by <= (n - 1) eps max|r| = 8 * 2.2e-16 * 12 = 2.1e-14 (measured 5.6e-17).
ATOL_MD_COM_MEAN: float = 3e-14
# com_correct vs NumPy rho exp(-i k . R_cm): rounding <= c eps |rho| (1 + |theta|),
# |rho| <= N = 9, |theta| <= 60 in the tests, c = 4: 4 * 2.2e-16 * 9 * 61 = 4.8e-13.
ATOL_MD_COM_RHO: float = 1e-12
# One winding step from 0.25: atan2 (1 ulp) of a product whose angle rounds by
# <= 2 eps, plus the addition (1 ulp), at magnitude <= pi + 0.25 (ulp 4.4e-16):
# <= 4 * 4.4e-16 = 1.8e-15.
ATOL_MD_WIND_ONE_STEP: float = 2e-15
# COM-corrected winding of rigidly translated paths: the corrected rho differ by
# roundoff N eps |theta| <= 40 * 2.2e-16 * 600 ~ 5e-12 (translations <= 8 add to
# |theta|); with the test floor S > 1e-4 (|rho| >= 1e-2) each step's angle moves
# by <= 5e-10 and 8 steps by <= 4e-9; 1e-8 leaves 2.5x headroom.
ATOL_MD_COM_WIND: float = 1e-8

# ----- MD driver (T5) -----
# make_waves kvec = n @ 2 pi inv(B)^T vs the same product in another summation order
# (KSet.k, NumPy matmul): <= d roundings of eps |k| with |k| <= 60 in the tests,
# i.e. <= 3 * 1.1e-16 * 60 = 2e-14; 1e-12 (absolute; scaled by max|k| against KSet).
RTOL_MD_KVEC: float = 1e-12
# Force/Phi/rho of make_force_fn vs jax.grad of the direct Cartesian sum: the phases
# 2 pi n . (r inv(B)) and k . r differ by a few eps |theta| (|theta| <= ~200 for the
# unwrapped test positions), so each of the M N terms (|term| <= |k|) is off by
# <= ~1e-13 relative; sums of M N <= 600 terms: <= 6e-11 relative to the largest
# term, below 1e-10 (times max(1, max|F|), or N for rho).
RTOL_MD_FORCE: float = 1e-10
# Galilean boost V = (0.3, -0.17) over 50 Verlet steps (t = 0.5): the forces at r and
# r + V t agree to the phase rounding above (~1e-13 relative); the positions then
# differ by <= 50 steps * dt^2 * 1e-13 * |F| plus the rounding of r + V t (~1e-15),
# and each winding step differs by the rounding of two atan2 of O(1) rho (~1e-14);
# 50 steps: <= 1e-12. 1e-9 bounds both with 1000x headroom and stays 1e3 below the
# smallest boost phase |k . V| t (>= 0.07) asserted by the test.
ATOL_MD_GALILEAN: float = 1e-9
# Linearized dynamics (N = 32 ground state, T = 1e-10, t <= 50): the reference is
# the exact discrete Verlet solution of the Hessian modes mapped through J, so the
# only differences are (i) the second-order term of rho, -1/2 sum_j (k . dr_j)^2
# exp(i k . r0_j), relative to the first-order term ~ K |dr| sqrt(N) / 2 with
# |dr| ~ sqrt(T / lambda_min) = 1.1e-5 (lambda_min = 0.86), i.e. ~1e-4, and its
# effect on the mode frequencies (relative ~ (K |dr|)^2, negligible over t = 50),
# and (ii) roundoff (|rho| ~ 2e-4 vs N eps ~ 1e-14). Measured 1.0e-4; the plan's
# criterion 1e-3 leaves 10x headroom.
RTOL_MD_LINEAR: float = 1e-3
# Power spectrum: a Hann-windowed peak of a pure tone lies within half a bin of the
# tone; two modes closer than ~2 bins merge into one peak between them, so a peak
# must lie within 2 bins (2 pi / t_total each) of some sqrt(eig K).
MD_SPECTRUM_BINS: float = 2.0
# Peaks considered: local maxima above 1e-3 of the largest; the Hann sidelobes of
# the strongest line fall below 1e-3 (-31 dB first sidelobe, then 18 dB/octave)
# beyond ~2 bins, where they would count as (wrongly placed) peaks.
MD_SPECTRUM_PEAK_FRAC: float = 1e-3

# One winding step of the driver vs np.angle of NumPy rho at the same positions (D-060
# test, N = 16): the two rho differ by <= ATOL_MD_WAVE_PER_PARTICLE N = 1.6e-11
# (measured 3e-15), so the angle by <= 2 |d rho| / min|rho| = 2e-11 (min|rho| = 1.67);
# measured 6e-16; 1e-10 leaves 5x over the bound (the defect is an O(1) rad jump).
ATOL_MD_WIND_STEP_ORACLE: float = 1e-10
# Same comparison in the CLI D-062 test (COM-corrected rho of thermal states near the
# N = 32 ground states, where small constrained |rho| magnify d rho / |rho|): measured
# <= 2.0e-13 over 6 phases; 1e-9 leaves 5000x, while the defect it guards (raw vs
# corrected rho) shifts the first step by ~|k . R_cm| = O(1e-2..1) rad.
ATOL_MD_CLI_WIND_STEP: float = 1e-9
# Count-mode accumulator after 10 additions of p = 0.35 and 3 subtractions of 1
# (values <= 1.4, each rounding <= ulp(1.4) / 2 = 1.1e-16): <= 1.5e-15 vs the exact
# 10 p - 3 = 0.5; measured 5.6e-16; 1e-14.
ATOL_MD_RESET_ACC: float = 1e-14
# Nonzero eigenvalues of K = (2/V) Re(J^H J) vs the Hessian at the N = 32 ground state
# (Phi < 1e-20): the Hessian adds (2/V) Re(conj(rho) d^2 rho), <= 2 |rho| K^2 / V per
# wave with |rho| <= sqrt(V Phi) = 5.7e-10, i.e. <= 12 * 3.7e-10 = 4.4e-9 in total
# (Weyl), relative to lambda_min = 0.86: 5e-9 (eigh rounding eps lambda_max / lambda_min
# ~ 4e-15 is negligible); measured 1.7e-12; 1e-8 leaves 2x over the bound.
RTOL_MD_GS_EIG: float = 1e-8

# ----- C++ MD reference (tests/unit/test_md_cxx_reference.py, plan T4) -----
# Unit gate: xla Phi vs the full-precision C++ ShiftedCCPotential energy of the same
# configuration. Both are a sum of M = 50 positive terms |rho_k|^2 / V with rho_k a
# sum of N = 256 phases; summation order and libm differences give ~N eps / |rho|^2
# relative error, ~1e-12 at the sampled |rho_k|^2 ~ V T; 1e-8 is the plan's gate.
RTOL_MD_CXX_PHI: float = 1e-8
# The C++ MD log uses the 6-significant-digit stream default (D-052): a value
# m 10^e with 1 <= m < 10 is rounded to 0.5e-5 10^e, i.e. relative <= 5e-6. The
# extra 1e-3 relative slack covers the ~1e-12 xla vs C++ difference.
RTOL_CXX_LOG_6SIG: float = 5e-6 * (1.0 + 1e-3)
# Units check of the pooled C++ samples: <Phi>/(M T) and <KE>/(N d T/2) must be 1.
# A unit error is a factor >= 2 (half vs full k-space, KE without 1/2) or V/N =
# 3.9 (D-004 box); the statistical error of the pooled mean of 600 samples is
# sqrt(1/M)/sqrt(600) = 0.6 % for Phi and sqrt(2/(N d))/sqrt(600) = 0.3 % for KE,
# x3 for sample correlation, so 0.1 is > 5 sigma and far below any unit error.
MD_CXX_UNITS_TOL: float = 0.1
# ----- MD statistical validation (V1, tests/integration/test_md_equipartition.py) -----
# Power requirement of the plan: a relative bias of MD_BIAS_DETECT in <Phi>/(M T) must
# stand MD_POWER_Z standard errors from 1, i.e. SE <= 0.05 / 6 = 8.3e-3. At z = 6 a
# real 5 % bias is missed (|t| < t_crit = 3.87 for m = 8 at 511 dof) with
# probability Phi(3.87 - 6) ~ 1.7 % (AUDIT-V1 F2).
MD_POWER_Z: float = 6.0
# Effective sample size behind that power: Phi / T ~ Gamma(M, 1), so one sample of
# Phi / (M T) has variance 1/M and SE = 1 / sqrt(M n_eff); z = MD_BIAS_DETECT
# sqrt(M n_eff) >= 6 needs n_eff >= 36 / (0.05^2 M) = 600 at M = 24 (the plan's
# n_eff >= 600; asserted with the measured variance, so the two checks agree).
MD_MIN_NEFF: float = 600.0
# Negative control: the same data reported at a 10 % wrong temperature must fail the
# <Phi>/(M T) = 1 test (expected |t| ~ 0.09 / SE >= 11 at the required power).
MD_CONTROL_T_FACTOR: float = 1.1
# Velocity Verlet samples the shadow-canonical measure of the harmonic modes, biasing
# <Phi>/(M T) by (1/2M) sum lam dt^2 / (4 - lam dt^2) (5e-4 at dt = 0.02 for the
# N = 64 system, mean lam = 4.9). Comparing against exactly 1 is valid while this
# predicted bias stays below a quarter of the SE: it then shifts t by < 0.25 (and the
# family false-alarm rate from 1e-3 to < 2e-3).
MD_SHADOW_BIAS_FRAC: float = 0.25
# V3 benchmark (benchmarks/md_bench.py). Offline winding against the device rule
# (observables.winding_update in a loop): both sum <= 12 atan2 values of O(1)
# arguments, each correctly rounded (~1e-16 relative), in the same order; the jax
# and numpy atan2 may differ by 1-2 ulp, so 1e-12 relative (+1e-12 absolute for
# near-zero sums) leaves > 1e3 headroom.
RTOL_MD_BENCH_WIND: float = 1e-12
# Ratio-of-means null test (D-070): |Delta| / SE of n = 4000 matched iid lognormal
# pairs is asymptotically N(0, 1) (delta method; skew ~ 1/sqrt(n) negligible). A
# bound of 5 sigma fails a correct estimator with probability 6e-7 per example
# (< 2e-4 over the 300-example ci profile), while the mean of per-pair ratios is
# biased by ~CV^2 = 0.09, i.e. > 100 SE, so the test separates the two.
MD_BENCH_NULL_Z: float = 5.0
# Offline vs device winding (D-072): a rho component below 1e-100 gives S = |rho|^2/N
# below ~1e-200 / 4, still normal; smaller ones reach the subnormal range (< 2.2e-308)
# that XLA on CPU flushes to zero while NumPy keeps it, so S > floor = 0 differs.
# The test zeroes such components; production rho is >= ~0.03 (floor 1e-16).
MD_BENCH_TINY_RHO: float = 1e-100

# ----- MD C++ parity (V2, tests/parity/test_md_cxx_parity.py) -----
# Two-sample KS acceptance of JAX vs pooled C++ samples of Phi/(M T) and
# KE/(N d T/2) (the plan's V2 criterion); also applied to C++ seed A vs seed B.
MD_PARITY_KS_PVALUE: float = 1e-3
# Mean agreement: z = (m_jax - m_cxx) / sqrt(se_jax^2 + se_cxx^2) with both SEs from
# (nearly) independent groups (JAX lanes, 40; C++ batch means, 60 pooled / 20 per
# seed). Under the null |z| > 4 has probability 6e-5 (normal) to 1e-3 (Student t
# with 19 dof, the per-seed control), so the ~10 z comparisons of the file keep a
# family false-alarm rate <~ 5e-3; the ~10 KS tests at MD_PARITY_KS_PVALUE add
# ~1e-2 (no Bonferroni correction; all inputs are seeded, so nothing is flaky).
# Resolution (pooled): 4 sqrt(0.0057^2 + 0.0050^2) ~ 3 % in <Phi>/(M T) and
# ~ 1.6 % in <KE>/(N d T/2).
MD_PARITY_Z: float = 4.0
# Negative control: JAX run at 1.1 T against C++ must fail the KS test with p below
# this. Expected: a 10 % shift is 0.7 sd of Phi/(M T) (sd = 1/sqrt(M) = 0.14) and
# 1.6 sd of KE/(N d T/2) (sd = sqrt(2/(N d)) = 0.0625), i.e. KS distances D ~ 0.28
# and ~ 0.58; with 400 vs 300 thinned samples (sqrt(n m/(n + m)) = 13.1) the
# asymptotic p ~ 2 exp(-2 (13.1 D)^2) ~ 3e-12 and < 1e-100.
MD_PARITY_CONTROL_P: float = 1e-6
# Thinning before every KS test: consecutive C++ samples (and JAX samples of one
# lane) are correlated through the ~(1 - 1/N)^501 = 14 % of velocities that one
# Andersen call leaves untouched and through the positions; measured lag-1
# autocorrelation 0.17-0.21 (KE) and -0.02-0.21 (Phi). Keeping every 2nd sample
# leaves lag ~ 0.2^2 = 0.04, which changes the KS null distribution (effective n
# factor (1 - rho) / (1 + rho)) by < 8 %, against the 1e-3 threshold negligible.
MD_PARITY_KS_THIN: int = 2
# Batch-mean length for the C++ standard errors (one series of 200 per seed): for
# an AR(1) series with rho = 0.21 the correlation of adjacent means of B = 10
# samples is rho (1 - rho^B)^2 / (B (1 - rho^2)) = 0.022, so the 20 means per seed
# are nearly independent and the SE is underestimated by ~ 2 %.
MD_PARITY_BLOCK: int = 10
# ----- MD winding analysis and statistics (E2: batten2008_md_*.py) -----
# Least-squares slope of exactly linear W(t) = w t (+ c) on <= 200 log-spaced times
# in [1e-3, 1e4]: the centred sums carry ~R eps relative rounding (R = 200: 4.4e-14),
# amplified by t_max / sd(t) <~ 5 from centring; 1e-11 leaves > 40x headroom.
RTOL_MD_RATE_EXACT: float = 1e-11
# Windowed rates by linear interpolation at snapshot times that include t/4, t/2
# and t exactly: one subtraction and one division of O(1e3) values, ~4 eps relative;
# 1e-12 is ample.
RTOL_MD_WINDOW_EXACT: float = 1e-12
# Exact power laws msd = c t^a through fit_msd (also the H6 beta and the diagnostics
# loglog_slope, the same least-squares log-log slope): polyfit of exact log-log data
# (R <= 100 points, |log t| <= 25) returns a to ~R eps |log t| ~ 5e-13; 1e-9.
ATOL_MD_ALPHA_EXACT: float = 1e-9
# Exponent of the analytic Ornstein-Uhlenbeck MSD 2 D tau^2 (t/tau - 1 + e^-t/tau)
# fitted over t in [10 tau, 1e4 tau]: the local slope 1 + tau / t - ... decays
# from 1.11 at 10 tau to 1.0001 at 1e4 tau; the log-spaced least-squares average
# is 1.009 (computed, 120 points in [1e-2, 1e4]); 0.04 bounds it with 4x headroom,
# while the all-lag fit (ballistic t^2 included) gives 1.34, far outside.
ATOL_MD_ALPHA_OU: float = 0.04
# Exponent and D of the pooled MSD of 4000 Gaussian random walks at 60 log-spaced
# times in [1, 1e3]: the MSD at each time has relative sd sqrt(2 / 4000) = 2.2 %
# and the times are correlated; the log-log slope over 3 decades has sd 0.0035
# (measured over 20 seeds), so 0.05 is a > 10 sd bound that still rejects any
# exponent outside [0.95, 1.05]. D from the 2 D t fit is dominated by the last
# points: relative sd 1.9 % (measured over 20 seeds); 0.12 = 6 sd.
ATOL_MD_ALPHA_RW: float = 0.05
RTOL_MD_D_RW: float = 0.12
# Synthetic MD (batten2008_md_synthetic) recovered by the analysis, pooled over
# all lanes and waves of the end-to-end set (6 ground states x 3 T, 12
# constrained and ~40 unconstrained waves, 2 segments of t = 400; measured with
# seed 3: Rice ratio 0.994 constrained / 1.000 unconstrained, S/T 0.991, Phi/(MT)
# 0.991, median alpha 1.012, nu 0.999):
# - unsigned rate / Rice: the sampled total variation of the Ornstein-Uhlenbeck
#   oscillators undercounts by O(gamma dt) (0.3 % constrained, 0.5 % unconstrained
#   at dt = 0.025, measured against dt = 0.0125); the pooled statistical sd is
#   ~0.7 %; 3 % bounds bias + 3 sd.
RTOL_MD_SYN_RATE: float = 0.03
# - <S_k> / T and <Phi> / (M T): per-wave relative sd ~ sqrt(tau_S / t) ~ 9 %
#   (tau_S ~ 1 / gamma), pooled over ~200 wave series ~0.7 %; 3 % = 4 sd.
RTOL_MD_SYN_EQUIPARTITION: float = 0.03
# - median MSD exponent over the 18 lanes: lane sd 0.18 at t = 400 (window
#   [~38, 400], 24 walks per lane), median of 18 -> ~0.05; 0.15 = 3 sd (the
#   pre-registered band is 0.1; this set is far shorter than production runs).
ATOL_MD_SYN_ALPHA: float = 0.15
# H5 under Amendment A1 (D-047): with no start effect, k = 5 starts of 10 ground
# states, eta^2_H < 0.06 <=> H < 6.7, so a cell passes with P(chi2_4 < 6.7) = 0.847
# (asymptotic; measured 0.835 over the 200 seeded cells). Binomial sd over 200
# cells is 0.025; [0.77, 0.92] is about +-3 sd and excludes the plain-epsilon^2
# rate 0.39 (P(chi2_4 < 2.94) = 0.43) by > 15 sd.
MD_H5_NULL_CELLS: int = 200
MD_H5_NULL_PASS: tuple = (0.77, 0.92)
# Amendment A2: H5 part 1 is the mean of eta^2_H over the 6 harmonic cells. Under
# the null the mean has expectation ~0 and sd ~ sqrt(2 (k-1)) / (n-k) / sqrt(6) =
# 0.026, so P(mean >= 0.06) ~ 0.01 per set; P(>= 18 of 20 sets pass) > 0.999. The
# old rule (every cell below 0.06) passes only 0.85^6 = 0.37 of the sets.
MD_H5_NULL_SETS: int = 20
MD_H5_NULL_SET_MIN: int = 18

# ----- MD experiment analysis tests (AUDIT-W5 S2: test_batten2008_md*.py) -----
# Negative check that eta^2_H = (H - k + 1) / (n - k) = 0.8667 of the 3 x 3 hand
# example is not the plain epsilon^2 = H (n + 1) / (n^2 - 1) = 0.9: the two differ by
# 3.7 % relative, the computed value is exact to ~1e-15; 1e-3 sits 37x below the gap.
RTOL_MD_ETA2_DISTINCT: float = 1e-3
# H5 relative median difference of 5 starts x 10 values (base 5.0045 median, one start
# x 1.02): the grand median of the 50 pooled values is 5.006, not 5.0045, so the
# value is 0.02 x 5.0045 / 5.006 = 0.019994 (offset 3.0e-4 relative); 1e-3 = 3.3x,
# while the absolute difference (0.1) or the unscaled ratio (1.02) fail by >> 1e-3.
RTOL_MD_H5_MEDDIFF: float = 1e-3
# H5 deviation recovered from the injected synthetic set (hip2d rates x 1.15, 6
# ground states, 3 harmonic T): dev = max over cells of (med hip2d - med lowest) /
# grand median. Error sources: the 6-state medians (nu sd ~0.0035 per state, so
# the ratio of two medians has sd ~1.25 sqrt(2) 0.0035 / sqrt(6) = 0.25 %, i.e.
# ~0.003 in dev), the grand-median offset (~5e-4) and the different O(gamma dt)
# winding undercount of the faster rates (<= 0.5 % of 1.15, ~0.006): <= 0.01 at
# 3 sd. Measured 0.1514 (cells 0.1476-0.1514, seed 3); 0.03 = 3x that bound, still
# rejecting the eta^2_H value (0.40) or the rate ratio (1.15) reported as dev.
ATOL_MD_INJECTED_DEV: float = 0.03
# per_wave_scatter of the post hoc fixture (generator sd 0.2 and 0.1, 400 ground
# states, 3 harmonic T x 22 waves with |k|/K <= 0.35): sigma_w = sqrt(mean of 66
# independent sample variances with 399 dof), relative sd sqrt(2 / 399) / sqrt(66)
# / 2 = 0.44 %; measured 0.29 % and 0.13 %. 0.05 = 11 sd, so no false alarm, while
# the variance in place of the sd (0.04, 0.01) or the SE over 400 states (/ 20) fail.
RTOL_MD_SCATTER_SD: float = 0.05
# prefix_agreement max_abs of one value x perturbed by delta in [1e-12, 1e3]
# (|x| <= 73 in the _raw fixture): x + delta rounds by eps/2 (|x| + delta) and the
# difference once more, so |max_abs - delta| <= eps/2 |x| + eps delta <= 8e-15 +
# 2.2e-16 delta (measured <= 1.1e-13 at delta = 1e3, 6e-15 at 1e-12); atol 1e-13
# and rtol 1e-15 bound it with >= 4x headroom at every delta (the former atol 1e-9
# accepted any max_abs < 1e-9, so the delta = 1e-12 example checked no size).
ATOL_MD_PREFIX_DELTA: float = 1e-13
RTOL_MD_PREFIX_DELTA: float = 1e-15
# divergence_onset of rho x (1 + eps) at t = 0 (eps in [1e-15, 1e-12], rho = 1, 2):
# 1 + eps rounds to the float grid (spacing 2.2e-16) and the rest is exact (powers
# of 2), so rel = eps +- 1.1e-16 (measured 1.1e-16); 5e-16 = 4.5x and half the
# smallest eps (the former 1e-15 accepted rel = 0 at eps = 1e-15).
ATOL_MD_ONSET_REL: float = 5e-16

# ----- theory (xla_cco.theory: PHS manifold entropy and equations of state) -----
# alpha_d closed forms vs the regularized incomplete beta: both are a few ulp of O(1)
# intermediates; the cancellation near x = 2 is absolute (~1e-16), so the same
# number serves as rtol and atol with > 100x headroom.
RTOL_ALPHA_BETA: float = 1e-13
# alpha_d vs scipy quad of the two-cap lens (epsabs 1e-14, epsrel 1e-13 requested;
# the (1 - t^2)^((d-1)/2) endpoint singularity costs quad ~1 digit).
ATOL_ALPHA_QUAD: float = 1e-12
# Bessel zeros (McMahon guess + Newton) vs closed forms / scipy jn_zeros: Newton
# stops at a relative step < 1e-15, so a few ulp.
RTOL_BESSEL_ZEROS: float = 1e-14
# Radial transforms that are exact up to roundoff: the closed-form kernels vs the
# generic x^-nu J_nu(x) (x <= 3000: measured 2.5e-14), and the Gaussian pair in d = 1,
# 3 (even trapezoid integrand: spectral) and the d = 2 Fourier-Bessel inverse
# (exact for support in [0, R]); sums of 4096 O(1) terms, measured <= 7e-15.
ATOL_HANKEL_EXACT: float = 1e-13
# d = 2 forward Gaussian: after the first Euler-Maclaurin term the next one,
# (dr^4/720) F'''(0) with F''' ~ 3 pi k^2 f(0), reaches ~0.13 dr^2 = 3e-6 at
# k_max = pi/dr (dr = 1/205); measured 4.3e-6.
ATOL_HANKEL_EM2: float = 1e-5
# Step function with the half value at the jump node: trapezoid error
# ~ (dr^2/12) |d/dr (r^(d-1) Omega_d(k r))| at r = 1 <~ Omega_d(0) dr^2 (1 + k^2)/12
# (Omega_3(0) = 4 pi); measured max ratio 2.0 (d = 3) to dr^2 (1 + k^2), k <= 20.
C_STEP_TRANSFORM: float = 4.0
# PY d = 1 vs the exact hard-rod g2 and c (second order on smooth nodes):
# |error| <= C dr^2; measured C = 2.0 (c) and 0.75 (g) at eta = 0.5, the largest
# eta tested (C grows with eta: 0.008 at 0.1, 0.19 at 0.3).
C_PY_GRID_1D: float = 4.0
# Nodes r = 0 (c) and r = 2 (g) in d = 1: both factors of the OZ integrand jump
# there, and the trapezoid rule (product of half values instead of the mean of the
# one-sided products) is first order, error ~ rho dr g(1+)^2 / 4 per coinciding
# point; measured max 1.01 dr at eta = 0.5.
C_PY_COINCIDENT_NODE: float = 2.0
# PY d = 3 vs Wertheim-Thiele, c on [0.2, 1] and the contact value: the error is
# O(dr^2) and scales as a^2 (a = -c(0); gamma errors enter through rho c^2);
# measured |err| / (a^2 dr^2) = 0.30, 0.33, 0.25 at eta = 0.1, 0.3, 0.45 (worst at
# r = 0.2, the tail of the O(dr / r) spread of the r = 0 coincident node).
C_PY_GRID_3D: float = 1.0
# O(eta) limit at eta = 1e-4: (g - 1)/eta - 2^d alpha_d = c2 eta + O(dr^2) with the
# second-order coefficient c2 <= 4 at contact (d = 3: (1 + eta/2)/(1 - eta)^2 =
# 1 + 2.5 eta + 4 eta^2); measured 1.2e-4 (d=1), 2.1e-4 (d=2), 4.2e-4 (d=3).
ATOL_PY_LOW_DENSITY: float = 1e-3
# Second-order convergence: successive contact differences at dr = 1/100, 1/200,
# 1/400 have ratio 4 + O(dr^2); measured 3.997, 4.003, 3.998 (d = 1, 2, 3).
PY_CONVERGENCE_RATIO: float = 0.1
# r_max = 10 vs 20 at the same spacing (r < 7): only the outer truncation differs,
# where g - 1 ~ 1e-10 at r ~ 10 (eta = 0.3); measured 1.7e-13, 1.8e-11, 3.2e-9.
ATOL_PY_R_INDEPENDENCE: float = 1e-8
# |g - 1| for r > 15 at eta = 0.3: the oscillatory decay of h, measured 7e-11 (d=3).
ATOL_PY_TAIL: float = 1e-8
# Richardson (dr = 1/102, 1/205) contact value vs analytic (d = 1, 3) and vs a finer
# Richardson pair (d = 2) at eta <= 0.32 (the PHS range in d = 2): the remaining
# O(dr^4) term, measured <= 3.9e-8 (d = 3, eta = 0.3) and 1.2e-8 (d = 2).
ATOL_PY_CONTACT_RICHARDSON: float = 2e-7
# Tonks S(0) sum rule by the trapezoid rule on [1, 80], dx = 1e-4: kinks of g at the
# integers cost ~dx^2 lam^2 per kink (lam <= 2.3), tail |g - 1| at x = 80 is
# < 1e-12; so ~1e-7 at most; also used for |g(80) - 1|.
ATOL_TONKS_SUM_RULE: float = 1e-6
# scipy quad of smooth closed-form integrands with epsabs = epsrel = 1e-13 requested.
RTOL_QUAD_ORACLE: float = 1e-12
# Half-space lattice count M / V vs c_K: d = 1 exact up to 2 pi/(K L) = 3e-5; the
# lattice-point discrepancy of a ball is O(R^(2/3)) in d = 2 (R = K L / 2 pi = 318:
# ~3e-4 relative) and O(R^(3/2)) in d = 3 (R = 32: ~3e-3 relative).
RTOL_LATTICE_COUNT: float = 1e-2
# PHS py S(q) in d = 1 vs the exact Tonks g2 off the nodes: grid error <= 0.75 dr^2
# (C_PY_GRID_1D measurement, ~2e-5 at chi = 0.45) plus linear interpolation
# dr^2/8 max|g''| (~1e-6); measured 9.5e-6 at chi = 0.45. Also bounds S(1+) vs
# contact_value (node r = 1, plus the d = 2 Richardson error 1e-7, d = 3 a^2 dr^2).
ATOL_S_PY_1D: float = 3e-5
# |S_py - S_low| <= C chi^2: b(d)^2 times the O(eta^2) coefficient of g_PY (at
# contact 1 in d = 1, 4 b(3)^2 = 0.64 in d = 3); measured max_q diff/chi^2 = 1.02,
# 0.83, 0.64 (d = 1, 2, 3) at chi = 0.02, rising by O(chi) (1.04 at chi = 0.04).
C_S_SECOND_ORDER: float = 1.5
# Second-order scaling: max diff at 2 chi over chi is 4 (1 + O(chi)); measured
# 4.04, 4.03, 4.02 at chi = 0.01; the d = 1 r = 2 node adds O(chi dr) ~ 1 %.
SECOND_ORDER_RATIO_TOL: float = 0.5
# low_chi: g/chi^2 + a = (d/3) chi int_1^2 q^(d-1) u^3 dq + O(chi^2) with
# u = alpha/alpha(1) <= 1; measured coefficient 0.083, 0.146, 0.200 (d = 1, 2, 3).
C_G_CUBIC: float = 0.5
# py: g/chi^2 at chi = 1e-4 vs -a: the O(chi) term (PY's O(eta^2) part differs from
# the low_chi cubic, <= 0.8 chi relative = 8e-5) plus the Richardson-extrapolated
# grid error (~1e-7); measured 7.5e-5, 2.0e-5, 3.6e-5 relative (d = 1, 2, 3).
RTOL_PY_G_LIMIT: float = 2e-4
# Chebyshev interpolant (20 nodes) of g/chi^2 vs direct PY solves: after D-091 the
# only error is solver roundoff (PY tol 1e-13); measured <= 9e-14 relative.
RTOL_PROXY_DIRECT: float = 1e-11
# Central differences in chi with step 1e-4: truncation (h^2/6)|f'''| <~ 1e-7 for
# |f'''| <= 60 (py d = 3 near chi = 0.5); roundoff: quad error 1e-13 / 2e-4 = 5e-10
# (low_chi), polynomial evaluation ~1e-15 / 1e-4 (py).
ATOL_FD_CHI: float = 1e-6
# EOS vs its closed forms (same terms, different association, e.g. ln(2 pi T) -
# ln(2 pi n) vs ln(T/n)): a few ulp of the largest term, which never exceeds ~100x
# the result for the inputs used (n, T <= 3).
RTOL_EOS_FORMULA: float = 1e-12
# Central difference of p in n with step 1e-4 n, in units of (n + T): truncation
# (h^2/6)|p'''| with p''' ~ 2 c_K T / n^3 + T c_K chi^3 h'''/n^3 -> <~ 1e-8; roundoff
# eps |p| / h ~ 1e-16 n^2 / (1e-4 n) = 1e-12 n.
ATOL_FD_PRESSURE: float = 1e-7
# p - n^2/2 at T = 1e-12: T (c_K |ln 2 pi T| + n + c_K |ln 2 pi n| + c_K (1 + |h|))
# <~ 1e-12 (0.04 * 26 + 3 + 0.1) ~ 5e-12 for n <= 3, d = 2.
ATOL_T0_PRESSURE: float = 1e-10
# Quoted literals: half a unit in the last quoted decimal (the value is only known
# to that rounding). 4 decimals: the task's -d chi^2 h' estimates (0.0029, ...).
ATOL_QUOTED_4DP: float = 5e-5
# b(2) quoted as 0.63938 (5 decimals; true 0.6393826).
ATOL_QUOTED_B2: float = 5e-6
# a_2 quoted as 0.3119501 (7 decimals; mpmath 0.3119500998, audit of PR #20).
ATOL_QUOTED_A2: float = 5e-8
# z_fixed_chi rpa at T = 1e-12 vs harmonic: (M/N) T/(n + T) <= 1.5e-12 relative to
# Z >= 1, plus a few ulp.
RTOL_Z_COLD: float = 1e-11
# b(d) vs 1/(2^d alpha_d(1)) with alpha_d(1) from the lens quadrature: abs error of
# the quadrature <= ATOL_ALPHA_QUAD = 1e-12 divided by alpha_d(1) >= 0.117 (d <= 8).
RTOL_B_QUAD: float = 1e-10
# d = 2 PY contact vs the auditor's independent real-space solver (Richardson over
# dr = 0.02, 0.01, 0.005), quoted with +-3e-8; our (dr = 1/102, 1/205) Richardson
# residual is ~1e-8 (finer-pair test); measured diffs 7e-10, 5.5e-9, 2.0e-8.
ATOL_PY2D_CONTACT_EXTERNAL: float = 5e-8
# py g(chi), d = 2, vs the auditor's solver at dr = 0.01 / 0.005 (not extrapolated):
# that oracle's own O(dr^2) error is ~1e-7 relative; measured 1.4e-7, 7e-8, 1.1e-7.
RTOL_PY_G_EXTERNAL: float = 3e-7
# py -d chi^2 h', d = 2, vs the auditor's 5-point differences (quoted to 7 decimals,
# +-5e-8; two FD steps agreed to all digits): measured diffs 3.0e-8, 3.2e-8, 2.2e-8.
ATOL_PY_TCOEF_EXTERNAL: float = 1e-7

# ----- soft-core repulsion (xla_cco.softcore) -----
# Soft-core energy vs the image-enumeration oracle: both add the same <= N^2 / 2
# non-negative pair terms (no cancellation) in different orders, each term
# rounded by a few eps; the relative error is <= ~N eps ~ 1e-14 for N <= 125.
RTOL_SOFTCORE_E: float = 1e-12
# Absolute floor of the energy check, per unit of epsilon: a pair at r within
# a few ulp of sigma has u ~ epsilon eps^2, and an empty sum is exactly 0.
ATOL_SOFTCORE_E_PER_EPS: float = 1e-12
# Gradient components: a row adds <= N pair forces of size <= 2 epsilon / sigma,
# which cancel; the checks use atol = RTOL_SOFTCORE_F * N (2 epsilon / sigma)
# max(1, max|B|), the roundoff ~N eps of that scale with 1e3x headroom for the
# products with B^T and the sheared cells.
RTOL_SOFTCORE_F: float = 1e-12
# Closed-form Hessian vs jax.hessian of __call__ (atol relative to max|H|): the
# same blocks in another order, plus 1 / r factors of pairs at r ~ 1e-2 sigma at
# worst in the tests; ~1e3 eps.
RTOL_SOFTCORE_HESS: float = 1e-11
# Ground state Phi < 1e-20 bounds each stealthy term: S(k) = |rho_k|^2 / N <
# 1e-20 V / (N w_k) = 1e-20 / w_k at density 1 (w_k = 1 for the step); the
# NumPy rho carries ~sqrt(N) eps ~ 1e-15 error, i.e. < 1e-24 on S. 1e-19 leaves
# 10x for weights >= 0.1 and roundoff.
ATOL_SOFTCORE_GROUND_S: float = 1e-19
# The soft-core part of Phi < 1e-20 bounds every overlap: eps_0 (1 - r/sigma)^2
# < 1e-20 gives 1 - r/sigma < 1e-11 at eps_0 = 100 (3e-11 at eps_0 = 10);
# the oracle's distance rounds by ~1e-16. Ground states have r >= sigma (1 - this).
RTOL_SOFTCORE_GROUND_R: float = 1e-10
# Coincident-pair band (D-163, D-172): the package treats a pair as coincident
# (zero force) when r^2 is exactly 0.0: r below ~1.5e-154 where subnormals are
# flushed (XLA CPU), below ~2.2e-162 where they are kept (XLA GPU; between the
# two the force uses r from a subnormal r^2, a few digits only); the NumPy
# oracle keeps subnormals. Above ~1.5e-154 r^2 is a normal float everywhere.
# Rows with an oracle distance in (0, this) are compared on energy only; 1e-150
# covers both platforms' edges with four decades to spare.
R_SOFTCORE_COINCIDENT: float = 1e-150
# The same soft-core pair terms summed in another order (row blocks, vmapped
# lanes, the terms of a SumEnergy): ~N eps relative, N <= 64 here; energies
# relative, gradients and Hessians relative to their largest entry.
RTOL_SOFTCORE_REORDER: float = 1e-13
# Integer shifts of up to 5 cells round each fractional coordinate by ~5 eps;
# a pair force (2 eps_0 / sigma)(1 - r/sigma) v / r turns by ~5 eps L / r, r >=
# ~1e-3 L here: gradients relative to their largest entry.
RTOL_SOFTCORE_SHIFT: float = 1e-11

# One pair term u = eps (1 - r / sigma)^2 against the oracle: 1 - r / sigma
# cancels near sigma, and XLA's r * (1 / sigma) differs from r / sigma by
# <= 4 u (u = 2^-53), so |du| <= 2 eps 4 u = 8.9e-16 eps; per unit epsilon.
ATOL_SOFTCORE_PAIR_PER_EPS: float = 2e-15
# Rounding of a sum of soft-core pair forces (D-173), relative to the sum of the
# force magnitudes acting on the particle (oracle ``cone_neighbours``), not to
# the net force, which may cancel to ~0: <= ~16 terms of a few ulp each.
RTOL_SOFTCORE_FSUM: float = 1e-13
# Central difference of the soft-core gradient (D-180). The step moves every
# pair vector by at most FD_SOFTCORE_STEP_REL min(r_min, min |r - sigma|), so
# no pair crosses the kink and r changes by <= 0.1 %; examples where that
# move is below FD_SOFTCORE_STEP_OVER_ROUND times the coordinate rounding
# are rejected (the difference would be noise). FD_SOFTCORE_THIRD bounds
# |d^3/dt^3 (v + t w)/|v + t w|| r^3 / |w|^3: 3 at t = 0 (sup over w, checked
# numerically), 4 covers the segment.
FD_SOFTCORE_STEP_REL: float = 1e-3
FD_SOFTCORE_STEP_OVER_ROUND: float = 1e3
FD_SOFTCORE_THIRD: float = 4.0
# Pairs within (1 +- BAND_SOFTCORE_CONTACT) sigma of contact may be inside
# sigma for the package and outside for the oracle, or the reverse (r rounds
# differently, D-182); exactness claims are kept away from that band.
BAND_SOFTCORE_CONTACT: float = 1e-12
# Force of such a pair, per unit (2 eps / sigma) max |B_a|: when the programs
# disagree, 1 - r / sigma is a few ulp (<= 4 u); two such terms, margin 2.
ULP_SOFTCORE_CONTACT: float = 16.0 * 2.0**-53
# Coordinate rounding of a transformed configuration (D-174): fl(x + c) moves
# x + c by <= 2^-53 |x + c|; a pair difference of two such coordinates moves by
# <= (2 M + 1) 2^-53 <= 2^-52 (M + 1), M = max |coordinate|. Times 4 for margin
# (a few ulp): delta_frac = DELTA_SOFTCORE_COORD (M + 1) per fractional axis.
DELTA_SOFTCORE_COORD: float = 8.0 * 2.0**-53
# Transformation tests reject examples whose derived rounding bound exceeds
# this fraction of the force scale (2 eps / sigma) max |B_a| (D-174).
REJECT_SOFTCORE_TRANSFORM: float = 1e-6
# Two separately compiled programs that do the same arithmetic (D-172): on
# backends other than CPU, fusion, FMA contraction and the order of atomic
# scatter-adds may differ between them (or between runs), by a few ulp of
# each summed term; relative, and relative to the largest entry. ~4.5 ulp.
# Not a bound: the a-priori bound (n - 1) u sum |t| grows with the number of
# summed terms, so scale it (or use RTOL_SOFTCORE_REORDER) if the test grows.
RTOL_SOFTCORE_ULP: float = 1e-15
