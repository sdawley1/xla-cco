# Defects log

Every defect gets an entry here and a `test_regression_D###_<slug>`.
Upstream (C++ reference at `/home/sd2402/ccoptimization/cco/`) defects are
`wontfix-upstream`: the reference is read-only; we document and, where
needed for parity, reproduce the behaviour.

Statuses:
- `open`: found and logged, not yet fixed.
- `fixed`: fixed in this repository; the entry names the regression test
  that failed before the fix.
- `wontfix-upstream`: a defect of the read-only C++ reference; documented
  and, where parity needs it, reproduced.
- `documented`: a deliberate, accepted deviation from the plan, not a bug.
  Nothing is fixed, so there is no `test_regression_` test; the entry names
  the existing tests that pin the chosen behaviour.

| ID | Status | Location | Summary |
|----|--------|----------|---------|
| D-001 | wontfix-upstream | `RepulsiveCCPotential.h:103-118` | Soft-core `AllForce` double-counts the CC force. |
| D-002 | wontfix-upstream | `main.cpp:119-136` | Tolerance parsed with `std::stof`; `1e-20` becomes the float32 value 9.99999968e-21. Parity runs use `float(np.float32(1e-20))`. |
| D-003 | wontfix-upstream | `StructureOptimization.cpp:724` | `MaxStep -= 2` on a `size_t` underflows for odd budgets. The port is immune: the budget is `max_evals // 2` iterations. Regression: `test_regression_D003_odd_budget_no_underflow`. |
| D-004 | wontfix-upstream | `main.cpp:171` | Random-mode box is built from the stale default `num = 1000`. |
| D-005 | wontfix-upstream | `StructureOptimization.cpp:841` | NLopt L-BFGS stopval is `-MaxEnergy` with no ftol/xtol, so it runs to maxeval or roundoff. |
| D-006 | fixed | `kvectors.py` (`unit_ball_volume`) | `unit_ball_volume` not bit-equal to the C++ hard-coded constants (d <= 4); k window 1 ulp off. |
| D-007 | fixed | `tests/conftest.py` | Hypothesis wall-clock deadline flakes on loaded nodes. |
| D-008 | fixed | `tests/property/test_energy_props.py` | Central-difference gradient test tolerance blind to energy magnitude and phase rounding. |
| D-009 | fixed | `io/tables.py` (`write_function_table`) | Rejected NaN, which C++ `WriteFunction` writes. |
| D-010 | fixed | `energy.py` (`StealthyEnergy`) | Undersized `n_max` and non-integer `n_vectors` failed silently on the table path. |
| D-011 | fixed | `tests/property/test_energy_props.py` | Gradient-sum test tolerance blind to pre-cancellation magnitude. |
| D-012 | fixed | `minimize/descent.py` (`_status`) | Exactly zero gradient: the C++ 0/0 accept test accepts forever; with `grow = 2` the step overflows and positions become NaN. |
| D-013 | fixed | `analysis/transport.py` (`torus_sq_cost`) | Fixed 3^d image scan is not exact for unreduced (strongly sheared) cells, though documented as exact for sheared cells. |
| D-014 | fixed | `experiments/scripts/analyze_wasserstein.py` (`certified`) | Converged Sinkhorn plans with a colliding rounding were trusted; their greedy-repaired matching is often suboptimal. |
| D-015 | fixed | `cli/relax.py` (`load_input`) | The CLI rejected its own output packs (basis scaled by N^(1/d)) as input. |
| D-016 | fixed | `_device.py` (`classify_failure`) | GPU guard blamed `--gres=gpu` when `JAX_PLATFORMS=cpu` hid the GPU, and its fix hint synced CUDA JAX into the CPU env. |
| D-017 | fixed | `tests/property/test_energy_tables_props.py` | Table-path gradient tolerance blind to pre-cancellation magnitude (sibling of D-011). |
| D-018 | fixed | `experiments/scripts/batten2008_mp_plot.py` (`stats`, `ks_eff`) | Coupling statistics asserted a positive spectrum; HIP starts have round-off zero modes in C and Var λ > c. |
| D-019 | fixed | `experiments/scripts/batten2008_mp_shoulder_plot.py` (`min_density`) | Dip window empty for the narrow saturated-RSA spectrum at χ = 0.1; asserted instead of giving NaN. |
| D-020 | fixed | `tests/property/test_md_props.py` | MD reversibility property tolerance blind to \|r\|. |
| D-040 | fixed | `dynamics/checkpoint.py` (`load_state`) | Corrupt MD checkpoint escaped as BadZipFile instead of a ValueError. |
| D-041 | fixed | `cli/md.py` (`main`) | MD CLI usage errors exited 2 instead of 1. |
| D-042 | fixed | `cli/md.py` (`start_state`) | A crash in phase 0 discarded its in-phase progress. |
| D-043 | fixed | `cli/md.py` (`fingerprint`) | Resume fingerprint missed k_chunk and the input content. |
| D-044 | fixed | `cli/md.py` (`run_phases`) | Equilibration gate averaged over the transient and was never acted on. |
| D-045 | fixed | `cli/md.py` (`record_schedule`) | Default 200 snapshots deduplicated to 184. |
| D-046 | fixed | `cli/md.py` (`_run_phase`) | Stale in-phase checkpoint left at the path handed to simulate. |
| D-047 | fixed | `experiments/md_winding/HYPOTHESES.md` (H5) | Kruskal-Wallis eps^2 < 0.06 failed under the null more often than not (E[eps^2] = 0.082 for 5 x 10); Amendment A1 uses eta^2_H. |
| D-050 | wontfix-upstream | `MD_System.cpp:199-250` | Andersen count mode fires on step 1 and float accumulation of p = 0.01 shifts the schedule: 501 resets per 50000-step call, not 500. |
| D-051 | wontfix-upstream | `MD_System.cpp:19-30, 128-136` | The MD system starts with zero acceleration, so the first Verlet half-kick after construction omits the force. |
| D-052 | wontfix-upstream | `main.cpp:864-877` | MD sample log prints energy, KE, dt and pressure with the 6-significant-digit stream default. |
| D-053 | fixed | `tools/cpp_reference/md_reference.py` (`shell_table`) | Shells grouped with exact float equality, so an ulp split of one shell put K inside it. |
| D-060 | fixed | `dynamics/run.py` (`begin_segment`) | Frozen `begin_segment` cannot recompute rho_prev (no waves); a scheme switch mixed COM-corrected and raw rho in the first winding step. |
| D-061 | fixed | `tests/integration/test_md_cli.py` (end to end) | The real-driver end-to-end test ran NVE from random (non-ground) states, which the drift guard correctly aborts. |
| D-062 | fixed | `cli/md.py` (`_run_phase`) | Andersen phases after an NVE segment started without begin_segment: their first winding step compared raw with COM-corrected rho. |
| D-070 | fixed | `benchmarks/md_bench.py` (`_bin_stats`) | V3 winding criterion (c) used the mean of per-wave ratios, biased by ~CV^2 for decorrelated waves; no dt passed at chi = 0.4. |
| D-071 | fixed | `benchmarks/md_bench.py` (`round_up_125`) | log10 rounding put x just below 10^k in the next decade (assertion error). |
| D-072 | fixed | `tests/unit/test_md_bench.py` (offline vs device winding) | Flaky high-tier test: subnormal S = rho^2/N counted by NumPy, flushed to 0 by XLA on CPU. |
| D-080 | documented | `tests/integration/test_md_equipartition.py` (V1) | Plan deviations of V1: lane-level t statistics instead of Flyvbjerg-Petersen blocking, and the Andersen KE target d N T / 2 (not d (N - 1) T / 2). |
| D-081 | documented | `tests/parity/test_md_cxx_parity.py` (V2) | Plan deviations of V2: the full JAX replica runs offline (SLURM CPU array) and the test reads its committed output; the C++ Andersen schedule is reproduced through `reset_acc`, D-051 is not replicated. |
| D-082 | fixed | `dynamics/run.py` (`begin_segment`) | begin_segment reset lanes already stopped (STATUS_DRIFT): their max_drift, sums and winding were zeroed, so the CLI reported 0 drift and 0 winding for a drifted lane. |
| D-083 | fixed | `dynamics/run.py` (`init_state`, `simulate`) | The constrained waves were never checked against the energy's n_vectors; mismatched waves silently used padding rows (n = 0, rho = N) as constrained densities. |
| D-084 | fixed | `dynamics/run.py` (`_step`) | Drift limit drift_tol * dof T / 2 is inf * 0 = NaN at T = 0 with drift_tol = inf, so every "verlet" lane aborted at step 1. |
| D-085 | fixed | `cli/relax.py` (`select_device`) | `--device cpu` failed once a GPU backend was initialized in the same process: `jax_platforms` is ignored after init and `jax.devices()[0]` stayed the GPU (76 in-process CLI test failures on the GPU suite). |
| D-086 | fixed | `tests/unit/test_energy.py` (`test_value_grad_density_bitwise_trig`) | Bitwise equality of separately compiled programs is a CPU property; on the GPU the jitted variants differ by ~1 ulp. |
| D-087 | fixed | `tests/property/test_energy_props.py` (D-011 regression) | The D-011 demonstration (the old tolerance fails on the pinned input) depends on CPU rounding; on the GPU the old tolerance passes. |
| D-088 | fixed | `batten2008_md_analysis.py` (`_trace_spectra`) | E1b power spectrum mixed the thermostatted phases into the NVE spectrum (table row added with D-089; section below). |
| D-089 | fixed | `batten2008_md_analysis.py` (`__main__`, `output_path`) | A shared `--out-dir` wrote every start's `md_analysis_chi<tag>.npz` to the same file, so the starts overwrote one another silently. |
| D-090 | fixed | `experiments/README.md` (E2 step-by-step command); `batten2008_md_analysis.py` (`output_name`) | The README glob `md_*chi*.npz` also matched an analysis output (`md_analysis_chi1-10.npz`), which `load_md` then rejected with a missing-arrays error that aborted the loop. |
| D-091 | fixed | `theory/hardsphere.py` (`solve_py`) | PY cache key rounds eta to 12 decimal places, a relative perturbation up to ~1e-9 at small eta that shows up as noise in g(chi)/chi^2 and its derivatives. |
| D-092 | fixed | `theory/geometry.py` (`_intersection_fraction_beta`) | alpha_d via I_{1 - x^2/4}((d+1)/2, 1/2) loses absolute accuracy ~eps/x at small x (1 - x^2/4 rounds); used in production for d >= 4. |
| D-093 | fixed | `theory/eos.py` (`compressibility_fixed_k`) | Where dp/dn <= 0 (gaussian level, d = 3, chi > 1/3, high T) n T kappa_T came back as round-off-sized +-1e16 or negative values with no signal; the docstring promised inf. |
| D-094 | fixed | `theory/eos.py` (`_fixed_k_inputs`), `theory/phs.py` (`c_k`) | Underflow of chi or c_K, or overflow of c_K or of the pressure (n^2/2), raised AssertionError (unchecked under python -O) instead of ValueError. |
| D-095 | fixed | `experiments/scripts/chi_star_theory.py` (`Grid.h_of`, `solve_maxent`) | Inverse radial transform of D(q) = S - 1 beyond K used the prefactor (2 pi)^(-d/2) instead of (2 pi)^(d/2), suppressing the self-consistent feedback by (2 pi)^d. (IDs D-088..D-094 are used on other branches.) |
| D-096 | open | `dynamics/thermal.py` (`harmonic_sample`), `cli/md.py` (`init_lanes`) | Lane start-up diagonalizes the dense dN x dN Hessian on the host once per lane; at N = 8000, d = 3 (24000 x 24000, one per lane) this is impractical, and the CLI has no option to skip it. |
| D-097 | fixed | `experiments/scripts/md_eos_plot.py` (`edge_estimate`, `pressure_md`) | The MD pressure pools the insertion average over all tracked waves in K < k < 1.05 K (1.03 K in 3D) instead of taking the limit k -> K+; at chi >= 0.42 in 2D the edge cost varies by up to 0.2 across that band, so sigma from the MD pressure is biased upward by about 0.05-0.15. |
| D-098 | mitigated | `experiments/slurm/md_eos_gpu*.slurm`, `experiments/scripts/md_eos_analysis.py` | The <Phi>/(M T) gate does not detect lanes that have not relaxed along the ground-state manifold: every T = 1e-6 lane, and the T = 1e-4 lanes at chi = 0.48 in 2D, still drift in the edge structure factor over the production phase, so their pressures are not equilibrium values. |
| D-099 | open | `experiments/scripts/md_eos_plot.py` (`c_md`) | S(k -> 0) is extrapolated with a line in (k/K)^2 over k < 0.6 K, but in 2D the correction to S(k) inside the constrained region is close to linear in k at small k, so C from the compressibility route is biased toward zero by up to 1 at chi = 0.35-0.45. |
| D-100 | open | `experiments/scripts/md_eos_mixed.py` (`--small` default, `figure_low_t`) | The small-size reference is the 2D N = 128 table in any dimension, so `--set d3_N8000` evaluates a d = 2 table with d = 3; the N = 128 curve of the d = 3 figure is meaningless. d = 2 figures are unaffected. |
| D-101 | open | `experiments/scripts/md_eos_curvature.py` (`resampled_terms`) | The error band is resampled from a two-table model while the curve uses four tables, so the band omits the errors of the side tables and of the centred temperature term. The central curve is unaffected. |
| D-102 | fixed | `experiments/scripts/md_eos_kink_fit.py` (`c_of_q`) | The long-wave C_q averaged 1 / S wave by wave and was too large by about 1 / (n T) for a wave with n independent samples; in d = 1 (N = 10000) c_low was 0.25 / T. S is now averaged over a bin before inversion. |
| D-103 | open | `experiments/scripts/md_eos_kink_fit.py` (`fit_kink`) or the tolerance of its test | `test_fit_recovers_a_sharp_kink` fails for one drawn case: fitted jump -147.3 against -100, outside the 35 % tolerance. |
| D-104 | fixed | `experiments/scripts/md_eos_kink_fit.py` (`c_of_q`) | One run with fewer than 13 small-q waves, or with waves on too few shells, aborted a whole gather (no d = 4 maps); c0 is now (nan, nan) for such a run. No wrong numbers. |
| D-105 | fixed | `experiments/scripts/md_eos_thermo.py` (`edge_cost`) | `LinAlgError` when the tracked waves above K share one wavenumber (d = 4, N = 4096, chi = 0.0325); sigma is now nan when the waves span no range of q. No wrong numbers. |
| D-106 | fixed | `experiments/scripts/md_eos_closure.py` (`bare_bridge_integral`) | In d = 1 the integral inside K returned (1 - q/2)^2 instead of (3 - 2q)/4 for q < 1. No stored result is affected: the branch had only been called with q >= 1. |
| D-107 | fixed | `experiments/scripts/md_eos_bridge_extract.py` (`load`), `md_eos_sk_profile.py` (`gather_grid`) | The grid readers took the fractional positions `s_last` for absolute ones (S just outside K of order N). The affected outputs were used in no figure and were rerun. |
| D-108 | open | preparation of `experiments/trajectories/md_grid/d1_N10000` | The d = 1 grid runs place K on a lattice wave, and rounding decides whether that wave is constrained: 63 of the 353 runs leave it out, so their chi is 1/N below the value in the file name (the stored chi is right). |
| D-109 | open | `experiments/scripts/md_eos_pseudogap_states.py` (`__main__`) | The output is named by the grandparent directory, which two sets can share; the second run with a given tag is skipped without a message. No stored result is affected. |
| D-110 | open | `experiments/scripts/dsweep_peak_analysis.py` (`smoother`, `peak_of`) | The edge value S(K+) of the local-quadratic fit is negative when a narrow peak lies within the kernel width of K (d = 1, chi >= 0.46: -10.57 against a shell average of 11.6). Peak positions are not affected. |
| D-111 | fixed | `experiments/scripts/md_ground_analysis.py` (`local_fit`) | `LinAlgError` on a window whose rows share too few values of chi; a window is now fitted only with degree + 2 rows and degree + 1 distinct abscissae. No stored result was affected. |
| D-112 | fixed | `experiments/scripts/md_wave_parity.py` (`load_states`) | `load_states` assumed one temperature per run file and raised on the grid files that hold a ladder of temperatures; it now returns the temperature of every finished lane. |
| D-113 | open | `experiments/scripts/md_eos_maps.py` (`c_low`), `md_eos_mixed_plot.py`, `md_eos_phase_tn_plot.py` (`--route longwave`) | The "long-wave" C is an average over q < 0.3 K, not the limit q -> 0; for chi > 1/3 in d = 2 it understates the magnitude of the negative (dp/dn)_T - v_0 n by up to 0.8. The pressure route is not affected. |
| D-114 | fixed | `experiments/scripts/md_eos_identity.py` (`edge_parts`) | `LinAlgError` on a run whose edge waves share one shell (one of the 408 files of d = 4) stopped the whole reduction; the weighted mean over the bands is now returned there. |
| D-115 | mitigated | `md_ground_summary_d1.npz` (`gs_edge`), read by `md_pressure_temperature.ground_cost` | In d = 1 the ground-state S(K+) behind the general treatment disagrees with the MD cost of the edge wave at chi <= 0.12 (5.62 +- 0.37 at chi = 0.100, where the MD pressure follows ln S(K+) = 0). The states were quenched again from MD at k_B T = 1e-3 v_0 n; the cause is not established. |
| D-116 | fixed | `experiments/scripts/md_eos_h_features_plot.py` (`features`) | The lobes of h began at the first zero of the raw curve, not of the smoothed one, which gave spurious decay lengths near 20 at chi < 0.25 in the first md_eos_h_features_d2.png. |
| D-117 | fixed | `experiments/slurm/md_grid_xla_gpu.slurm` | The grid MD script requested `--gres=gpu:1` with no constraint, so tasks could land on a shared slice of an A100 (3g.40gb) and run about 1.8 times slower; with a time limit sized on a whole GPU, 10 of 23 finished d = 3 tasks of the excess-decay-rate campaign timed out (they resume from their checkpoints). |
| D-118 | fixed | `experiments/scripts/md_eos_maps.py` (`isochore_rows`), `md_eos_phase_lines.py` (`isochores`, `on_isochores`) | At a temperature with several runs within CHI_TOL of an isochore the surfaces kept the first row (a neighbour at lower chi in 3 cases, and one of several independent runs of the state point in 65) and the density-maximum lines dropped the temperature; the isochore now takes its own runs, pooled. |
| D-119 | fixed | `experiments/scripts/md_eos_core_onset.py` (`series_zero`) | The lowest positive root of the series for g_2(0) was selected with an absolute tolerance of 1e-9 on the imaginary part, so that a double root, which the eigenvalue solver returns as a pair with imaginary parts near 1e-8, was reported as no root (nan). No stored number is affected: none of the tabulated series has a double root. |
| D-120 | fixed | `experiments/scripts/md_eos_core_onset_loops.py` (`orders`) | The two-loop bridge function enters the recursion by linear interpolation of 41 Monte Carlo points spaced by 0.025, and the three-loop one as bin means of width 0.025; neither the interpolation error nor the noise of the points is in the quoted precision. c_3 moves from -0.0050 to -0.0024(2) in d = 2 and from -2.8871 to -2.8850(10) in d = 3; c_4 and the zeros of g_2(0) move by less than their errors. The recursion now takes both tables in bins of 0.005, and the stored summaries, figures and report tables are rebuilt. |
| D-121 | fixed | `experiments/scripts/md_eos_core_onset_loops.py` (`pade_root`) | The lowest positive root of the numerator of a Pade approximant was reported as its zero even when a pole of the approximant sits at the same place and cancels it (d = 1 series through fifth order, [4/1]: 0.034). No stored number is affected. |
| D-122 | fixed | `minimize/sequential.py` (`sequential_relax`), `cli/sequential.py` | The check that starts at `m_start > 0` are ground states compared the re-evaluated energy with the tolerance the minimiser had stopped at. Stored ground states sit just below it (up to 0.995 tol) and re-evaluation moves Phi by rounding (4.4e-5 relative), so a segmented or resumed run could be refused permanently. The check now allows `START_SLACK = 10` times the tolerance; the criterion for advancing is unchanged. Found before any production run. |
| D-123 | fixed | `minimize/sequential.py` (`_check_settings`) | A negative seed, a non-finite or non-positive kick, a kick growth below 1 and a bad retry count passed validation and the run died at its first retry, after callers had saved earlier steps. They now raise before the first energy is built. |
| D-124 | fixed | `cli/sequential.py`, `io/trajstore.py` (`TrajectoryWriter`) | The restart state of `xla_cco.cli.sequential` claimed path frames that were still in the write buffer, and a resumed run rewrote the saved frames from memory; a kill then left frame files shorter than the state claimed and `--resume` refused. The writer gained `flush()` and `keep_frames`; the state is written after a flush and a resumed run continues the frame file in place. Found before any production run. |
| D-125 | fixed | `experiments/scripts/sequential_groundstates.py` | A resumed run accepted any state file in its folder: two jobs that split the Poisson starts with `--first` continued each other's members and wrote ensembles under the wrong member labels. The run's identity is now stored and compared, and file names carry the range of starts. Found before any production run. |
| D-126 | fixed | `io/trajstore.py` (`TrajectoryWriter.close`) | `close` validated its arguments before closing the frame file, so a rejected call leaked the open handle (ResourceWarning; `test_writer_rejects_bad_input` failed under `-W error`). |
| D-127 | fixed | `cli/sequential.py` (`run`) | A run of `xla_cco.cli.sequential` refused by the ground-state check of its starts (`--m-start`, `--chi-start`) had already opened its path files, which truncated the frame file of an earlier run under the same prefix and leaked the handle. The starts are now checked before any file is opened. Found before any production run. |
| D-128 | fixed | `cli/sequential.py`, `experiments/scripts/sequential_groundstates.py`, `experiments/scripts/sequential_compare_plot.py` | The target of a sequential run counted the wavevectors with \|k\| < K(chi), as every direct quench does, but a checkpoint at chi took the largest shell end with `chi_from_count <= chi`, which holds fewer constraints (N = 400, d = 2: 158 against 162 at chi = 0.20); the comparison script did not check the counts. One function, `count_at_chi`, now maps chi to a count for targets and checkpoints, and the comparison refuses files of different counts. Found before any production run. |
| D-129 | fixed | `cli/sequential.py` (`run`) | A fresh run over a prefix that already held a run left the earlier run's `S_Success`, checkpoint and path files in place where it did not rewrite them, so a stale Success pack could pass for the new result. A fresh run over an existing state or log is now refused. Found before any production run. |
| D-130 | fixed | `tests/property/test_constraints_props.py` | The property test of `count_at_chi` drew a fraction of chi from (0, 1], so under the CI profile (300 derandomized examples) `frac * chi` underflowed to 0.0 and the correct refusal of chi = 0 failed the test. Test defect only; the library is unchanged. |
| D-131 | fixed | `experiments/scripts/md_eos_overview_film.py` | `trail` put a curve behind the marker only if `x <= at`; a marker at a turning point computed with a rounding error just short of the end made the curves at the end (within `CHI_TOL`) count as ahead of it, with opacity 0 instead of full. Found by the mirror property test; the rendered loop is unaffected, since its markers sit at the curves' own chi. |
| D-132 | open | `experiments/scripts/md_eos_kappa_t.py`, `md_eos_maps.thermo` | In d = 2 the pressure-route stiffness 1 + C_p tau of the fitted surfaces and the measured long-wave 1 + C tau = k_B T / (v_0 n S(0)) disagree above chi_c: at chi = 0.38, tau = 0.03 they give 0.952 and 0.979 +/- 0.0006. The kappa_T curves drawn so far used the pressure route; panel (a) of `kappa_inv_t_shu_lj_hd_d2.png` now uses the long-wave route. |

## D-006 — `unit_ball_volume` is not bit-equal to the C++ hard-coded constants
- **Found:** 2026-11-05, by the T4 auditor's preview parity
- **Status:** fixed
- **Where:** src/xla_cco/kvectors.py (`unit_ball_volume`, hence `k_outer_from_ka`)
- **Symptom:** for d=1 at chi 0.25 and 0.45, `k_outer_from_ka` differs from the C++ `k_outer_hex` by 1 ulp (...d18 vs ...d19)
- **Repro:** `k_outer_from_ka(0.03926990816987242, 0.05, 1).hex()` gives `0x1.921fb54442d18p+0`, C++ gives `0x1.921fb54442d19p+0`
- **Impact:** the recomputed k window can sit 1 ulp off the C++ one; parity tests replay the stored hex window, so no stored result is affected
- **Regression test:** tests/unit/test_kvectors.py::test_regression_D006_k_outer_matches_cpp_bitwise (removed with the C++ parity suite) (and tests/property/test_kvectors_props.py::test_unit_ball_volume_closed_form_and_cpp_constants)
- **Fix:** `HyperSphere_C` (etc.cpp:23-37) returns constants for d<=4 (2, pi, 4.1887902047863909846, 4.9348022005446793094); `unit_ball_volume` now uses the same constants; the closed-form d=3 volume differs from the C++ literal by 1 ulp (0x1.0c152382d7365p+2 vs 0x1.0c152382d7366p+2), so the literal is needed for bit-exactness even though k2 happened to be unaffected for the goldens; d>=5 uses `pi^(d/2)/Gamma(d/2+1)` (`math.gamma` vs `gsl_sf_gamma` may differ by an ulp; untested, no goldens)

## D-007 — Hypothesis wall-clock deadline flakes on loaded nodes
- **Found:** 2026-11-05, while integrating T6 (CI)
- **Status:** fixed
- **Where:** tests/conftest.py (`dev` and `ci` Hypothesis profiles)
- **Symptom:** property tests intermittently fail with `DeadlineExceeded` although the code is correct
- **Repro:** tests/property/test_configpack_props.py::test_wrong_length_names_raise hit DeadlineExceeded at 332 ms against the 200 ms default deadline on the Della login node; it passed on re-run
- **Impact:** spurious red runs locally and in CI; no effect on computed results
- **Regression test:** tests/unit/test_conftest_profiles.py::test_regression_D007_profiles_have_no_deadline
- **Fix:** `deadline=None` set in the dev, ci and thorough profiles in tests/conftest.py (example counts unchanged)

## D-008 — Central-difference gradient test has an energy-blind tolerance
- **Found:** 2026-11-05, by the controller on main (dev profile, non-derandomized)
- **Status:** fixed
- **Where:** tests/property/test_energy_props.py::test_gradient_matches_central_difference (tolerance `ATOL_FD * max(1, |fd|max)`)
- **Symptom:** property test fails with ACTUAL 1.13e-13 vs DESIRED (FD) 1.36e-6 against atol 1e-6, although the analytic gradient is correct
- **Repro:** 16 near-coincident particles (s = 0.3 + 1e-12 u, u uniform, `default_rng(2)`), n integers in 1..3, w = 2, V = 0.5: |E| ~ 1e4, true |grad| ~ 2e-7, FD error 1.69e-6 > 1e-6 (pinned in `_coincident_case`)
- **Impact:** test-only; spurious red runs. No src defect: the FD reference carries roundoff ~ eps |E| / h that grows with |E|
- **Regression test:** tests/property/test_energy_props.py::test_regression_D008_fd_tolerance_scales_with_energy
- **Fix:** tolerance is now an error model, `FD_ROUNDOFF_C eps max|E(s +- h)| / h + FD_TRUNC_C h^2 (2 pi n_max)^3 sum(w) N^2 / V` (constants in tests/tolerances.py); plus the phase-rounding term (theta = 2 pi n.s carries eps theta; `theta_max * slope`, as in `_fd_atol`) in the roundoff part; `ATOL_FD` unchanged

## D-009 — `write_function_table` rejected NaN, which C++ `WriteFunction` writes
- **Found:** 2026-11-06, during T9 (CLI S(k) table with a negative-variance error bin)
- **Status:** fixed
- **Where:** src/xla_cco/io/tables.py (`write_function_table`)
- **Symptom:** `ValueError: non-finite value in table` when a S(k) standard-error column holds NaN (C++ writes it unclamped)
- **Repro:** `write_function_table(path, [np.array([np.nan])])`
- **Impact:** the CLI had to substitute 0.0 for NaN, which differs from C++ output
- **Regression test:** tests/unit/test_tables.py::test_regression_D009_function_table_writes_nan_like_cpp
- **Fix:** NaN is written as glibc printf `%1.10e` does (`nan` or `-nan` by sign bit; verified with ctypes snprintf); only +/-inf still raises

## D-010 — Undersized `n_max` and non-integer `n_vectors` failed silently on the table path
- **Found:** 2026-11-06, by the independent audit of T11
- **Status:** fixed
- **Where:** src/xla_cco/energy.py (`StealthyEnergy`, phase-table fast path of `value_and_grad`)
- **Symptom:** an `n_max` below max|n| gave NaN energy and gradient with no error at construction; a non-integer `n_vectors` was silently truncated by `astype(int32)` and gave a finite wrong energy
- **Repro:** `dataclasses.replace(en, n_max=en.n_max - 1).value_and_grad(s)` returned NaN; `StealthyEnergy(jnp.asarray([[0.5, 1.0]]), w, v, None, 1).value_and_grad(s)` returned a wrong finite value
- **Impact:** hand-built energies could produce NaN or wrong values far from the cause
- **Regression test:** tests/unit/test_energy_tables.py::test_regression_D010_undersized_n_max_raises_at_construction (and test_non_integer_n_vectors_raise_at_construction)
- **Fix:** `StealthyEnergy.__check_init__` raises `ValueError` for negative or undersized `n_max` and for non-integer-valued `n_vectors`; it is skipped when `n_vectors` is a tracer, where the NaN fill of out-of-range table gathers still guards (test_traced_n_vectors_skip_checks_and_nan_guards_the_table)

## D-011 — Gradient-sum test tolerance is blind to pre-cancellation magnitude
- **Found:** 2026-11-06, intermittently under the dev Hypothesis profile
- **Status:** fixed
- **Where:** tests/property/test_energy_props.py::test_gradient_sums_to_zero (atol `1e-11 * max(1, |g|max N)`)
- **Symptom:** sum_i dPhi/ds_i = -1.095e-11 (exact value 0) exceeds atol 1e-11
- **Repro:** d=1, 16 coincident particles at s=0.40625, 13 k-rows, V=1; reproduced with `default_rng(34)` rows n in [-4,4]\{0}, w in [0.5,2): sum 1.82e-11 vs old atol 1e-11 (pinned in the regression test)
- **Impact:** test-only; spurious red runs. For coincident particles |rho| = N, so each gradient is a large sum that cancels to ~0; the rounding error follows the pre-cancellation size, not |g|
- **Regression test:** tests/property/test_energy_props.py::test_regression_D011_grad_sum_tolerance_scales_with_gradient_magnitude
- **Fix:** atol = GRAD_SUM_C eps N (4 pi n_max sum(w) N / V) + GRAD_SUM_FLOOR (constants in tests/tolerances.py)

## D-012 — Descent overflows to NaN at an exactly zero gradient
- **Found:** 2026-11-06, repository audit (gstack /review)
- **Status:** fixed
- **Where:** src/xla_cco/minimize/descent.py (`chunk_one`, `_status`)
- **Symptom:** N = 1 at s = (0, 0) with `grow = 2.0`, `max_evals = 2200` returns NaN positions and NaN energy
- **Repro:** the single-particle stealthy energy is constant, so the gradient is exactly zero at s = 0; df2 = step * |g| = 0, the reject test is 0/0 = NaN and accepts (C++ semantics), and the step doubles until it overflows; s - 0 * inf = NaN
- **Impact:** the library could return NaN without an error status. Production runs stop on the energy tolerance before a stationary point, so no stored trajectory is affected
- **Regression test:** tests/unit/test_descent.py::test_regression_D012_zero_gradient_stops_finite (also test_descent_flat_energy_stays_finite)
- **Fix:** an exactly zero gradient is a stationary point; `_status` returns STATUS_GRAD_TOL (precedence: energy tol > zero gradient > step floor > budget), so descent stops with the configuration unchanged

## D-013 — Minimum-image cost wrong for unreduced cells
- **Found:** 2026-11-06, repository audit (gstack /review)
- **Status:** fixed
- **Where:** src/xla_cco/analysis/transport.py (`torus_sq_cost`)
- **Symptom:** with basis [[1, 0], [5, 1]], 36 % of cost entries were wrong, by up to 2.04 in squared distance
- **Repro:** rounding the fractional difference and scanning only the 3^d neighbouring images misses the nearest translate when the cell is far from reduced
- **Impact:** wrong W_2 for strongly sheared cells. The experiments use square boxes (single-image path), so no stored result is affected
- **Regression test:** tests/unit/test_transport.py::test_regression_D013_cost_exact_for_unreduced_cells (also test_cost_rejects_too_few_images, test_cost_needs_explicit_images_under_jit)
- **Fix:** `required_images(basis)` bounds the per-axis image radius (|n_k| <= 1/2 + R |B^-1 e_k|, R = max |ds B| over the half-cube), which is exact for any cell; `images=None` (default) uses it, an explicit radius below it raises for a concrete basis, and the scan runs as a `lax.scan` over the translates

## D-014 — Converged-but-colliding Sinkhorn frames trusted
- **Found:** 2026-11-06, repository audit (gstack /review)
- **Status:** fixed
- **Where:** experiments/scripts/analyze_wasserstein.py (`certified`)
- **Symptom:** frames whose plan had converged (marginal error < tol) but whose row-argmax rounding collided were certified; the greedy repair there exceeded the exact W_2 on 343 of 1860 compared chi = 0.4 POS frames (worst 2.8e-3 relative) and 28 of 1699 at chi = 0.1
- **Repro:** genuine near-ties (two close particles whose partner swap costs less than ~eps) split the plan's mass, so the argmax collides however long Sinkhorn runs
- **Impact:** the full-resolution Sinkhorn curves carried errors up to 2.8e-3 at about 1.5 % of POS frames; the exact 201-frame curves were unaffected
- **Regression test:** experiments/tests/test_wasserstein_analysis.py::test_regression_D014_converged_collision_not_certified (also the apply_fallback tests)
- **Fix:** only a bijective rounding certifies a frame (every compared bijective frame equalled the exact optimum); `wasserstein_fallback.py` solves the exact assignment at all other frames and `apply_fallback` substitutes those values, failing loudly if any are missing

## D-015 — CLI cannot read its own output
- **Found:** 2026-11-06, repository audit (gstack /devex-review)
- **Status:** fixed
- **Where:** src/xla_cco/cli/relax.py (`load_input` vs `pack_configs`)
- **Symptom:** relaxing `S.ConfigPack` again fails with "input basis has |det| = N, not unit volume"
- **Repro:** outputs are written C++-style with basis x N^(1/d) (|det| = N), while the input check accepted only |det| = 1
- **Impact:** relaxed packs could not be fed back (continuation, re-relaxation) without manual rescaling
- **Regression test:** tests/integration/test_cli.py::test_regression_D015_cli_reads_its_own_output (also test_cli_input_basis_mode_is_enforced)
- **Fix:** `--input-basis {auto,unit,scaled}` (default auto) accepts |det| = 1 or |det| = N and normalizes scaled bases to unit volume; any other volume still raises

## D-016 — GPU guard misdiagnosis
- **Found:** 2026-11-06, repository audit (gstack /devex-review)
- **Status:** fixed
- **Where:** src/xla_cco/_device.py (`classify_failure`)
- **Symptom:** with `JAX_PLATFORMS=cpu` on a GPU node, the error said "probably no --gres=gpu"; the wrong-environment hint `uv sync --dev --extra cuda --locked` installed CUDA JAX into the CPU `.venv`
- **Repro:** `JAX_PLATFORMS=cpu python -m xla_cco.cli.relax ... --device gpu` on della-gpu
- **Impact:** misleading failure message; following the hint polluted the CPU environment
- **Regression test:** tests/unit/test_gpu_assert.py::test_regression_D016_jax_platforms_hiding_gpu_is_named (also test_jax_platforms_allowing_gpu_falls_through, test_cli_gpu_guard)
- **Fix:** `JAX_PLATFORMS` without cuda/gpu is reported first ("unset it, or pass --device cpu"); the hint now gives the full `UV_PROJECT_ENVIRONMENT=.venv-cuda uv sync ...` command

## D-017 — Table-path gradient tolerance blind to pre-cancellation magnitude
- **Found:** 2026-11-07, GitHub Actions (PR #13, derandomized `ci` profile), on both Python versions
- **Status:** fixed
- **Where:** tests/property/test_energy_tables_props.py (`test_tables_match_oracle_and_baseline`, `test_tables_gradient_matches_autodiff`)
- **Symptom:** phase-table vs trig gradient differ by 1.05e-12 where the test allowed 1e-12 * max(1, max|grad|) = 1e-12
- **Repro:** 16 coincident particles at s = (0.8125, 0.8125), 10 k-rows n = (1, 1) with weights summing to 12.26, 6 zero padding rows, V = 1, chunk = 1; the exact gradient is 0, so both values are pure round-off of terms of size (4 pi n_max / V) sum(w) N
- **Impact:** test-only; spurious red CI. The energy code is correct
- **Regression test:** tests/property/test_energy_tables_props.py::test_regression_D017_coincident_particles_gradient_tolerance
- **Fix:** atol = max(1e-12 * max(1, max|grad|), GRAD_SUM_C eps (4 pi n_max / V) sum(w) N + GRAD_SUM_FLOOR), the D-011 bound per particle, in both gradient comparisons

## D-018 — coupling_mp_compare asserts a positive spectrum at HIP starts
- **Found:** 2026-11-09, per-start coupling run (hip2d/N1000, SLURM 17145072)
- **Status:** fixed
- **Where:** experiments/scripts/batten2008_mp_plot.py (`stats`)
- **Symptom:** `AssertionError: positive spectrum` (`stats`), then `AssertionError: MP normalization` (`ks_distance` with c_eff >= 1), while drawing coupling_mp_compare for HIP starts
- **Repro:** HIP starts at chi = 0.4 (tag 2-5): the coupling C of the start configurations has 42-134 eigenvalues at round-off (|lambda| <= 6e-16, some negative), so <1/lambda>(1 - c) is a huge number of either sign, and Var lambda = 2.96 c = 2.37 > 1, so MP(c_eff) does not exist
- **Impact:** no per-start figure for HIP; the stored Poisson figures are unaffected (their smallest start eigenvalue, 1e-11 at chi = 0.49, is a genuine void mode)
- **Regression test:** experiments/tests/test_batten2008_coupling_plots.py::test_regression_D018_stats_with_zero_modes and ::test_regression_D018_ks_eff_undefined_for_variance_above_one
- **Fix:** <1/lambda> is NaN when lambda_min / lambda_max <= 1e-13 (round-off zeros), and the assertion checks only that it is not <= 0; `ks_eff` returns NaN (no point, no MP(c_eff) curve) unless 0 < c_eff < 1

## D-019 — coupling_mp_shoulder dip window outside a narrow spectrum
- **Found:** 2026-11-09, per-start coupling run (rsa2d/N999, SLURM 17145071)
- **Status:** fixed
- **Where:** experiments/scripts/batten2008_mp_shoulder_plot.py (`min_density`)
- **Symptom:** `AssertionError: window inside the histogram` in panel (d)
- **Repro:** saturated-RSA ground states at chi = 0.1 have lambda(C) within 0.85-1.15 (5-95 %), so the 0.3-0.8 window clipped to the quantiles is empty
- **Impact:** no per-start figure for saturated RSA; Poisson unaffected
- **Regression test:** experiments/tests/test_batten2008_coupling_plots.py::test_regression_D019_min_density_window_outside_support
- **Fix:** an empty clipped window returns NaN (no point drawn) instead of asserting

## D-020 — MD reversibility property used an absolute tolerance blind to |r|
- **Found:** 2026-11-08, T1 fix round (Hypothesis `dev` profile, random seed)
- **Status:** fixed
- **Where:** tests/property/test_md_props.py (`test_verlet_reversible_random_states`), tests/tolerances.py (`ATOL_MD_REVERSE`)
- **Symptom:** forward/backward Verlet returned to r0 within 1.08e-12, where the test allowed 1e-12; the derivation assumed |r| <= 10 but the 33-particle 1D cell has |r| up to 33
- **Repro:** `shape=(33, 1), seed=3192540, dt=0.05` (40 steps each way, stealthy force of the cubic cell)
- **Impact:** test-only; spurious failure. The integrator is correct (error 538 eps |r| over 80 steps at the repro, chaotic amplification of roundoff)
- **Regression test:** tests/property/test_md_props.py::test_regression_D020_reverse_tolerance_scales_with_r (repro also pinned by `@example`)
- **Fix:** bound MD_REVERSE_ULPS_PER_STEP * 2 n_steps * eps * max(1, max|r0|) with C = 16 (measured worst 538 eps |r| at the repro, 17 eps |r| at dt <= 0.02); the property draws dt from {0.01, 0.02}

## D-040 — Corrupt MD checkpoint escapes as BadZipFile
- **Found:** 2026-11-08, audit of T3 (AUDIT-T3.md finding 2)
- **Status:** fixed
- **Where:** src/xla_cco/dynamics/checkpoint.py (`load_state`); src/xla_cco/cli/md.py (`resume`)
- **Symptom:** a truncated or garbage checkpoint raised `zipfile.BadZipFile` (and a checkpoint without `next_phase` a KeyError), outside the documented Raises and outside the CLI's except clause: a traceback instead of `ERROR:` and exit 1
- **Repro:** `save_state(p, s, {}); p.write_bytes(p.read_bytes()[:n // 2]); load_state(p, s)` → BadZipFile
- **Impact:** CLI crash with a traceback on a damaged checkpoint; no wrong results
- **Regression test:** tests/unit/test_md_checkpoint.py::test_regression_D040_truncated_checkpoint_raises_value_error (also test_damaged_checkpoint_raises_value_error, tests/integration/test_md_cli.py::test_md_cli_damaged_checkpoint_exits_1)
- **Fix:** zip/npy/JSON/KeyError failures become `CheckpointError` (a ValueError); `read_meta` added; the CLI checks every metadata field it uses

## D-041 — MD CLI usage errors exit 2
- **Found:** 2026-11-08, audit of T3 (finding 3)
- **Status:** fixed
- **Where:** src/xla_cco/cli/md.py (`main`)
- **Symptom:** argparse usage errors returned 2; the contract is exit 1 on any error
- **Repro:** `md.main(["--dt"])` → 2
- **Impact:** job scripts testing for exit 1 miss usage errors
- **Regression test:** tests/integration/test_md_cli.py::test_regression_D041_usage_error_exits_1
- **Fix:** SystemExit codes other than 0/None map to 1 (--help still 0)

## D-042 — Crash in phase 0 discards its in-phase progress
- **Found:** 2026-11-08, audit of T3 (finding 5)
- **Status:** fixed
- **Where:** src/xla_cco/cli/md.py (`start_state`)
- **Symptom:** with no phase checkpoint yet, the in-phase file of phase 0 was deleted as stale on restart, losing up to n_equil / 2 steps
- **Repro:** crash at the first simulate call after an in-phase save, restart → equilibration restarts from step 0
- **Impact:** lost compute only (the rerun is identical)
- **Regression test:** tests/integration/test_md_cli.py::test_regression_D042_phase0_inphase_progress_kept
- **Fix:** the lanes are checkpointed (next_phase 0) before the first phase; a newer in-phase file is folded into the checkpoint on resume

## D-043 — Resume fingerprint misses k_chunk and the input content
- **Found:** 2026-11-08, audit of T3 (finding 6)
- **Status:** fixed
- **Where:** src/xla_cco/cli/md.py (`fingerprint`)
- **Symptom:** a checkpoint was resumed after --k-chunk changed or the input file was rewritten at the same path
- **Repro:** run with --checkpoint, rewrite the input npz with other ground states, rerun → resumed silently
- **Impact:** a resumed run could mix two inputs (or summation orders) without notice
- **Regression test:** tests/integration/test_md_cli.py::test_regression_D043_fingerprint_has_k_chunk_and_input_hash (plus the per-field test_md_cli_resume_rejects_any_changed_setting)
- **Fix:** k_chunk and the SHA-256 of the input bytes are fingerprinted (the path is not)

## D-044 — Equilibration gate averaged over the transient and never acted on
- **Found:** 2026-11-08, audit of T3 ("Against E1")
- **Status:** fixed
- **Where:** src/xla_cco/cli/md.py (`run_phases`, `protocol_phases`)
- **Symptom:** <Phi>/(M T) included the start-up transient and was only reported
- **Repro:** Phi = 10 M T in the first half of equilibration, M T after → gate 5.5
- **Impact:** a gate value that does not measure equilibrium; unequilibrated lanes went to production unflagged
- **Regression test:** tests/integration/test_md_cli.py::test_regression_D044_gate_excludes_transient (also test_gate_failure_extends_once)
- **Fix:** equilibration runs in halves, the second starting with begin_segment; a failed gate (|g - 1| > 5 %) extends equilibration once; per-lane gate values and pass flags are written

## D-045 — Default 200 snapshots deduplicate to 184
- **Found:** 2026-11-08, audit of T3 ("Against E1")
- **Status:** fixed
- **Where:** src/xla_cco/cli/md.py (`record_schedule`)
- **Symptom:** rounding geomspace(1, L, n) produced repeated early steps, so fewer snapshots than requested
- **Repro:** defaults (n_nve = 1e6, 2 cycles, 200 snapshots) → 184 record steps
- **Impact:** fewer early-time snapshots than documented
- **Regression test:** tests/integration/test_md_cli.py::test_regression_D045_default_snapshot_count (also test_segment_offsets_properties)
- **Fix:** `segment_offsets` builds min(n, L) distinct log-spaced integers per segment

## D-046 — Stale in-phase checkpoint left at the path handed to simulate
- **Found:** 2026-11-08, audit of T3 (finding 4)
- **Status:** fixed
- **Where:** src/xla_cco/cli/md.py (`_run_phase`, `_save_phase`)
- **Symptom:** an old `.inphase.npz` stayed at the path passed to `run.simulate`; a simulate that resumed from it would re-apply steps
- **Repro:** a simulate that writes its checkpoint at the end of each call → the file exists when the next phase starts
- **Impact:** none with a write-only simulate; double-applied steps otherwise
- **Regression test:** tests/integration/test_md_cli.py::test_regression_D046_simulate_never_gets_existing_file
- **Fix:** the in-phase file is removed after every phase checkpoint and before every simulate call

## D-047 — H5 epsilon^2 threshold lies below its null expectation
- **Found:** 2026-11-08, while implementing E2 (batten2008_md_stats.py)
- **Status:** fixed (resolved by Amendments A1, d7271b7, and A2, 2cc30a2, to HYPOTHESES.md, before any production job)
- **Where:** experiments/md_winding/HYPOTHESES.md, H5 ("Kruskal-Wallis effect size eps^2 < 0.06"); experiments/scripts/batten2008_md_stats.py (`kruskal_epsilon2`)
- **Symptom:** with eps^2 = H (n+1)/(n^2-1) and k = 5 starts of n_g = 10 ground states (n = 50), H ~ chi^2_4 under the null, so E[eps^2] = 4/49 = 0.082 and P(eps^2 < 0.06) = P(chi^2_4 < 2.94) = 0.43 per (chi, T) cell; over 6 harmonic cells a start-independent system passes all with probability ~0.006
- **Repro:** the synthetic dry run with independent draws per start (batten2008_md_synthetic.py, no injected effect): H5 parts "KW eps2" missed in 3 of 6 cells (eps^2 0.07-0.10), so H5 was INCONCLUSIVE although nu is identical in law across starts
- **Impact:** before A1, H5 could only be PASS or INCONCLUSIVE on data with no start dependence (no false FAIL: FAIL needs a >= 10 % median difference); no production data existed
- **Regression test:** experiments/tests/test_batten2008_md.py::test_regression_D047_h5_null_set_pass_rate (>= 18 of 20 start-independent sets pass the A2 mean-eta^2_H part; 197 of 200 measured), plus test_h5_cell_null_pass_rate (per cell 0.835) and the property test_h5_identical_starts_pass_property
- **Fix:** A1.1: `kruskal_eta2` returns the bias-corrected eta^2_H = (H - k + 1)/(n - k) (null mean 0). A1 alone still left a start-independent set passing all 6 cells with probability 0.85^6 = 0.37 (measured 6/20 full synthetic sets), so A2 (2cc30a2) evaluates H5 part 1 on the mean of eta^2_H over the harmonic cells (`h5_mean_eta2`; per-cell values descriptive): 20/20 full synthetic null sets pass (largest mean 0.053)

## D-050 — Andersen count mode: reset on step 1 and a 501-reset schedule
- **Found:** 2026-11-08, while building the C++ MD reference (plan T4)
- **Status:** wontfix-upstream
- **Where:** /home/sd2402/ccoptimization/cco/MD_System.cpp:199-250 (`ParticleMolecularDynamics::AndersonEvolve`)
- **Symptom:** `ResetCount` starts at 0.0 in every call and the reset loop runs `for (; ResetCount > 0; ResetCount -= 1.0)` after `ResetCount += p`, so the first step of every call resets a velocity; the float sum of 0.01 then reaches > 0 at step 100 (not 101), and later every 100 steps. One `AndersonEvolve(50000, ..., 0.01)` call does 501 resets at steps 1, 100, 200, ..., 50000, not floor(p n) = 500 (the plan's T1 count-mode description)
- **Repro:** transcription `tools/cpp_reference/md_reference.py::andersen_reset_steps(50000, 0.01)` gives 501 steps starting `[1, 100, 200, 300]`
- **Impact:** a JAX count-mode replica must reset at these exact steps (recorded in `tests/data/md_cxx_reference.json` `protocol.andersen`) to replicate the C++ protocol for V2; statistics change by O(1/500)
- **Regression test:** tests/unit/test_md_cxx_reference.py::test_regression_D050_andersen_count_schedule
- **Fix:** none (C++ is read-only); reproduced in the transcription and recorded in the reference JSON

## D-051 — First Verlet half-kick after MD construction uses a zero acceleration
- **Found:** 2026-11-08, while building the C++ MD reference (plan T4)
- **Status:** wontfix-upstream
- **Where:** /home/sd2402/ccoptimization/cco/MD_System.cpp:19-30 (constructor zero-fills `Acceleration`), :128-136 (`Evolve` kicks with the stored acceleration)
- **Symptom:** `CollectiveCoordinateMD` builds `ParticleMolecularDynamics` from the relaxed config without computing forces, so step 1 of stage 1 kicks with a = 0 instead of F(r0)/m
- **Repro:** read the constructor and `Evolve`; no `_GetAcc` call precedes the first step
- **Impact:** none measurable here: the start is an L-BFGS-relaxed config with |F| near 0, and 2.2e7 later steps follow. Recorded in the reference JSON protocol so V2 does not chase it
- **Regression test:** tests/unit/test_md_cxx_reference.py::test_regression_D051_first_kick_zero_acceleration_recorded (guards the protocol record; the quirk itself is statistically invisible: one kick from a relaxed start with |F| ~ 0 before 2.2e7 steps)
- **Fix:** none (C++ is read-only)

## D-052 — MD sample log has 6 significant digits
- **Found:** 2026-11-08, while building the C++ MD reference (plan T4)
- **Status:** wontfix-upstream
- **Where:** /home/sd2402/ccoptimization/cco/CCOptimization/main.cpp:864-877 (`std::cout`/`logfile` default precision)
- **Symptom:** `energy=0.000414431`: the logged Phi, KE, dt and pressure are rounded to 6 significant digits, so a relative 1e-8 unit gate against the log is impossible
- **Repro:** any MD run; compare the logged energy with the `%.17g` harness value `0.00041443080610021411`
- **Impact:** the T4 unit gate compares xla Phi with full-precision C++ energies recomputed from the sampled ConfigPack by the unmodified `ShiftedCCPotential` (`tools/cpp_reference/build/dump_reference kernel`); the log is checked only to its rounding (relative 5e-6, and `%g` string equality). KE is available only at 6 digits (velocities are not saved)
- **Regression test:** tests/unit/test_md_cxx_reference.py::test_regression_D052_log_is_six_digit_rounding_of_cpp_energy
- **Fix:** none (C++ is read-only); full precision comes from the harness

## D-053 — `shell_table` split symmetry-equivalent shells at the ulp level
- **Found:** 2026-11-08, by Hypothesis (`test_choose_k_outer_properties`) before the first commit of T4
- **Status:** fixed
- **Where:** tools/cpp_reference/md_reference.py (`shell_table`, `choose_k_outer`)
- **Symptom:** `np.unique(k_sq)` treated the float |k|^2 of n = (5, 0) and (3, 4) as two shells; the mid-gap K then fell inside the n^2 = 25 shell (34 waves instead of 36) or on it
- **Repro:** `choose_k_outer(6.0 * np.eye(2), 36)` claimed M = 36 (an ulp sub-shell of n^2 = 25) but its K holds 34 waves (achievable counts are 34 and 40); `choose_k_outer(6.25 * np.eye(2), 76)` put K^2 on a shell
- **Impact:** none on the committed data (L = sqrt(1000), M = 50 was unaffected: the cutoff K was checked by enumeration and the C++ harness), only on other boxes
- **Regression test:** tests/unit/test_md_cxx_reference.py::test_regression_D053_shell_split_by_ulp, plus the `@example` pins in `test_choose_k_outer_properties`
- **Fix:** group sorted |k|^2 into shells with relative tolerance `SHELL_RTOL = 1e-9` and place K between the largest value of one shell and the smallest of the next

## D-060 — `begin_segment` cannot recompute rho_prev; scheme switch mixes COM rules
- **Found:** 2026-11-08, while implementing T5 (run.py)
- **Status:** fixed
- **Where:** src/xla_cco/dynamics/run.py (`begin_segment`, `md_chunk`); frozen signature in the plan's interface
- **Symptom:** the contract asks begin_segment to recompute rho_prev "from the current positions with the COM rule of the scheme", but its frozen signature `(state, settings, reset_sums, reset_winding)` has no waves or energy. Keeping the old rho_prev, Andersen -> begin_segment -> NVE compares the Andersen phase's COM-corrected rho with raw NVE rho in the first step (an error of k . R_cm per wave)
- **Repro:** Andersen (p = 0) lane with a COM velocity, 6 steps; begin_segment(verlet settings); 1 NVE step -> wind_net differs from angle(rho_raw(r1) conj rho_raw(r0)) by O(1) rad
- **Impact:** one spurious winding step per production segment (no outputs existed before the fix)
- **Regression test:** tests/unit/test_md_run.py::test_regression_D060_begin_segment_recomputes_rho_prev_on_scheme_switch (property: test_begin_segment_property)
- **Fix:** with reset_winding, begin_segment marks rho_prev pending (NaN); md_chunk recomputes pending rows of running lanes from the current positions with its scheme's COM rule before the first step. Interface concern reported to the orchestrator (an optional `waves`/`energy` argument would make it eager)

## D-061 — CLI end-to-end test ran NVE from random states
- **Found:** 2026-11-08, while implementing T5 (removing the strict xfail)
- **Status:** fixed
- **Where:** tests/integration/test_md_cli.py (`test_md_cli_end_to_end_small`)
- **Symptom:** with the real driver every lane ended in STATUS_DRIFT: far from a minimum (Phi ~ 4 at T = 1e-4) the Verlet energy error exceeds drift_tol * dof T / 2 ~ 1.5e-6
- **Repro:** remove the xfail and run the test on the unchanged input -> status_counts == {"STATUS_DRIFT": 4}
- **Impact:** test only (the drift guard behaved as specified)
- **Regression test:** tests/integration/test_md_cli.py::test_regression_D061_md_cli_end_to_end_small (renamed from test_md_cli_end_to_end_small; passes on ground states)
- **Fix:** the test relaxes its three random starts with gradient_flow (Phi < 1e-20) and feeds those ground states, as production does

## D-062 — Andersen phases after NVE start without begin_segment
- **Found:** 2026-11-08, while implementing T5 (reading cli/md.py against run.py)
- **Status:** fixed
- **Where:** src/xla_cco/cli/md.py (`_run_phase`; phases built by `protocol_phases` with begin=False)
- **Symptom:** after an NVE segment rho_prev holds raw rho; the next Andersen phase (no begin_segment) compares it with COM-corrected rho in its first step, adding |k . R_cm| (wrapped) to its winding
- **Repro:** CLI run with cycles >= 2 on ground states: the first step of andersen1 added 3.13 rad (max over waves) more than |angle(rho~(r1) conj rho~(r0))|
- **Impact:** none on written outputs (Andersen-phase winding and sums are reset by the next NVE begin_segment; snapshots fall in production segments only), but the in-state Andersen winding was wrong
- **Regression test:** tests/integration/test_md_cli.py::test_regression_D062_andersen_after_nve_restarts_winding (test_md_cli_protocol now checks the restart flags)
- **Fix:** every phase that does not begin a segment starts (done == 0) with `_rewind`: begin_segment(reset_sums=False, reset_winding=True) with remove_com=False, so rho_prev is recomputed under the phase's COM rule; velocities, sums and step are untouched, resume semantics unchanged

## D-070 — V3 criterion (c) estimator biased upward for decorrelated waves
- **Found:** 2026-11-08, while implementing V3 (job 17119586, chi = 0.4 calibration)
- **Status:** fixed
- **Where:** benchmarks/md_bench.py (`_bin_stats`, used by `compare_pooled`)
- **Symptom:** every dt in {0.04, ..., 0.005} failed criterion (c) at chi = 0.4. The per-bin change was Delta_b = +1-4 % in all unconstrained bins at T >= 1e-4, positive, and shrank only partly with dt (1.78 -> 0.72 % at T = 1e-4 down the ladder, as smaller-dt pairs decorrelate later); it persisted at the near-null pair 0.005 vs 0.0025.
- **Repro:** matched iid lognormal pairs (CV 0.3, n = 4000, no dt effect): mean(a / b) - 1 = +0.09 (> 100 SE), while mean(a) / mean(b) - 1 is within its delta-method SE.
- **Cause:** a Jensen bias. E[a / b] - 1 ~ CV(b)^2 for waves whose dt and dt/2 runs decorrelate (slow, noisy unconstrained winding).
- **Impact:** one failed calibration job (0.51 GPU-h). No production setting was taken from it.
- **Regression test:** tests/unit/test_md_bench.py::test_regression_D070_ratio_of_means_unbiased_under_noise
- **Fix:** Delta_b is now the ratio of bin means, with SE by the delta method. Both saved ladders were re-evaluated from their raw winding (`--ladder-from`).

## D-071 — `round_up_125` assertion for x just below a power of ten
- **Found:** 2026-11-08, by the Hypothesis property test while implementing V3
- **Status:** fixed
- **Where:** benchmarks/md_bench.py (`round_up_125`)
- **Symptom:** AssertionError "decade of x" for x = 999999999999.998.
- **Cause:** math.log10(x) rounds to 12.0, so base = 1e12 > x.
- **Impact:** none on outputs (drift_tol inputs were 4e-4 and 1e-3).
- **Regression test:** tests/unit/test_md_bench.py::test_regression_D071_round_up_125_property (@example pins the repro)
- **Fix:** step the base down one decade when it exceeds x.

## D-072 — Flaky offline-winding test on subnormal |rho|^2
- **Found:** 2026-11-08, by the V3 auditor (3 of 15 runs failed under the default `dev` Hypothesis profile)
- **Status:** fixed
- **Where:** tests/unit/test_md_bench.py (`test_offline_winding_every_step_matches_device_rule`, now `test_regression_D072_...`)
- **Symptom:** rho = [[[[-1.04e-158, -1.04e-158]]]] with floor 0: NumPy gives pi, the device rule gives 0.
- **Cause:** S = |rho|^2/N ~ 5e-317 is subnormal. NumPy keeps it (> 0, the step is counted); XLA on CPU flushes it to zero (the step is masked). The tolerance derivation assumed O(1) arguments, but the strategy drew any float in [-3, 3].
- **Impact:** test only. Production uses phase_floor = 1e-16 and |rho| >= ~0.03.
- **Regression test:** the same test, renamed test_regression_D072_offline_winding_every_step_matches_device_rule, with @example pinning the repro.
- **Fix:** the test zeroes rho components below MD_BENCH_TINY_RHO = 1e-100 (tests/tolerances.py), so S is never subnormal. Checked with 20 consecutive passes under the default profile.

## D-080 — V1 uses lane-level errors and a d N Andersen KE target
- **Found:** 2026-11-08, audit of V1 (AUDIT-V1 F4)
- **Status:** documented (plan deviation, accepted)
- **Where:** tests/integration/test_md_equipartition.py; experiments/md_winding/V1_validation.md
- **Symptom:** the plan asks for Flyvbjerg-Petersen blocked errors and <KE> / (d (N - 1) T / 2) = 1; V1 instead uses Student t over 512 independent lanes per T, and for the Andersen branch the target d N T / 2. Both were recorded only in the test docstring and V1_validation.md
- **Repro:** read `_lane_t` and `_summary(..., dof = D * N)` for the Andersen branches
- **Impact:** none on the verdict. Lane means are exactly independent (each lane has its own start and key), so their t statistic needs no correlation model, whereas within-lane blocking would miss the near-integrable NVE harmonic dynamics that keep each lane's mode energies for the whole run (blocking would underestimate the SE). Andersen redraws whole velocity rows without COM removal, so the COM momentum is thermalized and the canonical KE has d N quadratic degrees of freedom; the NVE branch removes the COM at begin_segment and keeps d (N - 1). The difference (1/N = 1.6 %) is below V1's resolution (AUDIT-V1 F2), so the choice is a matter of correctness, not of passing
- **Regression test:** tests/integration/test_md_equipartition.py::test_energy_means_match_harmonic_values (asserts both targets)
- **Fix:** none needed; recorded here (V2 uses the same d N target, `protocol.ke_dof = 512`, for the C++ protocol, which never removes the COM)

## D-081 — V2 parity reads an offline replica; Andersen schedule via reset_acc
- **Found:** 2026-11-08, while implementing V2
- **Status:** documented (plan deviation, accepted)
- **Where:** tests/parity/test_md_cxx_parity.py, tools/cpp_reference/md_jax_replica.py, slurm/md_jax_replica_cpu.slurm, tests/data/md_jax_replica.json
- **Symptom:** (1) the plan's V2 test "runs on CPU", but the full C++ protocol (2e6 equilibration steps + 1e5 steps per sample, N = 256, M = 50) costs ~1e8 lane-steps for >= 600 samples plus the 1.1 T control, i.e. ~110-300 us per lane-step on CPU and hours of wall time (measured: SLURM array 17122788, 10 tasks x 8 lanes x 2 CPUs, 2.2-3.1 h each, 26.3 task-hours = 53 core-hours); (2) the library count-mode Andersen (fires when acc + p >= 1, accumulator carried across calls) gives 500 resets per 5e4-step call starting at step 100, the C++ rule (counter reset to 0 per call, fires while > 0) 501 starting at step 1 (D-050); (3) the C++ zero-acceleration first kick (D-051)
- **Repro:** `andersen_reset` iterated 5e4 times from reset_acc = 0 vs `md_reference.andersen_reset_steps(50000, 0.01)`
- **Impact:** (1) the parity statistics come from committed data produced by the replica script at a recorded commit; the test file also reruns the replica's sample stage live on CPU (15 C++ configurations, one Andersen + NVE cycle) and checks the stored protocol record against the C++ JSON. (2) none: setting reset_acc = 1.0 (the C++ counter plus one) at the start of each Andersen phase through the public state reproduces the C++ reset steps exactly, so no library knob was added. (3) not replicated: one kick from a relaxed start (|F| ~ 0) 2.1e6 steps before the first sample. (4) the stored data (generated at 26af1b2) predate the `settings` and per-lane `temperature` fields that `md_jax_replica.py` now records (AUDIT-V2 F2); they were not regenerated: for them the test checks `t_factor` and that the current `settings_pair` of the recorded protocol is the C++ rule, and it asserts the recorded fields whenever a regenerated file carries them
- **Regression test:** tests/parity/test_md_cxx_parity.py::test_andersen_phase_reproduces_cxx_schedule, ::test_replica_phase_restarts_andersen_counter (AUDIT-V2 B1), ::test_stored_replica_ran_the_cxx_protocol
- **Fix:** none needed; regenerate the data with `env -u JAX_PLATFORMS sbatch slurm/md_jax_replica_cpu.slurm` then `md_jax_replica.py collect` after any change to the dynamics

## D-082 — `begin_segment` resets lanes that are already stopped
- **Found:** 2026-11-08, audit of the MD PR (AUDIT-V4 S1)
- **Status:** fixed
- **Where:** src/xla_cco/dynamics/run.py (`begin_segment`), reached through src/xla_cco/cli/md.py (`_begin`, `_rewind`)
- **Symptom:** begin_segment is vmapped over every lane whatever its status. On a lane with STATUS_DRIFT it zeroed max_drift, the sums and the winding, reset e0, set rho_prev to NaN (never repaired, the lane is not running) and removed the COM momentum from v, contradicting the md_chunk promise that a stopped lane "keeps every leaf from then on"
- **Repro:** two lanes, drift_tol = 1, lane 1 with e0 + 1e6 so it trips at step 1; simulate 3 steps; `jax.vmap(begin_segment(., settings, True, True))` -> lane 1 still STATUS_DRIFT but max_drift 0, n_sum 0, winding 0, rho_prev NaN
- **Impact:** a lane that drifts in an early CLI cycle reports max_drift = 0, wind_abs = 0 and n_sum = 0 in the final npz (only `status` and `cycle_*[0]` keep the evidence); averages over lanes that do not mask on status silently include zeros. No production run had a drifted lane
- **Regression test:** tests/unit/test_md_run.py::test_regression_D082_begin_segment_keeps_stopped_lanes (Hypothesis over the three flags and three non-running statuses, repro pinned by @example)
- **Fix:** begin_segment selects the new leaves only where status == STATUS_RUNNING (`_freeze`), so a stopped lane is returned bitwise unchanged

## D-083 — Waves never checked against the energy
- **Found:** 2026-11-08, audit of the MD PR (AUDIT-V4 S2)
- **Status:** fixed
- **Where:** src/xla_cco/dynamics/run.py (`_lane_rho` assumes `energy.n_vectors[:nc] == waves.n_vectors[:nc]`; `init_state`, `simulate`)
- **Symptom:** the constrained rho is read from the force pass (`out[2][:nc]`), so waves built with a larger k_constraint than the energy (or another basis) take the energy's zero-padding rows (n = 0, rho = N) or other waves as their constrained densities, with no error
- **Repro:** energy from `enumerate_kvectors(b, 0, K)`, waves from `make_waves(b, 1.3 K, 2 K)` (same total w) -> init_state and simulate run, with S = N on the padding rows
- **Impact:** none in production: the CLI builds both from one k-set and `build_system` raises when they differ. Library callers (E-series scripts) were unprotected
- **Regression test:** tests/unit/test_md_run.py::test_regression_D083_waves_must_match_energy
- **Fix:** host-side `_check_waves` (np.array_equal of the first nc rows, skipped for traced arrays) in init_state and simulate; ValueError on a mismatch

## D-084 — Drift limit is NaN at T = 0 with drift_tol = inf
- **Found:** 2026-11-08, audit of the MD PR (AUDIT-V4 N2)
- **Status:** fixed
- **Where:** src/xla_cco/dynamics/run.py (`_step`, the "verlet" drift guard)
- **Symptom:** limit = drift_tol * d (N - 1) T / 2 is inf * 0 = NaN for drift_tol = inf (the documented "no abort" setting used by select_dt and the benchmark) and T = 0; `drift <= NaN` is False, so every lane aborted at step 1
- **Repro:** `_settings(drift_tol=inf)`, lanes at temperature 0, simulate 10 verlet steps -> status STATUS_DRIFT, step 1
- **Impact:** unreachable from the CLI (T > 0 enforced). tests/unit/test_md_run.py::test_com_rule_under_rigid_translation[verlet] runs at T = 0 and so checked one step instead of 50; it passes over all 50 after the fix
- **Regression test:** tests/unit/test_md_run.py::test_regression_D084_infinite_drift_tol_at_zero_temperature
- **Fix:** the guard is skipped statically when drift_tol is infinite

## D-085 — `select_device("cpu")` fails after a GPU backend started
- **Found:** 2026-11-08, GPU test suite (slurm/test_gpu.slurm, job 17137898, JAX_PLATFORMS=cuda,cpu, A100)
- **Status:** fixed
- **Where:** src/xla_cco/cli/relax.py (`select_device`), used by the relax and md CLIs
- **Symptom:** `select_device("cpu")` only did `jax.config.update("jax_platforms", "cpu")`, which JAX ignores once the backend is initialized; `jax.devices()[0]` was then the GPU and the call raised "requested --device cpu but JAX uses gpu". In one pytest process every in-process CLI test after the first GPU computation failed (13 in test_cli.py, 63 in test_md_cli.py; the FileNotFoundError of test_md_cli_inphase_checkpoint_behind_is_ignored is the same failure: the CLI exited 1 before writing c.npz). The check also looked at `jax.devices()[0]`, not at the device computations actually use
- **Repro:** in a process with a GPU backend: `jax.devices(); select_device("cpu")` -> RuntimeError. On a CPU-only host: monkeypatch `jax.devices()` to list a GPU first
- **Impact:** test-only on the GPU suite; production CLI runs start a fresh process and select the device before any computation. Fails loudly, never silently
- **Regression test:** tests/integration/test_cli.py::test_regression_D085_select_device_cpu_after_backend_init (plus test_select_device_gpu_never_falls_back)
- **Fix:** select_device sets `jax_default_device` to the first device of the requested platform (cpu, or a GPU after require_gpu) and checks the platform of a freshly placed array; tests/conftest.py restores `jax_default_device` after each test so a CLI test does not move the rest of the GPU suite to the CPU

## D-086 — Bitwise `value_grad_density` test is CPU-only by nature
- **Found:** 2026-11-08, GPU test suite (job 17137898)
- **Status:** fixed
- **Where:** tests/unit/test_energy.py::test_value_grad_density_bitwise_trig (jit = True, 6 parameter sets)
- **Symptom:** gradients of `filter_jit(value_grad_density)` and `filter_jit(value_and_grad)` differ by <= 2.1e-14 absolute (7.5e-16 relative) on the A100
- **Repro:** `JAX_PLATFORMS=cuda,cpu pytest tests/unit/test_energy.py -k bitwise_trig` on a GPU node
- **Impact:** test-only. The test asserts that the two entry points share one computation; XLA's CPU backend compiles them to the same arithmetic, but separately compiled GPU programs may fuse and reduce in different orders (GPU kernels are not bitwise reproducible across programs). Device agreement is covered by tests/integration/test_gpu_device.py with tolerances
- **Regression test:** tests/unit/test_energy.py::test_value_grad_density_bitwise_trig (now asserts its outputs live on the CPU)
- **Fix:** the test runs under `jax.default_device(cpu)`, keeping the bitwise check where it is meaningful

## D-087 — D-011 regression demonstration depends on CPU rounding
- **Found:** 2026-11-08, GPU test suite (job 17137898)
- **Status:** fixed
- **Where:** tests/property/test_energy_props.py::test_regression_D011_grad_sum_tolerance_scales_with_gradient_magnitude
- **Symptom:** "old tolerance no longer reproduces D-011": the test asserts that the pre-fix tolerance fails on the pinned input, i.e. that the rounding error of the gradient sum exceeds 1e-11; on the GPU the sum rounds differently and stays below it
- **Repro:** run the test with a GPU default device
- **Impact:** test-only. The pinned repro is a statement about CPU (float64, XLA CPU reduction order) rounding; the fixed tolerance (D-011) bounds the error on any device
- **Regression test:** the same test, now pinned to the CPU device (asserts the gradient lives on the CPU)
- **Fix:** the test runs under `jax.default_device(cpu)`

## D-088 — E1b power spectrum mixes the thermostatted phases into the NVE spectrum
- **Found:** 2026-11-09, while writing the E1 run script (batten2008_md_run.py, E1b assembly)
- **Status:** fixed
- **Where:** experiments/scripts/batten2008_md_analysis.py:695 (`_trace_spectra`)
- **Symptom:** the rho trace of cli.md is global (one row every `record_rho_every` steps from step 0, across all phases), so for E1b (trace every 5 steps; 2e5 Andersen equilibration + 1e5 Andersen + 5000 or 10000 NVE steps) the "leading uniform run" that `_trace_spectra` transforms is the whole run: about 98 % of its samples are Andersen-thermostatted and only the last 1-2 % are the t = 200 NVE segment that F10 compares with sqrt(eig K). `trace_inverse_modulus` already restricts to the production segments (`segments(meta)`); `_trace_spectra` does not.
- **Repro:** an E1b output (`batten2008_md_run.py --step spectra`) has trace_count = (n_equil + n_andersen + n_nve) / 5 uniform rows; `_trace_spectra` uses all of them (no gap), not the last n_nve / 5
- **Impact:** F10 spectra would be broadened by the Andersen collisions and dominated by the equilibration; H-tests unaffected (F10 is descriptive). E1 files also get a `spec_power` from their 2000-step trace (Nyquist 0.04 << omega_min 0.17), which is aliased and should not be plotted.
- **Regression test:** experiments/tests/test_batten2008_md.py::test_regression_D088_trace_spectrum_production_only, ::test_regression_D088_spectrum_ignores_non_production_property (Hypothesis; repro pinned by `@example`)
- **Fix:** feat/md-E1fix: `_trace_spectra(arrays, meta, g, n_t)` takes only the trace rows whose step (trace_time / dt) lies in a production segment (s0, s0 + n] (the JSON phases, as `trace_inverse_modulus`), transforms the first Q rows of each segment (Q = fewest rows of any segment) and averages the normalized spectra over segments; it also stores `spec_rows`, `spec_segments` and `spec_nyquist` = pi / (cadence dt), so an E1 file's aliased 2000-step spectrum is identifiable (F10 plots only `md_analysis_spectra*`). Before the fix, the repro's spectrum (2020 rows) peaked at the out-of-production tone (omega 1.257) instead of the production tone (0.314).

## D-089 — A shared --out-dir lets the starts overwrite one another's analysis
- **Found:** 2026-11-09, while running E2 on the complete production data (wt-E5)
- **Status:** fixed
- **Where:** experiments/scripts/batten2008_md_analysis.py (`__main__`: `dest = (args.out_dir or md_path.parent) / output_name(md_path)`)
- **Symptom:** the analysis file name depends only on the input stem (`md_chi1-10.npz` -> `md_analysis_chi1-10.npz`), not on the start, so with `--out-dir DIR` the five starts at one chi all write `DIR/md_analysis_chi1-10.npz`; the last one wins and batten2008_md_stats.py then sees one start per chi (H5 NOT_EVALUATED, the other hypotheses on one start) with no error
- **Repro:** `batten2008_md_analysis.py --md flows2d/N1024/md_chi1-10.npz gau2d/N1000/md_chi1-10.npz --out-dir R` leaves one file, `R/md_analysis_chi1-10.npz` (gau2d)
- **Impact:** none on the results: the production run (job 17171421) passed a per-start `--out-dir R/<system>/N<N>` from the SLURM script, so all 28 analyses are distinct (`collect` finds 10 production, 8 Langevin and 10 spectra files); the hazard was for any later rerun with one --out-dir
- **Regression test:** experiments/tests/test_batten2008_md.py::test_regression_D089_out_dir_keeps_starts_apart, ::test_regression_D089_out_dir_property (Hypothesis; repro pinned by `@example`); both failed before the fix
- **Fix:** `output_path(path, out_dir)` mirrors the input's `<system>/N<N>` directories under `--out-dir` (unchanged without it); experiments/slurm/batten2008_md_analysis_cpu.slurm passes one `--out-dir`, which yields the same layout as job 17171421

## D-090 — The README step-by-step analysis command picks up an analysis output
- **Found:** 2026-11-09, by the A-E5 audit (AUDIT-E5 F3)
- **Status:** fixed
- **Where:** experiments/README.md (E2 step-by-step: `--md $(ls experiments/trajectories/*/N*/md_*chi*.npz | grep -v ckpt)`); experiments/scripts/batten2008_md_analysis.py (`output_name`, `__main__`)
- **Symptom:** the glob also matches `md_analysis*_chi<tag>.npz` written beside the inputs (the pilot left `flows2d/N1024/md_analysis_chi1-10.npz`), so the loop reaches it, `load_md` raises `ValueError: ... lacks arrays [...]` and the remaining files are not analysed
- **Repro:** run the README command in the main checkout: 29 files are passed, one of them `flows2d/N1024/md_analysis_chi1-10.npz`
- **Impact:** none on the results; the SLURM script (`find ... ! -name 'md_analysis*'`) was used for production (job 17171421)
- **Regression test:** experiments/tests/test_batten2008_md.py::test_regression_D090_analysis_output_is_not_an_input (Hypothesis; repro pinned by `@example`); failed before the fix
- **Fix:** the README command also filters `md_analysis` (`grep -v -e ckpt -e md_analysis`; 28 files); `output_name` raises `ValueError("... is an analysis output, not an MD output")` for an `md_analysis*` stem, and `__main__` resolves the destination before analysing, so a bad name fails at once with that message

## D-091 — PY cache key rounds eta to 12 decimal places
- **Found:** 2026-11-11, while building the PHS theory layer (feat/phs-theory), before its first commit
- **Status:** fixed
- **Where:** src/xla_cco/theory/hardsphere.py (`solve_py`, pre-fix constant `ETA_CACHE_DIGITS`; after the fix `ETA_CACHE_SIG` and `_eta_cache_key`)
- **Symptom:** `solve_py` solved at `round(eta, 12)`: an absolute rounding of up to 5e-13, i.e. a relative perturbation of up to ~6e-10 at eta ~ 1e-3. g(chi) ~ eta^2, so the Chebyshev interpolant of g(chi)/chi^2 (built from solves at small chi) carried ~1e-9 relative noise, which differentiation amplifies to ~1e-6 in h'(chi) (measured: h' of the d = 3 interpolant changed by 2e-6 between 16 and 32 nodes, independent of the PY tolerance)
- **Repro:** `solve_py(8.0004e-4 + 3e-13, 1).eta` -> `0.00080004`, relative error 3.7e-10
- **Impact:** none released (found before the first commit of the module); numbers would have carried the ~1e-9 relative noise
- **Regression test:** tests/unit/test_theory_hardsphere.py::test_regression_D091_eta_cache_key_keeps_relative_precision (failed on all three pinned eta before the fix); tests/property/test_theory_props.py::test_eta_cache_key_is_relative (generalization, D-091 repro pinned with `@example`)
- **Fix:** the key is eta rounded to 15 significant figures (`_eta_cache_key`, relative change <= 5e-15). Afterwards the 20-node interpolant agrees with direct PY solves to < 1e-13 relative (was ~1e-9) and h' is stable to ~3e-9 between 16 and 32 nodes (was ~2e-6)

## D-092 — Incomplete-beta alpha_d loses accuracy at small separation
- **Found:** 2026-11-11, Hypothesis (tests/property/test_theory_props.py::test_alpha_closed_form_matches_incomplete_beta), before the first commit of the module
- **Status:** fixed
- **Where:** src/xla_cco/theory/geometry.py (`_intersection_fraction_beta`; production path of `intersection_fraction` for d >= 4)
- **Symptom:** alpha_d(x) = I_z((d+1)/2, 1/2) with z = 1 - x^2/4 formed in floating point: the rounding of z (~1e-16) is amplified by dI/dz ~ 1/x near z = 1, so the absolute error grows like eps/x at small x
- **Repro:** `_intersection_fraction_beta(1e-5, 1)` differs from the exact 1 - x/2 by 2.1e-13 (shrunk Hypothesis input x = 1e-5, d = 1)
- **Impact:** none released; d <= 3 use the closed forms, d >= 4 (not used by the PY/PHS layer) would carry ~1e-16/x absolute error
- **Regression test:** tests/unit/test_theory_geometry.py::test_regression_D092_beta_form_accurate_at_small_separation (failed at x = 1e-5, 1e-7, 1e-9 before the fix); property generalization with the repro pinned: tests/property/test_theory_props.py::test_alpha_closed_form_matches_incomplete_beta
- **Fix:** for x^2/4 < 1/2 use the complement 1 - I_{x^2/4}(1/2, (d+1)/2), where the argument x^2/4 is formed without cancellation

## D-093 — `compressibility_fixed_k` silent where dp/dn <= 0
- **Found:** 2026-11-11, independent audit of PR #20 (Finding 2)
- **Status:** fixed
- **Where:** src/xla_cco/theory/eos.py (`compressibility_fixed_k`)
- **Symptom:** n T kappa_T = T / (dp/dn) was returned as is. At the gaussian level in d = 3 with chi > 1/3, dp/dn = n + T (1 - 3 chi) vanishes at T_c = n / (3 chi - 1): there round-off gave dp/dn = -8.7e-19 and kappa = -2.06e16 (the docstring promised inf), and above T_c the result was negative (-5.71 at 2 T_c) with no warning. The compressibility relation makes n T kappa_T = S(0+) >= 0, so these values are meaningless (breakdown of the low-T expansion)
- **Repro:** `chi = 0.45; n = c_k(1, 3) / (3 * chi); compressibility_fixed_k(n, n / (3 * chi - 1), d=3, level="gaussian")` -> -2.06e16
- **Impact:** a phase-diagram sweep would plot spurious huge or negative compressibilities instead of masking the unstable region; the phs level (dp/dn >= n + 0.18 T, audit probes) and d <= 2 gaussian are unaffected
- **Regression test:** tests/unit/test_theory_eos.py::test_regression_D093_compressibility_nan_where_unstable
- **Fix:** entries with dp/dn <= 16 eps (n + T) (`DPDN_FLOOR_ULPS`, zero within round-off) or negative are NaN; docstring documents it. Property generalization with the repro pinned: tests/property/test_theory_props.py::test_compressibility_positive_or_nan (regression test failed on the repro before the fix: -2.06e16, -5.71)

## D-094 — Range errors raised AssertionError instead of ValueError
- **Found:** 2026-11-11, independent audit of PR #20 (Finding 3)
- **Status:** fixed
- **Where:** src/xla_cco/theory/eos.py (`_fixed_k_inputs`), src/xla_cco/theory/phs.py (`c_k`)
- **Symptom:** chi = c_K / (n d) underflowing to 0 tripped `assert np.all(chi > 0)`, and c_K = v1 K^d / (2 (2 pi)^d) underflowing to 0 (or overflowing to inf) tripped `assert out > 0`; both are AssertionError, not the documented ValueError, and vanish under `python -O` (then a NaN or inf pressure follows)
- **Repro:** `pressure_fixed_k(1e300, 1.0, d=3, K=1e-100)` -> AssertionError; `c_k(1e-200, 3)` -> AssertionError; found by Hypothesis while generalizing the fix: `pressure_fixed_k(1.8961503816218355e154, 1.0, d=1, level="ideal")` (n^2/2 overflows) -> AssertionError "pressure must be finite"
- **Impact:** error contract only; no wrong number is returned with assertions on
- **Regression test:** tests/unit/test_theory_eos.py::test_regression_D094_out_of_range_inputs_raise_value_error; property generalization with both repros pinned: tests/property/test_theory_props.py::test_extreme_inputs_finite_or_value_error
- **Fix:** `_fixed_k_inputs` raises ValueError when chi underflows to 0; `c_k` raises ValueError when c_K is 0 or not finite (catching the float OverflowError of K**d). The regression test failed with AssertionError before the fix. Pressure and dp/dn that overflow raise ValueError (`_require_finite`); overflow warnings are suppressed where the result is checked

## D-095 — Inverse radial transform prefactor in the chi* closures
- **Found:** 2026-11-14, cross-check of the closure solver against the Monte Carlo O(chi^2) loop coefficients
- **Status:** fixed
- **Where:** experiments/scripts/chi_star_theory.py (local only; experiments/ is untracked)
- **Symptom:** the chi^2 coefficient of S(K+) from the triangle closure was d^2 alpha_d(1)^2 (chain term only) instead of d^2 [alpha_d(1)^2 - 2 T1]; the self-consistent term was missing
- **Repro:** solve the triangle closure at chi = 0.003-0.012 and fit (S(K+) - 1 - d chi alpha_d)/chi^2
- **Impact:** every self-consistent closure result (HNC breakdown points, maximum-entropy edge values) computed before the fix; none was reported
- **Regression test:** `selftest()` round trip: rho FT of the D part of h must return D (fails by a factor (2 pi)^-d before the fix); the file is untracked, so the check is the script's --selftest, not a pytest test
- **Fix:** prefactor (2 d chi / v1)(2 pi)^(d/2) in `Grid.h_of` and `solve_maxent`

## D-096 — MD lane start-up does not scale to N = 8000 in d = 3
- **Found:** 2026-11-18, setting up the N = 8000, d = 3 runs for the slide figures
- **Status:** open (worked around outside the package)
- **Where:** src/xla_cco/dynamics/thermal.py (`harmonic_sample`), src/xla_cco/cli/md.py (`init_lanes`)
- **Symptom:** every lane draws its start from the harmonic ensemble, which builds the dense dN x dN Cartesian Hessian and calls `numpy.linalg.eigh` on the host; at N = 8000, d = 3 that is a 24000 x 24000 matrix (4.6 GB, O(10^14) flops) per lane, and `xla_cco.cli.md` offers no way to start at the ground state instead
- **Repro:** `python -m xla_cco.cli.md --input <N = 8000, d = 3 ground states> ...` (start-up dominates the run)
- **Impact:** large-N canonical runs in d = 3 through the stock CLI; no result is wrong
- **Regression test:** none yet (no fix in the package)
- **Fix:** none in the package. Workaround: experiments/scripts/md_eos_run.py replaces the draw by the ground-state positions (Maxwell-Boltzmann velocities unchanged) and relies on the BAOAB thermostat plus the <Phi>/(M T) gate; a package fix would be a `--start ground-state` option or a draw through the 2M x 2M wave-space matrix K

## D-097 — MD pressure averages the edge cost over a band beyond K
- **Found:** 2026-11-18, resolving the edge insertion average by wavenumber for the density-derivative comparison
- **Status:** fixed 2026-11-19
- **Where:** experiments/scripts/md_eos_plot.py (`edge_estimate`, `pressure_md`)
- **Symptom:** the pressure needs A = <exp(-|rho_q|^2 / V T)> for a wave at k -> K+, but `edge_estimate` pools every tracked wave with K < k < 1.05 K (1.03 K in 3D); in 2D at chi = 0.48, T = 1e-4 the four quarter-bands give -ln(A / T) = -0.68, -0.62, -0.52, -0.47 against the pooled -0.57
- **Repro:** split `edge_x` of analysis_chi0.4800.npz (d2_N4096) by `edge_k_over_K` and evaluate `insertion_average` per band
- **Impact:** sigma from the MD pressure, and the lower panels of md_eos_*_pressure.png, at chi >= 0.42 in 2D (bias 0.05-0.15, larger than the plotted error bars); negligible at chi <= 0.25
- **Regression test:** experiments/tests/test_md_eos_thermo.py (`test_edge_cost_recovers_gaussian_edge`: a cost tilted across the band is recovered at K+, and the pooled value is shown to be biased)
- **Fix:** `md_eos_thermo.edge_cost` splits the tracked waves into four bands and extrapolates the per-band cost linearly to k = K; `pressure_md` uses it and `edge_estimate` is removed

## D-098 — Equilibration gate passes lanes that have not relaxed along the manifold
- **Found:** 2026-11-18, edge structure factor by fifths of the production phase
- **Status:** mitigated 2026-11-19 (detection only)
- **Where:** experiments/slurm/md_eos_gpu.slurm, md_eos_gpu2.slurm, md_eos_gpu3.slurm (run lengths); experiments/scripts/md_eos_analysis.py (no stationarity check)
- **Symptom:** the gate tests <Phi>/(M T), which equilibrates within the stiff directions, but relaxation along the flat directions scales as 1 / T; ln S just beyond K still drifts at T = 1e-6 in every run (2D chi = 0.25: 0.54 to 0.44 over production) and at T = 1e-4 for chi = 0.48 in 2D (-0.46 to -0.61)
- **Repro:** ln of the mean of `edge_x` over each fifth of the records, per temperature
- **Impact:** the T = 1e-6 pressure points of both figure sets and the T = 1e-4 point at chi = 0.48 (2D) are not equilibrium values; the T = 1e-2 results are stationary
- **Regression test:** none yet
- **Fix:** `md_eos_kink.stationary_lanes` excludes lanes whose first and last fifths of the production records differ by more than three blocked standard errors in <beta Phi> or in the edge structure factor; md_eos_plot.py still draws the unrelaxed T = 1e-6 points, and no run has yet been restarted from configurations annealed at higher T

## D-099 — Compressibility route extrapolates S(k) to k = 0 with the wrong small-k form
- **Found:** 2026-11-19, comparing C from k_B T / S(k -> 0) with C from the MD pressure at neighbouring chi
- **Status:** open
- **Where:** experiments/scripts/md_eos_plot.py (`c_md`)
- **Symptom:** `c_md` fits C_k = [T / S(k) - n] / T by a line in (k/K)^2 over k < 0.6 K; in d = 2 at T = 1e-2 the binned C_k falls roughly linearly in k toward k = 0 (chi = 0.40: -1.9 at k < 0.05 K against -0.9 at 0.2-0.3 K), so the intercept is too close to zero (-1.24 against -2.26 +- 0.15 from the pressure route)
- **Repro:** bin (T / s_mean - 1) / T of analysis_chi0.4000.npz (d2_N4096) in k/K and compare with `c_md`
- **Impact:** the open circles of md_eos_*_dpdn.png and md_eos_*_vs_chi.png, and the MD points of md_eos_*_d2pdn2*.png, at chi = 0.35-0.45 in d = 2; a fit a + b q + c q^2 over q < 0.5 gives -1.9, -2.1, -1.0 at chi = 0.40, 0.42, 0.45 but -0.8 +- 0.3 at chi = 0.35, which still disagrees with the pressure route
- **Regression test:** none yet
- **Fix:** none in `c_md`; md_eos_kink.py uses fixed bins of q and the three-term fit instead


## D-100 — md_eos_mixed.py uses the 2D N = 128 table as the small-size reference in any dimension
- **Found:** 2026-11-20, running `md_eos_mixed.py --set d3_N8000` for the first time
- **Status:** open
- **Where:** experiments/scripts/md_eos_mixed.py (`--small` default `flows2d/N128`, `figure_low_t`)
- **Repro:** `md_eos_mixed.py --set d3_N8000` prints "zeros of C in chi, 1e-3, N=128" from a d = 2 table evaluated with d = 3
- **Impact:** the N = 128 curve of md_eos_d3_N8000_d2pdndT_lowT_ti.png is meaningless (file removed); d = 2 figures are unaffected
- **Regression test:** none yet
- **Fix:** none; no small-size d = 3 table exists, so the curve should be skipped when the table's dimension differs from the set's

## D-101 — Error band of md_eos_curvature.py is computed from a two-table model while the curve uses four tables
- **Found:** 2026-11-20, reading `resampled_terms` after the side tables (5e-3, 2e-2) were added to `th.Theory`
- **Status:** open
- **Where:** experiments/scripts/md_eos_curvature.py (`resampled_terms`)
- **Repro:** `resampled_terms` builds `th.Theory(d, fits[0], fits[1])` without `sides`, whereas `__main__` passes `mp.side_fits(...)`
- **Impact:** the shaded band of md_eos_*_d2pdn2*.png omits the errors of the side tables and of the centred temperature term; the central curve is unaffected
- **Regression test:** none yet
- **Fix:** none yet; resample the side tables as well

## D-102 — Long-wave C_q averages 1 / S wave by wave and is biased upward for noisy waves
- **Found:** 2026-11-29, regenerating the d = 1 figures from the complete md_grid/d1_N10000 ensemble (md_eos_maps.py failed with "four isochores or more")
- **Status:** fixed
- **Where:** experiments/scripts/md_eos_kink.py (`c_of_q`, now in md_eos_kink_fit.py)
- **Symptom:** C_q = mean over waves of [T / S(q) - 1] / T is too large by about 1 / (n T) when the time average of a wave holds n independent samples; in d = 1 (N = 10000, slow long waves, n of about 4) c_low was 0.25 / T (19 +- 6 at chi = 0.30, T = 1e-2) and every row exceeded C_SE_MAX
- **Repro:** `kf.c_of_q` on md_grid/d1_N10000/part0/analysis_chi0.3026.npz before the fix; averaging S over the bin before inverting gives 0.57 +- 0.15
- **Impact:** every C from `c_of_q` (md_eos_maps caches, md_eos_crit_plot, md_eos_formula); in d = 2, 3, 4 the shift is below one standard error at T >= 5e-3 (d = 2, chi = 0.37, T = 5e-3: -0.93 to -1.03 +- 0.14); the d = 2 caches were not rebuilt
- **Regression test:** experiments/tests/test_md_eos_kink.py::test_regression_D102_long_wave_c_is_unbiased_for_noisy_waves
- **Fix:** S is averaged over lanes and waves of a bin before inversion, with a jackknife error; the q -> 0 fit uses N_FIT_GROUPS groups of waves treated the same way

## D-103 — test_fit_recovers_a_sharp_kink fails for one drawn case
- **Found:** 2026-11-29, running experiments/tests/test_md_eos_kink.py after D-102
- **Status:** open
- **Where:** experiments/scripts/md_eos_kink_fit.py (`fit_kink`) or the tolerance of the test
- **Repro:** `test_fit_recovers_a_sharp_kink(delta=100.0, x_c=0.0, sign=-1.0, seed=43)`: fitted jump -147.3 against -100, outside the 35 % tolerance
- **Impact:** unknown; the kink amplitude of a fit can be off by 47 % for some noise draws
- **Regression test:** the failing property test itself
- **Fix:** none yet

## D-104: `c_of_q` aborts a whole gather when one run has too few small-q waves (fixed)

- **Found:** 2026-11-30, regeneration job tn-grid-d4 (18656628) failed in `md_eos_maps.py --dim 4 --regather --grid`
- **Where:** experiments/scripts/md_eos_kink_fit.py (`c_of_q`), introduced with the fix of D-102
- **Repro:** a run with fewer than 13 waves below Q_FIT_MAX = 0.5 (d = 4, N = 4096): `AssertionError: enough small-q waves for the fit`
- **Impact:** no d = 4 maps or figures from the complete grid; no wrong numbers
- **Regression test:** `test_regression_D104_few_small_q_waves_give_no_limit_and_no_crash` (failed before, passes after)
- **Fix:** c0 is (nan, nan) with fewer than N_FIT_MIN = 13 waves or fewer than four distinct group wavenumbers (second failure, job 18660616: waves on too few shells, rank-deficient fit; test `test_regression_D104_degenerate_shells_give_no_limit_and_no_crash`); the bins are still returned and `collect` drops non-finite values

## D-105: `edge_cost` raises `LinAlgError` when the tracked waves lie on one shell (fixed)

- **Found:** 2026-11-30, regeneration job tn-grid-d4 (18661509)
- **Where:** experiments/scripts/md_eos_thermo.py (`edge_cost`)
- **Repro:** d = 4, N = 4096, md_grid part0 chi = 0.0325: the 96 tracked waves above K share one |k|, so the weighted line in q - 1 through the bands is singular
- **Impact:** the gather of d = 4 aborted; no wrong numbers. 39 of the 352 d = 4 grid runs have fewer than eight distinct |k| among the tracked waves (two to seven shells); their line fit runs but rests on few shells
- **Regression test:** `test_regression_D105_one_shell_of_edge_waves_gives_no_edge_cost` (failed before, passes after)
- **Fix:** sigma and its error are nan when the tracked waves span no range of q; the pooled value is returned; `collect` drops the non-finite sigma

## D-106: `bare_bridge_integral` wrong inside K in d = 1 (fixed)

- **Found:** 2026-11-30, while extending the reference hypernetted chain to d = 1 and d = 4
- **Where:** experiments/scripts/md_eos_closure.py (`bare_bridge_integral`, d = 1 branch)
- **Repro:** `bare_bridge_integral(1, np.array([0.5]), lower=0.0)` returned (1 - q/2)^2 = 0.5625; the fraction of pairs in the lens within unit distance is (3 - 2q)/4 = 0.5 for q < 1
- **Impact:** none on stored results: the d = 1 branch was only called with q >= 1, where the formula is right; the continuation inside K is needed by the two-loop bridge function in d = 1 (`md_eos_rhnc.bare_bridge`)
- **Regression test:** `test_regression_D106_bridge_integral_inside_K_in_one_dimension` (failed before, passes after)
- **Fix:** (3 - 2q)/4 for q < 1

## D-107: grid readers took the fractional positions `s_last` for absolute ones (fixed)

- **Found:** 2026-11-30, first bridge extraction from the GRID ensemble: S just outside K of order N (9659 in d = 1, 776 in d = 3)
- **Where:** experiments/scripts/md_eos_bridge_extract.py (`load`), experiments/scripts/md_eos_sk_profile.py (`gather_grid`), both written the same day
- **Repro:** any grid analysis file: `s_last` lies in [0, 1) (md_eos_analysis.py stores r_final times the inverse basis); used without the factor L all phases k.x are small
- **Impact:** the outputs of jobs 18683866-8 (md_bridge_grid) and 18683603 (md_eos_sk_profile_grid.npz) were wrong; none was used in a figure; all rerun
- **Regression test:** `test_grid_profiles_pool_runs_of_equal_chi_by_lanes` and `test_grid_run_is_loaded_and_selected_by_its_own_chi` (fractional inputs; the first fails without the factor)
- **Fix:** positions are s_last * L in both readers

## D-108: d = 1 grid runs place K on a lattice wave; rounding decides whether that wave is constrained

- **Found:** 2026-12-02, while enumerating the constrained waves of the grid runs for md_manybody.py
- **Where:** preparation of experiments/trajectories/md_grid/d1_N10000 (the script that sets K was not traced)
- **Repro:** part0/analysis_chi0.0203.npz has K L / 2 pi = 203.0 and M = 202 (the wave m = 203 is in neither the constrained nor the edge set); part0/analysis_chi0.0298.npz has K L / 2 pi = 298.00000000000006 and M = 298. 63 of the 353 runs leave the wave at |k| = K out, 290 constrain it
- **Impact:** chi of the 63 runs is 1/N = 1e-4 below the value in the file name (the stored `chi` is M / (d N), so analyses use the right value); in those runs the first tracked edge wave is at k / K = (M + 2) / (M + 1) and the free wave at |k| = K enters no observable. d = 2, 3, 4 are not affected (no run has a wave within 1e-9 of K)
- **Regression test:** none (not fixed). `md_manybody.reduce_run` takes the wave set that matches the stored M in either case; `test_wave_on_the_radius_is_left_out` covers the half-set
- **Fix:** open; choose K between lattice waves when the d = 1 grid is next prepared

## D-109: `md_eos_pseudogap_states.py` names its output by the grandparent directory, which two sets can share

- **Found:** 2026-12-03, while reusing the script for the grid sets and the T = 1e-4 sets (md_ground_quench.py)
- **Where:** experiments/scripts/md_eos_pseudogap_states.py (`__main__`, `dest = args.out / f"gap_{f.parent.parent.name}_..."`)
- **Repro:** `--sets md_lowT/T1e-4/d2_N4096 md_crit/T1e-4/d2_N4096` gives `gap_T1e-4_chi<tag>.npz` for both sets, and every part of `md_grid/d3_N8000/part*` gives `gap_d3_N8000_chi<tag>.npz`; the second run with a given tag finds the file and is skipped without a message
- **Impact:** none on stored results: the existing spectra (md_gap/d2_N*) came from sets whose grandparent directories differ (md_fine, md_kink, md_eos)
- **Regression test:** none (not fixed). md_ground_quench.py builds its labels from the whole relative path and asserts that they are unique (`sources`)
- **Fix:** open; label by the relative path of the set, as `md_ground_quench.sources` does

## D-110: the edge value S(K+) of `dsweep_peak_analysis.smoother` is negative when a narrow peak lies within the kernel width of K

- **Found:** 2026-12-03, while adding the S(K+) row to sk_peak_chi.png
- **Where:** experiments/scripts/dsweep_peak_analysis.py (`smoother`, `peak_of`: `s_edge = curve[0]`, the local-quadratic regression evaluated at k = K with kernel width 0.04 K)
- **Repro:** d = 1 MD (md_grid/d1_N10000) at chi = 0.470, k_B T = 1e-3: `s_edge` = -10.57 +- 0.08, while the shells in K < k <= 1.1 K average 11.6; also -8.1 at k_B T = 1e-4 and -0.69, -1.11 in the N = 1000 ground states at chi = 0.469, 0.479. S(k) >= 0, so the value is an overshoot of the quadratic fit across the peak at k = pi, which is within 0.1 K of the edge for chi >= 0.45
- **Impact:** the edge value, the contrast S_int - S(K+) and the relative contrast are wrong in d = 1 for chi >= 0.46 (and biased wherever S changes by its own size within 0.04 K of the edge); peak positions are not affected. No stored figure used the edge value in that range before sk_peak_chi.png, which leaves the non-positive values out
- **Regression test:** none (not fixed)
- **Fix:** open; a one-sided estimator that is positive by construction (e.g. a local fit of ln S, or the mean of the first shells beyond K) where the peak is within 2 bw of K

## D-111: `md_ground_analysis.local_fit` raises on a window whose rows share too few values of chi

- **Found:** 2026-12-03, on the first d = 1 run of md_ground_analysis.py (the script was written the same day and had only run in d = 3 and 4)
- **Where:** experiments/scripts/md_ground_analysis.py (`local_fit`: the window was accepted on its number of rows alone)
- **Repro:** `local_fit(x, y, se, at=[0.3], half=0.05, degree=2)` with four rows at x = 0.30, 0.30, 0.31, 0.31 raises `numpy.linalg.LinAlgError: Singular matrix`; the insertion-cost rows of d = 1 hold the same chi at 1e-4 and 1e-3, and a window of half-width 0.02 can hold four rows at two chi
- **Impact:** `md_ground_analysis.py --dim 1` stopped before writing its summary; no stored result was affected
- **Regression test:** `test_regression_D111_local_fit_needs_distinct_abscissae` (fails without the fix: LinAlgError, or a finite fit of an undetermined polynomial)
- **Fix:** a window is fitted only if it holds degree + 2 rows and degree + 1 distinct x; otherwise the row is nan


## D-112: `md_wave_parity.load_states` assumed one temperature per run file

- **Found:** 2026-12-03, on the first GPU run of md_wave_parity.py (written the same day)
- **Where:** experiments/scripts/md_wave_parity.py (`load_states`: `assert np.allclose(temps, temps[0])`)
- **Repro:** `load_states("experiments/trajectories/md_grid/d3_N8000/part0/analysis_chi0.1001.npz")` raises `AssertionError: ... one temperature`; 16 values of chi of every grid hold a ladder of temperatures in one file, one lane each
- **Impact:** array task 0 of job 18924812 stopped after two runs; the two files it had written (scalar `temp`) were deleted and no result used them
- **Regression test:** `test_regression_D112_load_states_keeps_every_temperature` (the first version failed in the job with the assertion above)
- **Fix:** `load_states` returns the temperature of every finished lane and the output stores `temp` per state

## D-113: the "long-wave" C of the maps and of `md_eos_mixed_plot.py` is an average over q < 0.3 K, not the limit q -> 0

- **Found:** 2026-12-04, while comparing the per-run (dp/dn)_T with the ground-state prediction (md_pressure_temperature.py)
- **Where:** experiments/scripts/md_eos_maps.py (`KEYS`, `gather`: `c_low`), experiments/scripts/md_eos_mixed_plot.py (panel (a) and the differences of panel (b)), `--route longwave` of md_eos_phase_tn_plot.py; `c_low` is the mean of C_q = [T / S(q) - 1] / T over the constrained waves with q < 0.3 K (md_eos_kink_fit.c_of_q), documented in those scripts as (T / S(k -> 0) - 1) / T
- **Repro:** `md_pressure_temperature.py --dim 2`, then compare `c0` (the q -> 0 extrapolation of the same runs) with `c_low` in md_pressure_temperature_d2_points.npz: for 0.34 <= chi <= 0.46 the mean of c0 - c_low is -0.77 +- 0.05 at k_B T = 1e-2 v_0 n (11 runs), -0.50 +- 0.06 at 3e-2, -0.37 +- 0.04 at 5e-2 and -0.14 +- 0.02 at 1e-1; for chi <= 0.30 it is within 0.04 of zero at 3e-2 and above
- **Impact:** for chi > 1/3 in d = 2 the plotted C understates the magnitude of the negative (dp/dn)_T - v_0 n by up to 0.8 (C_q depends on q there), e.g. chi = 0.389, tau = 3e-2: -0.68 +- 0.02 (q < 0.3 K) against -1.30 +- 0.05 (q -> 0); the pressure route (`cp`, `mp`) and the zeros quoted from it are not affected; at the first minimum of C against chi at k_B T = 1e-2 v_0 n the two differ in every dimension: -0.40 +- 0.05 (q < 0.3 K) against -1.10 +- 0.32 (q -> 0) in d = 1, -1.18 +- 0.06 against -2.13 +- 0.22 in d = 2, +0.07 +- 0.01 against -0.24 +- 0.05 in d = 3 (the q < 0.3 K average shows no negative C there), +0.28 +- 0.06 against -0.35 +- 0.29 in d = 4
- **Regression test:** none yet
- **Fix:** open (use `c0`, at the price of errors two to three times larger, or state the q-range in the labels)

## D-114: `md_eos_identity.edge_parts` raises on a run whose edge waves share one shell

- **Found:** 2026-12-04, in the batch reduction of d = 4 for md_eos_identity_corr.py (job 18985014, task 4)
- **Where:** experiments/scripts/md_eos_identity.py (`edge_parts`: the weighted line over the N_BANDS bands of q - 1)
- **Repro:** `edge_parts(x, np.full(96, 1.0102), 1e-2, rng)` raises `numpy.linalg.LinAlgError: Singular matrix`; the run md_grid/d4_N4096/part0/analysis_chi0.0298.npz (chi = 0.0325, 96 edge waves, one value of |k|) is the only one of the 408 files of d = 4 with this property
- **Impact:** the whole reduction of d = 4 stopped with no output; no figure used a wrong value
- **Regression test:** `test_regression_D114_edge_parts_on_a_single_shell` (failed with the error above before the fix)
- **Fix:** when every band has the same q, `edge_parts` returns the weighted mean over the bands, i.e. the value at that shell, instead of fitting a line

## D-115: in d = 1 the ground-state S(K+) behind the general treatment disagrees with the MD cost of the edge wave at chi <= 0.12

- **Found:** 2026-12-04, when the random-phase and mean-field curves were added to md_pressure_temperature_plot.py
- **Where:** experiments/overleaf/slides/figures/md_ground_summary_d1.npz (`gs_edge`, the mean of S over K < k <= 1.03 K of the 8 states per chi quenched from MD at k_B T = 1e-4; md_ground_analysis.py), read by `md_pressure_temperature.ground_cost`
- **Repro:** `gs_edge` of d = 1 is 5.62 +- 0.37 at chi = 0.100, 3.73 +- 0.35 at 0.109, 2.94 +- 0.38 at 0.120 and 1.54 +- 0.10 at 0.140, whereas the MD pressure at chi = 0.100 follows ln S(K+) = 0: the mean |y - y_theory| over the 4 temperatures with tau <= 1e-2 is 0.178 for the general treatment and 0.017 for the random-phase approximation
- **Impact:** the solid line of md_pressure_temperature_d1.png at chi = 0.100 lies 0.18 below the MD points; whether the quenched states, the edge window (few wavevectors in d = 1) or the identification of the cost with ln of the mean of S is at fault is not established; d = 2 to 4 are not affected (mean deviation 0.022 to 0.024)
- **Cause (2026-12-07):** the d = 1 MD runs at k_B T = 1e-4 v_0 n are not stationary at the waves just beyond K. In md_grid/d1_N10000 at chi = 0.100 the mean of |rho_q|^2 / N over the 10 tracked waves with K < q <= 1.01 K (`edge_x`) falls through the recorded window (t = 2010 to 6000, 8 lanes) as 38.8, 33.0, 28.1, 24.0, 20.8, 17.8, 15.1, 12.9 in eight successive blocks, a relaxation time of about 3000 time units for S - 1; at 1e-3 and 1e-2 it is stationary at 1.0 to 1.1. The lanes start from Poisson/L-BFGS ground states, which carry a narrow maximum of S(k) at K+; at 1e-4 that maximum has not relaxed, and the ground states quenched from the final configurations inherit it (S = 12.1 for K < k <= 1.01 K, 2.4 to 1.03 K, 1.3 to 1.1 K; the window of `gs_edge` averages these to 5.6). The ratio of the first to the last block exceeds 1.3 (either way) in 32 of the 37 d = 1 runs at 1e-4 with 0.095 < chi < 0.5 (median 2.4), in 1 of 31 at 1e-3, and at 1e-4 in 1 of 55 runs in d = 2 and in none of 35 in d = 3 or d = 4. `status` and `equil_gate` do not flag these runs: they test the constrained waves only
- **Scope:** every d = 1 quantity taken from the MD at 1e-4 or from the ground states quenched from it: `gs_edge` and the general treatment built on it (md_pressure_temperature*_d1.png, the d = 1 ground-state C_0), and the d = 1 ground-state and 1e-4 series of md_eos_mixed_edge.png, md_eos_mixed_peak.png and md_eos_mixed_g2.png
- **Regression test:** none yet
- **Fix:** partial (2026-12-07). The d = 1 ground states were quenched again from the MD at k_B T = 1e-3 v_0 n (31 values of chi, experiments/trajectories/md_ground_T1e-3/d1; `md_ground_edge.py` writes their S(K+) to md_ground_edge_d1_T1e-03.npz), and md_pressure_temperature_plot.py, md_pressure_temperature_phs_plot.py and md_pressure_derivative_phs_plot.py read that file in d = 1 (`REQUENCHED`). S(K+) at chi = 0.100 is now 1.10 +- 0.09 (5.62 before), flat over K < k <= 1.3 K, and the mean |y - y_theory| of the general treatment at chi = 0.100 is within the symbols at every temperature except 1e-4, whose MD value is itself from a run that is not stationary. Still open: the other d = 1 figures listed under Scope read the states quenched from 1e-4; the d = 1 MD below 1e-3 (also 7, 4 and 2 of 16 runs at 2e-4, 3e-4 and 5e-4 drift by more than a factor 1.3) needs runs to t of order 2e4, and a stationarity test on `edge_x`

## D-116: the lobes of h in `md_eos_h_features_plot.features` began at the zero of the raw curve, not of the smoothed one

- **Found:** 2026-12-07, while tabulating the lobes of h = g_2 - 1 for md_eos_h_lobes_plot.py
- **Where:** experiments/scripts/md_eos_h_features_plot.py (`features`: `lobes(mid, smooth(h), zero, ...)` with `zero = first_zero(mid, h)`); the lobes are those of the smoothed h, but the search began at the first zero of the unsmoothed h
- **Repro:** `features(MID, EDGES, 1 - 0.5 exp(-x / 4) cos(0.859375 x - 0.4), noise)` on bins of width 0.2 gave a decay length of 6.4 for noise = 1e-4 (a first "lobe" of size 0.003 from the bin after the zero, where the smoothed curve is still negative) and nan for noise = 5e-3 (that lobe is below `AMP_Z` errors, so the list of lobes ended at once); the length of the curve is 4.0
- **Impact:** panel (e), the decay length xi K, of the first md_eos_h_features_d2.png (2026-12-07) held spurious values near 20 at chi < 0.25, e.g. ground states 22.7 at chi = 0.160, 19.8 at 0.191, 23.0 at 0.201 and 16.9 at 0.230, and MD at k_B T = 1e-2 v_0 n 18.2 at chi = 0.141, 17.7 at 0.180 and 17.1 at 0.201; three runs at 1e-2 had no length. After the fix these are 11.3, 10.4, 10.9, 9.6 and 10.3, 10.4, 9.3, every run has a length, and no value exceeds 15 except one (23.1 at chi = 0.375, 1e-2, where the lobes reorganise). Panels (a) to (d) do not use the lobes and are unchanged. The figure and its JSON were regenerated
- **Regression test:** `test_regression_D116_lobes_start_at_the_zero_of_the_smoothed_curve` (failed with 6.4 and nan before the fix)
- **Fix:** `features` and `md_eos_h_lobes_plot.extrema` begin the lobes at the first zero of the smoothed curve

## D-117: the grid MD batch script can run on a shared GPU slice and then exceeds its time limit

- **Found:** 2026-12-09, checking the excess-decay-rate campaign (jobs onset-d3a/b/c, onset-d2a/b): every TIMEOUT of d = 3 was on della-l01g3, g5, g9, g10 or g11
- **Where:** experiments/slurm/md_grid_xla_gpu.slurm (`#SBATCH --gres=gpu:1` with no constraint)
- **Repro:** `sacct -j 19219383,19219582,19219631 -X --format=State,Elapsed,NodeList`: 13 tasks COMPLETED in 1 h 45 min to 2 h 01 min on nodes with gres `gpu:a100` (feature `nomig`); 10 tasks TIMEOUT at the 3 h 10 min limit on nodes with gres `gpu:3g.40gb` (a 3/7 slice of an A100). The limit was 1.5 times the whole-GPU run time, as the header of the script prescribes
- **Impact:** 32.6 GPU-h spent on d = 3 tasks that hit the limit; no wrong number, and no work lost: an interrupted run resumes from its checkpoint. The same campaign's d = 2, N = 16384 tasks also timed out, but for a different reason: their limit (1 h 45 min) was set without a timed run and is below the whole-GPU run time of about 2.8 h (a mistake of the submission, not of the script)
- **Regression test:** experiments/tests/test_slurm_scripts.py::test_regression_D117_grid_runs_request_a_whole_gpu (failed before the fix)
- **Fix:** `#SBATCH --constraint=nomig` in the script; the pending tasks of the three d = 3 arrays were given the same feature with `scontrol update`. The other GPU batch scripts of experiments/slurm (37 of them) still carry no constraint

## D-118: an isochore of the maps takes the first row within tolerance, not its own runs

- **Found:** 2026-12-09, preparing md_eos_maps.py to read the runs of the excess-decay-rate campaign (three sets of states at one chi and temperature, and chi spaced by 0.002 to 0.005)
- **Where:** experiments/scripts/md_eos_maps.py (`isochore_rows`: `np.unique(r[:, 1], return_index=True)` on the rows within CHI_TOL = 2e-3, which are sorted by chi); experiments/scripts/md_eos_phase_lines.py (`on_isochores`: the same lines; `isochores`: `if s.shape[0] == 1 and v.shape[0] == 1`)
- **Repro:** in the caches md_eos_maps_d<d>_points.npz of 2026-11-23 and 2026-11-30, the number of (isochore, temperature) pairs with two rows or more within CHI_TOL is 2 in d = 1, 14 in d = 2, 3 in d = 3 and 52 in d = 4. In 3 of them (d = 1: 2, d = 3: 1) the first row is a run at a lower chi and not the isochore's own; in the others it is one of several independent runs of the state point (all 78 duplicated state points of d = 2, 3, 4 hold different values). `isochores` drops each such temperature from the cubic that locates the density maximum
- **Impact:** the surfaces sigma, u and C behind md_eos_maps_d<d>.npz used one run where two or more exist (larger errors than necessary, and in 3 cases a value from a chi up to 2e-3 away); the density maxima of md_eos_phase_d<d>_lines.npz were fitted without up to 52 state points (d = 4). Measured on the stored rows (check run of 2026-12-09, same caches, fixed scripts): the colour range of the map of the mixed derivative (colour_half_range of md_eos_mixed_map_d<d>_summary.json) changes by 2e-10, 7e-4, 1e-4 and 1e-3 of its value in d = 1, 2, 3, 4; the density-maximum temperatures move by at most 8e-5 (d = 1), 0 (d = 2), 1.5e-4 (d = 3) and 1.9e-3 (d = 4, chi = 0.3326: 0.1141 to 0.1122, twice the old error; the other nine by at most 5e-4), and the number of maxima found is unchanged (27, 21, 11, 10). Every figure drawn from these two files is affected in principle (md_eos_phase_tn_d<d>.png, md_eos_mixed_map_d<d>.png, md_eos_mixed_d<d>.png). The campaign's runs would have made it worse: every one of their state points repeats or neighbours an isochore
- **Regression test:** experiments/tests/test_md_eos_maps.py::test_regression_D118_isochore_takes_its_own_runs_pooled; experiments/tests/test_md_eos_phase_lines.py::test_regression_D118_surface_rows_are_the_isochores_own and ::test_regression_D118_lines_keep_a_temperature_with_several_runs (all three failed before the fix)
- **Fix:** `md_eos_maps.own_rows` gives one row per temperature: the rows nearest to the isochore in chi, pooled with inverse-variance weights and an error scaled up when they scatter by more than their errors (`pool_runs`); the three functions use it. The stored maps and lines are not yet rebuilt

## D-119: the zero of the g_2(0) series is not found when it is a double root

- **Found:** 2026-12-09, writing the Hypothesis test of the root finder of experiments/scripts/md_eos_core_onset_loops.py, which first copied the selection of `md_eos_core_onset.series_zero`
- **Where:** experiments/scripts/md_eos_core_onset.py (`series_zero`: `roots.real[(np.abs(roots.imag) < 1e-9) & (roots.real > 0.0)]`)
- **Repro:** `np.polynomial.polynomial.polyroots` of (x - 1)^2 (x + 1) returns the pair 1 -+ 1.3e-8 i (the square root of the rounding error), which the tolerance 1e-9 rejects; the function then returns nan although the polynomial vanishes at x = 1. Hypothesis found the case a = b = 1 of (1 - x / a)(1 - x / b)(1 + x).
- **Impact:** none on stored numbers: the series of d = 1 to 4 at orders 1 to 3 have simple roots or none (zeros 0.2500, 0.3531, 0.3530 in d = 2 are unchanged to all printed digits). A series tuned to touch zero (the marginal case between "a zero" and "no zero", as between d = 2 and d = 3 at second order) would have been reported as having no zero.
- **Regression test:** experiments/tests/test_md_eos_core_onset.py::test_regression_D119_double_root_is_a_root and experiments/tests/test_md_eos_core_onset_loops.py::test_regression_D119_double_root_is_a_root (the property test with the same selection failed at a = b = 1 before the fix; both pin that case with `@example`)
- **Fix:** `md_eos_core_onset.lowest_root` and `md_eos_core_onset_loops._lowest` accept a root as real when its imaginary part is below IMAG_TOL = 1e-6 relative to max(1, |root|); `series_zero`, `first_root` and `pade_root` use them.

## D-120: the bridge tables of the fourth-order series carry an interpolation error that is not in the quoted precision

- **Found:** 2026-12-09, regenerating the fourth order of g_2(0) with the general bridge code (experiments/scripts/md_eos_core_onset_bridge.py, md_eos_core_onset_fifth.py) as the first validation step of the fifth-order calculation
- **Where:** experiments/scripts/md_eos_core_onset_loops.py (`orders`: `np.interp(q, tl.Q_TABLE, table, right=0.0)` on the 41 points of `tl.Q_TABLE` beyond K, each a Monte Carlo value of `cl.bare_bridge_integral` from 1e6 samples; `bridge_sums` with `BIN = 0.025`, whose bin means `orders` places at the bin centres and joins linearly)
- **Repro:** the estimate (h^2 / 12) 2 d^2 int b_3'' q^(d-1) dq of the interpolation error of c_3, with b_3'' from a polynomial fit of the stored table, is -0.0016 in d = 2 and -0.0072 in d = 3 (h = 0.025); the noise of the points is 4e-4 (d = 2) and 1.4e-3 (d = 3) rms in b_3. With b_3 from 3.2e9 samples in bins of 0.005 (jobs 19287209 and 19287211) the recursion gives c_3 = -0.0024(2) in d = 2 and -2.8850(10) in d = 3, against the stored -0.0050 and -2.8871. For the three-loop table the estimate (h^2 / 8) 2 d^2 int b_4'' q^(d-1) dq is -0.004 (d = 2) and -0.02 (d = 3), against statistical errors of 0.008 and 0.032 of c_4
- **Impact:** md_eos_core_onset_loops_d2_summary.json and _d3_summary.json, Tables II and IV of experiments/reports/core_onset/report.tex, and the two figures md_eos_core_onset_orders_d<d>.png. c_3 in d = 2 is quoted as -0.0050 where the value is -0.0024(2) (the earlier independent value 64 J = -0.0058(27) covers both); the third-order zero moves from 0.35299 to 0.35306 (d = 2) and from 0.28491 to 0.28494 (d = 3). At fourth order every change is inside the quoted error: c_4 0.060(8) to 0.051(7) and zero 0.35355(8) to 0.35354(7) in d = 2; c_4 0.07(3) to 0.06(4) and zero 0.2853(2) to 0.2853(2) in d = 3; kappa_4 -0.120(3) to -0.116(3) and -1.016(9) to -1.004(13). No conclusion of the report changes
- **Regression test:** experiments/tests/test_md_eos_core_onset_loops.py::test_regression_D120_orders_take_the_two_loop_table (failed with a TypeError before the fix: `orders` had no input for the two-loop table) and ::test_regression_D120_stored_third_order_uses_the_fine_tables (failed with c_3 = -0.0050 against -0.0024 in d = 2 before the rebuild)
- **Fix:** `md_eos_core_onset_loops.orders` takes the two-loop table as the argument `b3` and places both tables with `on_grid`; `--combine` reads the sets bridge_o2_d<d>_*.npz (3.2e9 samples) and bridge_o3_d<d>_*.npz (6.4e8 samples per term in d = 2, 6.4e9 in d = 3) that md_eos_core_onset_fifth.py draws in bins of 0.005 (`md_eos_core_onset_bridge.BIN`; error of a table about BIN^2 f'' / 8, 25 times smaller). Without `b3` the function still interpolates the 41 coarse points, which its docstring marks as a check only; the module's own sampler in bins of 0.025 is kept as an independent check of b_4 and is no longer read by `--combine`. Rebuilt on 2026-12-09: md_eos_core_onset_loops_d2/_d3 (.npz, _summary.json), md_eos_core_onset_orders_d2/_d3 (.png, _summary.json), and Secs. IV and VII with Tables II and IV of the report. The eight earlier files are kept in experiments/trajectories/core_onset/before_D120/

## D-121: a Pade zero of the g_2(0) series that is cancelled by a pole is reported as a zero

- **Found:** 2026-12-09, adding the Pade zeros to the summary of experiments/scripts/md_eos_core_onset_fifth.py: the d = 1 series through fifth order gave 0.034 for the [4/1] approximant, where g_2(0) is 0.93
- **Where:** experiments/scripts/md_eos_core_onset_loops.py (`pade_root`: `p, _ = interpolate.pade(coefs, denominator)`, then the lowest positive root of `p`)
- **Repro:** `pade_root([1, -2, 0.5, 0.05555, -0.00033, -0.00977], 1)` returned 0.0338. The fourth coefficient is zero within its error, so that the denominator 1 - (c_5 / c_4) chi has its root at c_4 / c_5 = 0.034 and the numerator a root at the same place (a zero-pole pair that cancels)
- **Impact:** none on stored numbers: the [3/1] and [2/2] zeros of md_eos_core_onset_loops_d2_summary.json (0.3531, 0.3536) and _d3_summary.json (0.2853, 0.2857) are unchanged by the fix to all digits. Only the d = 1 fifth-order summary, written the same day, held the spurious value
- **Regression test:** experiments/tests/test_md_eos_core_onset_loops.py::test_regression_D121_pade_zero_cancelled_by_a_pole (failed with 0.0338 before the fix); property test `test_pade_root_skips_a_cancelled_pair`
- **Fix:** `pade_root` discards a root of the numerator that lies within POLE_TOL = 0.05 (relative) of a root of the denominator

## D-122: the start check of `sequential_relax` at `m_start > 0` used the tolerance the minimiser stops at

- **Found:** 2026-12-11, independent review of experiments/scripts/sequential_groundstates.py, which calls `sequential_relax` once per segment of 50 steps with `m_start` equal to the count reached (784 re-checks with a segment of one step)
- **Where:** src/xla_cco/minimize/sequential.py (`sequential_relax`: starts rejected unless their energy on the first `m_start` wavevectors is below `settings.lbfgs.energy_tol`); the same comparison in src/xla_cco/cli/sequential.py (`_fresh_state`) for `--m-start` and `--chi-start`
- **Repro:** the minimiser stops at the first energy below the tolerance, so accepted states sit just below it: at tol = 1e-20 the stored energies reach 0.9926 tol (0.995 tol in a second set of runs) and 3.7 % of them exceed 0.9 tol. Re-evaluating a stored state at another padded capacity or batch shape changes Phi by up to 4.4e-5 relative (rounding of a sum of N unit phases that cancels to 1e-10). A state inside that margin raises `ValueError` on the next call, and again on every restart. No failure occurred in the 784 re-checks; the measured margins give about 1.6e-5 per member and segment
- **Impact:** none on stored data: no production run existed. A run of 10 to 100 members at N = 4096 (about 130 segments) would have stopped for good with a probability of a few percent to about 20 %
- **Regression test:** tests/unit/test_sequential.py::test_regression_D122_start_within_rounding_of_tol_is_accepted (raised `ValueError` at 1 + 4.4e-5 times the tolerance before the fix); property test `test_start_slack_property` with `@example` at 1 + 4.4e-5, 0.9926 and `START_SLACK`; tests/integration/test_sequential_cli.py start-check tests for the command line
- **Fix:** module constant `START_SLACK = 10.0`; a start is accepted when its energy is below `START_SLACK * energy_tol` (non-ground-state starts lie at 2e18 tol or more); a member still advances only with energy below the tolerance. The command line imports the constant (`check_start_energies`)

## D-123: settings of `sequential_relax` that fail at the first retry were accepted at the start

- **Found:** 2026-12-11, by two independent reviews (the driver's, and the command line's through `--seed -1`)
- **Where:** src/xla_cco/minimize/sequential.py (`_check_settings`)
- **Repro:** `SequentialSettings(seed=-1)` ran until the first failed step and then raised NumPy's `ValueError` from `default_rng([seed, member, m, attempt])`; `kick=inf` raised an `AssertionError` at the same point. In the command line two segments had been saved by then
- **Impact:** none on stored data; a long run with such a setting would have been lost at its first retry
- **Regression test:** tests/unit/test_sequential.py::test_regression_D123_bad_settings_are_rejected_before_the_first_step (16 cases; neither `energy_fn` nor `relax_fn` is called)
- **Fix:** `_check_settings` runs first in `sequential_relax` and raises `ValueError` for an energy tolerance that is not finite and positive, a seed or retry count that is not an integer >= 0, a kick that is not finite and positive, and a kick growth that is not finite and >= 1; the ranges are in the `SequentialSettings` docstring

## D-124: the restart state of `xla_cco.cli.sequential` claimed path frames that were not on disk

- **Found:** 2026-12-11, independent reviews of src/xla_cco/cli/sequential.py with hard kills (`os._exit`, SIGKILL) of a subprocess
- **Where:** src/xla_cco/cli/sequential.py (`_save`, `_open_paths`); src/xla_cco/io/trajstore.py (`TrajectoryWriter`, which had no flush and always opened its frame file with "wb")
- **Repro:** (i) run with the default `--full-path 0`, kill after a save: the frames were in the 256 KiB write buffer, the frame file had 0 bytes, and `--resume` refused with "fewer than the N saved frames". (ii) After the first fix (flush before the state is written): kill, resume, kill the resumed run before its first save: the resumed run had reopened the frame file with "wb" and re-appended the saved frames from memory, so the file was empty again and the frames of all earlier legs were lost
- **Impact:** none on stored data: no production run existed. Every run stopped by a time limit would have been impossible to resume with its path
- **Regression test:** tests/integration/test_sequential_cli.py::test_regression_D124_resume_after_a_hard_kill (two kill points) and ::test_regression_D124_resume_after_a_kill_during_a_resumed_run (both refused before the fixes); tests/unit/test_trajstore.py tests of `flush` and `keep_frames` with a Hypothesis comparison against a single-session write
- **Fix:** `TrajectoryWriter.flush()` (flush and fsync) and the keyword `keep_frames` (continue an existing frame file: cut it to k whole frames and append after them); `_save` flushes every path writer before `S_state.npz` is written; a resumed run reopens each path with `keep_frames` equal to the frames the state records and rewrites nothing. Eight kill sequences, with up to three kills, resume to outputs bitwise equal to an uninterrupted run

## D-125: a resumed run of `sequential_groundstates.py` accepted the state of another run

- **Found:** 2026-12-11, independent review of experiments/scripts/sequential_groundstates.py (two jobs in one output folder)
- **Where:** experiments/scripts/sequential_groundstates.py (`load_steps` compared only the stored counts with the schedule; the file names `seq_steps.npz` and `ens_chi<tag>.npz` carried no range of starts); experiments/slurm/sequential_gs_gpu.slurm (output folder fixed)
- **Repro:** `--first 0 --states 2`, then `--first 4 --states 2` with the same `--out`: the second job continued the first one's members; its `seq_state4.npz` had `s0` of start 4 and the frames of start 0, and `ens_chi0.2000.npz` labelled the members [4, 5] while holding starts 0 and 1. A different `--states` gave a bare `AssertionError`
- **Impact:** none on stored data: no production run existed. Ensembles built by splitting the starts over jobs, which is how the script is meant to be used, would have been mislabelled without an error
- **Regression test:** experiments/tests/test_sequential_groundstates.py::test_regression_D125_jobs_of_disjoint_starts_do_not_mix and ::test_regression_D125_resume_with_another_option_is_refused (15 options); both failed before the fix (shown against the pre-fix behaviour injected as a mutant, since the tests were renamed after the fix)
- **Fix:** 17 identity fields (`n`, `d`, `first`, `states`, `path_member`, `chi_max`, `chi_start`, `schedule`, `stride`, `checkpoints`, `schedule_counts`, `seed`, `retries`, `kick`, `energy_tol`, `chunk_iters`, `k_fixed`) are stored in the state and path files and compared on resume, with a `ValueError` naming the first that differs; the state and ensemble files are named `seq_steps_f<first>_n<states>.npz` and `ens_chi<tag>_f<first>_n<states>.npz`; the SLURM file takes `OUT`; files are written through `<name>.npz.part`, which no reader's pattern matches

## D-126: `TrajectoryWriter.close` leaked the frame file when it rejected its arguments

- **Found:** 2026-12-11, running tests/unit/test_trajstore.py with `-W error` while adding `flush`; present at commit f61127f
- **Where:** src/xla_cco/io/trajstore.py (`TrajectoryWriter.close`: the arguments were validated before `self._fh.close()`)
- **Repro:** `TrajectoryWriter(prefix, 2, 2)`, one `append`, then `close` with metadata that fails validation: the exception leaves the handle open with the frames unflushed (0 bytes on disk) and Python reports a `ResourceWarning` when the writer is collected; `test_writer_rejects_bad_input` fails under `-W error`
- **Impact:** an unclosed file and unflushed frames after a rejected `close`; no stored trajectory is affected, since a rejected `close` writes no `.npz`
- **Regression test:** tests/unit/test_trajstore.py::test_regression_D126_close_releases_the_frame_file_when_it_raises (0 bytes against 96 before the fix)
- **Fix:** `close` closes the frame file before it validates; a second `close` with valid arguments still writes the arrays and metadata

## D-127: a refused start check of `xla_cco.cli.sequential` truncated an earlier run's path frames

- **Found:** 2026-12-11, independent review of src/xla_cco/cli/sequential.py (Task 4 review, Minor 1)
- **Where:** src/xla_cco/cli/sequential.py (`run`: the path writers were opened before `sequential_relax` checked the starts at `m_start > 0`)
- **Repro:** finish a run under prefix S, then run again under S with `--chi-start` and starts that are not ground states there: the run exits with status 1, but `S_path0.positions.f64` has been reopened with "wb" (0 bytes) and the handle is left open (`ResourceWarning` under `-W error`)
- **Impact:** none on stored data: no production run existed. The frames of the earlier run's path would have been lost
- **Regression test:** tests/integration/test_sequential_cli.py::test_regression_D127_failed_start_check_leaves_an_earlier_run_untouched (two cases; renamed after the fix, and shown to fail with the writers opened before the start check injected as a mutant)
- **Fix:** the starts are checked (`check_start_energies`) before any output file is opened; every writer is closed in a `finally`

## D-128: checkpoints and targets of a sequential run mapped chi to different counts

- **Found:** 2026-12-11, whole-branch review of the sequential-constraint feature (seam between the command line, the experiments driver and the comparison script)
- **Where:** src/xla_cco/cli/sequential.py and experiments/scripts/sequential_groundstates.py (checkpoint mapping: the largest shell end m with `chi_from_count(m, N, d) <= C`; target: the number of wavevectors with |k| < K(C)); experiments/scripts/sequential_compare_plot.py (no check of the counts of the two ensembles)
- **Repro:** N = 400, d = 2: a checkpoint at chi = 0.20 held 158 constraints and one at 0.45 held 358, where a direct quench (and a run with that target) holds 162 and 362; N = 125, d = 3, chi = 0.40: 128 against 152. The missing shell sits at k / K = 1.0025 to 1.0033, inside the first S(k) bin beyond K. At N = 1024, d = 2, chi = 0.6 the command line refused a checkpoint at the target chi that the driver accepted
- **Impact:** none on stored data: no production run existed. The planned comparison of sequential and direct ensembles at equal chi would have compared ensembles with different constraint sets without a warning
- **Regression test:** tests/integration/test_sequential_cli.py::test_regression_D128_checkpoint_count_equals_the_target_count_at_the_same_chi and experiments/tests/test_sequential_groundstates.py::test_regression_D128_checkpoint_count_equals_the_target_count_at_the_same_chi (both failed before the fix); `test_driver_and_command_line_map_chi_alike`; unit and property tests of `count_at_chi` against `enumerate_kvectors`
- **Fix:** `xla_cco.count_at_chi(box, kset, chi, n_particles)` (src/xla_cco/minimize/constraints.py), the number of wavevectors with |k| < K(chi), used for the target and every checkpoint by the command line and the driver; `sequential_compare_plot.py` refuses files whose counts differ, drops members above `--energy-tol` and pools several files per side

## D-129: a fresh run of `xla_cco.cli.sequential` left an earlier run's outputs under the same prefix

- **Found:** 2026-12-11, whole-branch review of the sequential-constraint feature
- **Where:** src/xla_cco/cli/sequential.py (`run` without `--resume`)
- **Repro:** a run under prefix S in which members reach the target writes `S_Success.ConfigPack`; a second run under S with other `--retries` or `--kick` in which no member reaches the target writes no Success pack, so the first run's pack remains next to the second run's log, as do checkpoint and path files the second run does not rewrite
- **Impact:** none on stored data: no production run existed. Above chi = 1/2, where reruns with other retry settings are the expected workflow, a stale Success pack would have passed for the new result
- **Regression test:** tests/integration/test_sequential_cli.py::test_regression_D129_fresh_run_over_an_existing_prefix_is_refused (three cases; every earlier file byte-identical afterwards)
- **Fix:** without `--resume`, a run refuses with `ValueError` (naming the file, and pointing to `--resume` or another prefix) when `S_state.npz` or `S_log.json` exists, before anything is written

## D-130: the property test of `count_at_chi` drew a chi that underflowed to zero

- **Found:** 2026-12-11, CI run of the sequential-constraint branch (Hypothesis profile `ci`)
- **Where:** tests/property/test_constraints_props.py (`test_count_at_chi_equals_direct_enumeration`: `frac` drawn from (0, 1], used as `count_at_chi(box, kset, frac * chi, n)`)
- **Repro:** case = (Box([[2.0]]), N = 2), chi = 0.5, reach = 2.0, frac = 5e-324: `frac * chi` is 0.0 and `count_at_chi` raises `ValueError: chi must be positive, got 0.0`, its documented behaviour
- **Impact:** a failing CI run; no effect on the library or on data
- **Regression test:** the same test, with the repro's case pinned by `@example` at the new smallest fraction (frac = 1e-6); with frac = 5e-324 pinned, the test fails as in CI (an explicit example bypasses the strategy, so the pinned value is the new bound, not the old repro)
- **Fix:** `frac` is drawn from [1e-6, 1], so `frac * chi` stays a positive normal float for every chi the test draws

## D-131: the trail of the looped film dropped the end curves when the marker was rounded short of a turn

- **Found:** 2026-12-11, test run before committing the experiments scripts (`test_trail_fades_behind_the_marker_of_a_loop`, seed = 109, lo = 0.1, span = 0.05, at = 0, falling)
- **Where:** experiments/scripts/md_eos_overview_film.py (`trail`: `np.where(x <= at, ...)`)
- **Repro:** lim = (0.1, 0.1 + 0.05), marker at 2 * 0.1 + 0.05 - 0.1 (lim[1] up to rounding, so `at` = 0.9999999999999998), rising, a curve at lim[1] + 2.5e-4 (inside `CHI_TOL` = 5e-4, so `x` is clipped to 1): opacity 0 instead of `ALPHA[1]` = 0.65
- **Impact:** none on the rendered films (the marker of every frame sits at the chi of a curve and both go through the same arithmetic); a failing property test
- **Regression test:** experiments/tests/test_md_eos_overview_film.py::test_regression_D131_marker_rounded_short_of_a_turn_keeps_the_end_curves (Hypothesis over lo, span and the offset beyond the end, repro pinned by `@example`); seen to fail before the fix
- **Fix:** a curve counts as behind the marker if `x <= at + 1e-9`

## D-132: the pressure route and the long-wave route give different kappa_T above chi_c

- **Found:** 2026-12-12, overlaying the MD state points on the kappa_T^-1 curves of `kappa_inv_t_shu_lj_hd_d2.png`
- **Where:** experiments/scripts/md_eos_kappa_t.py (default route: C_p = y - chi y_chi - y_L from the sigma and u surfaces of `md_eos_maps.thermo`) against the long-wave C = (T / S(k -> 0) - 1) / T of each run (`md_eos_maps_d2_points.npz`, key `c_low`)
- **Repro:** d = 2, N = 4096: at chi = 0.3797, tau = 0.03, 1 + C_p tau = 0.9519 and 1 + C tau = 0.9793 +/- 0.0006; chi = 0.3893: 0.9538 against 0.9799; chi = 0.4508, tau = 0.02: 0.9907 against 1.0009; below chi = 0.31 the two agree within 0.003
- **Impact:** the depth of the kappa_T peak (kappa_T^-1 dip) above chi_c differs by a factor of about 2.5 between routes; every kappa_T figure drawn from the pressure route (`md_eos_kappa_t_d2.png`, `md_eos_kappa_inv_t_d2.png`) carries the deeper dip. Not resolved: either the chi- and ln tau-derivatives of the fitted surfaces are biased where the surfaces bend, or S(k -> 0) from the smallest wavevectors of a finite cell is not the thermodynamic limit, or both
- **Regression test:** none yet (cause unknown); `experiments/tests/test_md_eos_kappa_t.py::test_isochores_take_c_of_the_chosen_route` covers the route switch added meanwhile
- **Fix:** none yet. `md_eos_kappa_t.py --route long-wave` fits the measured long-wave C instead (all runs; its curves meet the points with rms (residual / se) = 1.74 over 375 points), written to `md_eos_kappa_t_d2_longwave.npz`
