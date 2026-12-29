# Adversarial Investigation v2 — Locked Competing Hypotheses & Expected Outcomes

**Locked Timestamp:** 2026-12-28 13:42 +07:00 (Written strictly BEFORE executing any adversarial_v2 experiment.)

---

## Track A1 — Directional Gradient Degradation & Loss-Term Disentanglement (Critique #1)
- **H_A1_semantic (Prior claim):** Supervised Known gradients (`CE` and/or `SupCon`) cause Novel neighborhood collapse specifically because of *semantic class-pull toward Known classes*, exceeding per-step and layer-wise norm-matched random SGD, norm-matched unsupervised gradients, and shuffled/random-target supervision.
- **H_A1_rival (Competing hypothesis):** Degradation is driven primarily by (a) larger effective update norm of supervised branches (`L2=20.3` vs `9.4`), (b) generic high-magnitude optimization trajectories (per-step random SGD rather than a single straight-line Gaussian vector), (c) `Me-Max` / `Self-Distillation` entropy pressure rather than `CE`/`SupCon`, or (d) is purely transient and recovers by full 100-epoch training.
- **Decisive Outcome Criteria:**
  - If `Sup-Only` rescaled to the EXACT per-step norm of `Unsup-Only` (and vs per-step layer-wise norm-matched random SGD) still degrades Novel `pur@5` far more than `Unsup-Only`, `Random-Step`, and `Random-Layer`, then directionality is established.
  - If `Shuffled-Known` or `Random-Targets` degrades Novel *as much as* real Known `CE`, then the mechanism is **generic discriminative head-pull / representation collapse**, NOT Known semantic alignment!
  - If `CE` vs `SupCon` vs `InfoNCE` vs `Self-Distill` vs `Me-Max` isolate one dominant term, attribute causality strictly to that term.

## Track A2 — Official BaCon Pipeline Parity & Causal Intervention (Critique #2)
- **H_A2_parity:** The real BaCon training pipeline (dual branches / distribution estimation / contrastive-regularized pseudo-labeling) exhibits the same directional Known-vs-Novel gradient collapse.
- **H_A2_rival:** The earlier `bacon_ce_cl_full` result was an artifact of the single-head surrogate + accidental `Me-Max` term, and the real BaCon pipeline behaves differently.
- **Decisive Outcome Criteria:** Audit `train_bacon_killtest.py` vs official `c:\Users\tam\Documents\GitHub\BaCon` line-by-line; run gradient intervention directly inside the real BaCon pipeline and report exact parity or divergence.

## Track A3 — 10-Way E3 Spectral Intervention: Whitening vs Hard Removal vs Continuous Weighting (Critique #3)
- **H_A3_spectral:** Beyond within-class whitening ($\Sigma_W^{-1/2}$), continuous spectral weighting (`Wiener` / `Dual-Pow`) or hard removal of $\gamma \le 1$ adds consistent, material gains on unseen Novel and Novel-Few classes across backbones, and progressive restoration `0% → 100%` monotonically degrades performance as low-$\gamma$ nuisance is re-introduced.
- **H_A3_rival:** Almost all gain comes from **within-class whitening ($\Sigma_W^{-1/2}$)** alone; hard removal of $\gamma \le 1$ is neutral/noisy relative to keeping all whitened dims (`9/21`, `+0.06 pp`), and progressive restoration is flat or non-monotonic.
- **Decisive Outcome Criteria:** Compare all 10 transforms (`Raw`, `Center`, `Within-Whiten`, `Binary-Drop`, `Wiener`, `Dual-Pow`, `Rand-Dim`, `Rand-Energy`, `Progressive 0..100%`, `Rand-Eig-Perm`) on Known, Novel, Novel-Few, within/between scatter, and clustering (`KM` & `CW`).

## Track A4 — 9-Component Isolation & Necessity of $\Sigma_T$ / Dual-Pow in Training (Critique #4)
- **H_A4_dualpow:** Generalized eigendecomposition with $\Sigma_T$ + `Wiener`/`Dual-Pow` contributes consistent paired gains over `Within-Only` across seeds and datasets, justifying the full formulation.
- **H_A4_rival:** Class-balanced OAS within-class whitening ($\Sigma_W^{-1/2}$) captures ~85–95% of the gain; $\Sigma_T$ + `Dual-Pow` is marginal or unstable across seeds (e.g., Seed 2 Aircraft `-1.08 pp` on `RAW+KM`), warranting simplification of the method.
- **Decisive Outcome Criteria:** Quantify exact paired deltas + uncertainty for all 9 components (`Known labels`, `Σ_W`, `class-balanced`, `OAS`, `Σ_T`, `eigenvectors`, `Wiener`, `Dual-Pow`, `relational distillation`).

## Track A5 — Known vs Novel Error Decomposition Across ALL E4 Checkpoints (Critique #5 — MOST CRITICAL)
- **H_A5_novel_rescue:** `Dual-Pow` / `Within-Only` in E4 genuinely resolves **Novel** degradation (improving `Novel All`, `Novel Few`, and reducing `N→K` and/or `N→N` errors) relative to `Plain` and `Raw-Cal`, not merely boosting `Known`.
- **H_A5_rival:** Spectral distillation improves `All` accuracy primarily by boosting `Known` classes while leaving `Novel` flat or even worse than `Raw-Cal` (as observed in historical `BaCon C100 s1`: Known `+8.21`, Novel `-4.90`), and fine-tuning Novel failure is predominantly `N→N` confusion rather than `N→K` encroachment.
- **Decisive Outcome Criteria:** Decompose ALL E4 checkpoints (`Aircraft`, `CIFAR-100`, `IN100-LT`) into `All / Old / New`, `Known & Novel Many/Med/Few`, `K→K / K→N / N→K / N→N`, `W→R / R→W`, and `% classes improved vs degraded`. If `H_A5_rival` holds on `Dual-Pow`, explicitly report it and revise/redesign the claim!

## Track A6 — Norm-Matched, Dim-Matched, Random-Subspace & Longer-Horizon Gradient Projection (Critique #6)
- **H_A6_semantic_proj:** Even after matching exact per-step update norm and subspace dimension against random subspace projection and nuisance-complement projection, projecting gradients onto the high-$\gamma$ semantic subspace preserves Novel `pur@5` significantly better over a longer horizon (10+ epochs).
- **H_A6_rival:** The step-25 `+12.8 pp` gap (`64.16` vs `51.40`) was primarily a step-size confound (`L2=7.44` vs `12.35`), and norm-matched semantic projection provides little or no lasting advantage over random-subspace or nuisance-subspace projection.

## Track A7 — Mathematical Audit of Propositions 1 & 2 (Critique #7)
- **Audit Scope:** Verify every algebraic identity (`x^T A^2 y` vs `x^T A y`), explicitly analyze class-balanced $\Sigma_W$ vs frequency-weighted $\Sigma_T$ (and $\gamma < 1$), separate theoretical properties under ideal assumptions from empirical heuristics ($\beta=0.2$, `5/cls`), and **fix or delete** any invalid claim.

## Track A8 — Tightening Remaining Claims (Critique #8)
- Retrieve raw `Matched-N` artifacts from Modal `tam04` and verify exact numbers;
- Run paired 3-seed `Host LR=0.2` on `CIFAR-100 IR50` (`s0, s1, s2`) vs `SW-GCD`;
- Isolate `Cap-Ward` mass cap vs ordinary `Anchored-Ward` across paired runs;
- Run prospective `ep0` two-regime test on unseen datasets (`Oxford-IIIT Pets`, `Flowers-102`, `DTD`) and define continuous/interpolated rule for `55–80%`;
- Audit `CloSeR` parity vs official release;
- Accurately reframe `Unknown-K` as robustness to mis-specified $\hat{K}$ and cross-backbone as offline E3 + short-horizon E2-H3.
