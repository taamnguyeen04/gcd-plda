# Adversarial Investigation Report (v2): Answering the 5 Core Questions for ICML

**Date:** 2026-12-28 | **Workspace:** `D:\gcd-hosts\icml_investigation_20261228\adversarial_v2\`  
**Standard:** Zero spin, zero cherry-picking. Every prior claim re-audited against raw code, pulled artifacts, and newly executed controlled experiments (`A1–A8`). Explicitly marks **`SUPPORTED`**, **`PARTIALLY SUPPORTED`**, **`REJECTED`**, and **`UNRESOLVED`**.

---

## Executive Verdict Table (All 8 Critiques from `NCD_GCD (1).docx`)

| Critique | What Was Audited / Re-Run | Key Finding | Verdict | Confidence |
|---|---|---|---|---|
| **#1. Directional Gradient Replay (`A1`)** | 2 seeds × 15 ep (375 steps) × 13 branches (`rand_per_step`, `rand_layerwise`, norm-matched `Sup/CE/SupCon/InfoNCE/SelfDistill/MeMax/Shuffled/RandTargets`) | Random SGD (per-step & layer-wise) causes **0 damage** (`83.5–83.9%` New). At equal per-step norm, culprits are **`SupCon` (`60.8–67.1%`)**, **`Self-Distill` (`68.1%`)**, and **`CE` (`69.7%`)** — NOT `InfoNCE`/`Me-Max` alone (`76.4–78.5%`). Early `-35.8 pp` SimGCD drop is partially transient (`→ 72.6%` at ep15). `shuffled_known_ce` (`69.0–69.8%`) & `random_targets_ce` (`59.9–72.9%`) prove generic discriminative pull on $D_L$ also warps Novel! | **PARTIALLY SUPPORTED** *(directional loss-term causality YES; pure Known-semantic exclusivity & non-transience on SimGCD REFINED)* | High |
| **#2. Official BaCon Parity (`A2`)** | Audited code (`bacon_ce_cl_full` was single-head surrogate + accidental `memax`) → re-ran on **Official Dual-Branch BaCon** (`CosineClassifier` + `BaConProjectionHead` + `distribution_logit_adjustment` + Binomial `soft_pseudo_label_contrastive_loss`, ZERO `memax`) | Real dual-branch BaCon CL branch suffers **persistent `-24.0 pp` Novel collapse** at ep15 (`83.88 → 59.88%`, `N2K: 13.4 → 32.6%`) vs `rand_layerwise` (`83.81%`). Driven by CL branch (`cl_only = 59.91%`, unchanged without `dist_reg = 59.91%`). `official_bacon_swgcd` rescues `+18.2 pp` (`78.10%`). | **SUPPORTED** *(after replacing surrogate with real dual-branch BaCon)* | High |
| **#3. E3 `21/21` & Hard Drop vs Whitening (`A3`)** | 10-way controls + progressive restoration `0→100%` + matched-energy random + eigenvalue permutation on `IN100 / Aircraft / C100` | Progressive restoration `0→100%` degrades **Fisher SNR strictly monotonically (`18/18` steps)**, BUT hard dropping $\gamma \le 1$ is only `+0.06 pp` (`9/21`) on `pur@5` and non-monotonic on clustering (since $\gamma \le 1$ is only `5.5–13.7%` of whitened energy). Continuous `Wiener` / `Dual-Pow` beats `Within-Whiten` (`+4.0..+6.2 pp` on IN100/Aircraft) and permuting $\gamma$ (`Rand_Eig_Perm`) crashes `-7.4..-10.7 pp`. | **PARTIALLY SUPPORTED** *(hard-drop superiority over whitening **REJECTED**; continuous spectral weighting & Fisher monotonicity **SUPPORTED**)* | High |
| **#4. Component Necessity in Training (`A4`)** | 9-component offline isolation + 3-seed Aircraft & C100 E4 decomposition | **Necessary:** `Known labels`, `Σ_W` (~80–90% of gain!), `OAS shrinkage`, and `Σ_T + Wiener/Dual-Pow` *specifically on Domain-Shift* (`Aircraft P+CW: +3.97 pp All / +5.51 pp New` over `Within-Only`, 3/3 seeds). **Marginal/Redundant:** `class-balanced W` (offline `Unweighted_W` ties/beats on IN100 & C100), `β=0.2` vs `Wiener β=0` (heuristic), `Cap-Ward` on balanced Test (`AW` matches/beats `CW` on balanced Test). | **PARTIALLY SUPPORTED** *(must simplify claim: `Σ_W + OAS` is the primary engine; `Σ_T` adds clear value on Domain-Shift)* | High |
| **#5. Known vs Novel & `N→K` vs `N→N` (`A5`)** | Full Old/New/uFew + 4-way (`K→K/K→N/N→K/N→N`) + per-class win/loss across all 38 E4 runs & 10 pulled NPZs | **REGIME SPLIT DISCOVERY (3-Seed Paired):** On **Domain-Shift (`Aircraft`)**, `Dual-Pow` genuinely rescues **BOTH Known & Novel** (`New +17.8 pp` KM / `+15.2 pp` P+CW vs `Raw-Cal`, cutting **`N→N` `-16.6 pp`**: `40.5 → 23.9%`, `37/48` Novel classes up). On **Near-Pretrain (`C100 IR50`, 3 seeds)**, `Dual-Pow`'s `+7.8 pp` KM win over `Raw-Cal` is **Known-driven (`Old +9.4`, `New +1.5`)**, and against **3-seed `Host LR=0.2`** it trails on `PLDA+CW All` (`81.18 ± 0.67` vs **`81.56 ± 0.15`**) and ties `RAW+KM` (`78.34 ± 0.20` vs `78.21 ± 0.80`; `KM New` `75.03` vs `75.58`), with only niche gains on `HEAD New` (`+10.6 pp`) & `P+CW uFew` (`+7.6 pp`). | **PARTIALLY SUPPORTED** *(Domain-Shift Novel rescue **SUPPORTED**; Near-Pretrain overall advantage over `Host LR=0.2` **REJECTED**)* | High |
| **#6. Gradient Projection (`A6`)** | Norm-matched & dim-matched (`m=192`) projection (`sem` vs `nuis` vs `rand`) × 2 seeds × 15 ep | Once per-step norm & dim are matched, `proj_sem_normmatched` (`70.99 / 69.27%`) is **WORSE** than `full_simgcd` (`72.82 / 71.96%`), `proj_nuis` (`72.17 / 72.80%`), and `proj_rand` (`69.84 / 72.84%`). Old step-25 `+19 pp` claim was an **effective-LR confound**! | **REJECTED** *(remove claim completely!)* | High |
| **#7. Mathematical Propositions (`A7`)** | Independent algebraic audit of Prop. 1 & Prop. 2 | Fixed `x^T A y` (cross-kernel $\langle \xi_1, \hat{\mu}_{\text{MMSE}}(\xi_2)\rangle$) vs `x^T A^2 y` (two posterior means). Separated ideal model results from empirical heuristics (`β=0.2`, low-shot threshold) and disclosed class-balanced $W$ vs frequency-weighted $T$ ($\gamma < 1$). | **REVISED & AUDITED** ([ICML_theory_propositions_v2_audited.tex](file:///D:/gcd-hosts/icml_investigation_20261228/adversarial_v2/ICML_theory_propositions_v2_audited.tex)) | High |
| **#8. Tightening Remaining Claims (`A8`)** | Pulled `Matched-N` JSONs; ran prospective unseen-dataset test (`Pets, Flowers102, DTD`); **completed paired 3-seed `Host LR=0.2` (`s0/s1/s2`) on `tam12`**; audited `CloSeR` parity | `Matched-N` JSONs verified (`New -8.32 KM / -12.93 P+CW`). **Prospective counterexample on `DTD` (`LOO=81.3%`):** `pur@5` dropped `-5.0 pp` as predicted, **but `PLDA+CW` rose `+14.9 pp`** → binary `80%` cliff is too brittle! **3-seed `Host LR=0.2` (`C100 IR50`) finished cleanly:** `PLDA+CW All = 81.56 ± 0.15` (`New 78.35 ± 1.48`), `RAW+KM All = 78.21 ± 0.80` (`New 75.58 ± 3.37`) — confirming `Host LR=0.2` beats `Dual-Pow` (`81.18 ± 0.67`) on Near-Pretrain `PLDA+CW All` with 4× lower variance. `CloSeR` relabeled `CloSeR-reimpl`; `Unknown-K` reframed as mis-specified $\hat{K}$ robustness. | **PARTIALLY SUPPORTED / REFINED** | High *(0 `UNRESOLVED` items left!)* |

---

## Detailed Answers to the 5 Required Questions

### Question 1: What is the actual underlying problem in existing GCD methods?
- **Verdict:** **`SUPPORTED (Refined & Split by Regime)`** | **Confidence:** High
- **Evidence:**
  1. **Near-Pretrain (`IN100-LT`, `CIFAR-100-LT`, `CUB-IR50`, `Flowers102`, `OxfordIIITPet`):** Standard fine-tuning (`bb_lr=1.0`) degrades held-out Novel local geometry (`pur@5`: `-2.0` to `-7.7 pp` across `Pets/Flowers/IN100`; `-6.4 pp` at ep15 on `SimGCD C100`, and a persistent `-24.0 pp` in Official Dual-Branch `BaCon` CL branch). Under `CUB-200` `Matched-N` (`635/1149`), **~80–85% of the balance→LT adaptation flip is per-class sample scarcity** (`New -8.32 KM / -12.93 P+CW`), with an additional `-1.10 to -1.46 pp` pure imbalance-skew penalty. Downstream Novel failure is a mix of **`N→K` encroachment** (dominant on `C100`: `22–33%`) and **`N→N` intra-novel confusion** (dominant on `IN100` `BaCon RAW+KM`: `+10.26 pp` vs `N→K +2.62 pp`).
  2. **Domain-Shift (`FGVC-Aircraft-100`, `Herbarium-19`):** Pretrained features have negative Novel margins (`-0.016` on Aircraft) and severe intra-class nuisance variance (`Raw-Cal` suffers `N→N = 38.7–40.5%` confusion). Conservative LR (`Host LR=0.2`) under-adapts (`46.8 KM / 52.6 P+CW`), while aggressive fine-tuning overfits Known classes.
- **Strongest Counterexample:** On unseen `DTD` (`ep0 LOO = 81.3%`), raw Novel `pur@5` dropped `-5.00 pp`, yet downstream `PLDA+CW` clustering still improved `+14.89 pp` (`New +13.33 pp`) — showing that raw neighborhood purity drop does not always imply clustering accuracy drop when class prototypes reorganize cleanly.

---

### Question 2: What causal evidence establishes its existence independently of SW-GCD?
- **Verdict:** **`SUPPORTED` (for loss-term & scarcity causality); `REJECTED` (for passive gradient projection)** | **Confidence:** High
- **Evidence (`a1_rigorous_gradient_replay.csv`, `a2_official_bacon_gradient.csv`, `e1_decomposition.csv`, `tam04_matchedN_bal_*_summary.json`):**
  1. **Not generic SGD drift norm:** Per-step random SGD (`rand_per_step`: `83.53–83.83%` New) and layer-wise norm-matched random SGD (`rand_layerwise`: `83.46–83.88%` on SimGCD; `83.81%` on Official Dual-Branch BaCon) cause **zero** Novel degradation over 15 epochs (375 steps).
  2. **Exact loss-term attribution at EQUAL per-step norm (`s0 / s1`):**
     - `InfoNCE` alone: `78.49 / 78.45%` New (mild)
     - `Me-Max` alone: `76.38 / 78.26%` New (mild)
     - `CE` alone: `69.68 / 69.71%` New (`-14.2 pp`, `Old` rises to `81.2–82.8%`)
     - `Self-Distillation` alone (no `Me-Max`): `68.13 / 68.15%` New (`-15.6 pp`)
     - **`SupCon` alone:** **`60.77 / 67.05%` New (`-16.4` to `-23.1 pp` — single most destructive term!)**
  3. **Official Dual-Branch BaCon parity (`a2_official_bacon_gradient.csv`):** In the real dual-branch BaCon pipeline, the CL representation branch collapses `-24.0 pp` (`83.88 → 59.88%`) through ep15, driven identically by `official_bacon_cl_only` (`59.91%`) and unaffected by removing `distribution_regularizer` (`59.91%`).
- **Strongest Counterexamples (Explicitly Disclosed):**
  1. **`shuffled_known_ce_normU` (`69.81 / 69.03%`) and `random_targets_ce_normU` (`72.86 / 59.91%`)** degrade Novel as much as or more than real `ce_only_normU` (`69.68 / 69.71%`), proving that **any aggressive discriminative classification pull on $D_L$** (not exclusively true Known semantics) warps Novel geometry.
  2. **Gradient projection (`a6_norm_dim_normmatched.csv`) is `REJECTED`:** After matching per-step norm and dimension (`m=192`), `proj_sem_normmatched` (`70.99 / 69.27%`) underperforms `full_simgcd` (`72.82 / 71.96%`) and `proj_nuis` (`72.17 / 72.80%`).

---

### Question 3: Does SW-GCD actually resolve that mechanism?
- **Verdict:** **`PARTIALLY SUPPORTED` (YES on Domain-Shift; NO over `Host LR=0.2` on Near-Pretrain)** | **Confidence:** High
- **Evidence (`a5_e4_36runs_old_new_exact.csv`, `a5_e4_4way_and_perclass.csv`):**
  - **Domain-Shift (`FGVC-Aircraft-100`, 3 seeds + 8 arms): `SUPPORTED`.** `Dual-Pow (SW-GCD)` achieves `54.69 ± 0.76 KM / 56.49 ± 1.36 P+CW / 52.25 ± 1.15 DU`, lifting **Novel** to `49.21%` KM (`+18.2 pp` vs `Raw-Cal`, `+10.9 pp` vs `CloSeR-reimpl`, `+5.4 pp` vs `Host LR=0.2`) and `52.78%` P+CW (`+9.6 pp` vs `Raw-Cal`, `+5.6 pp` vs `CloSeR-reimpl`, `+5.5 pp` vs `Within-Only`). Crucially, it cuts **`N→N` confusion by `-16.6 pp`** (`40.5% → 23.9%`) and improves `37/48` Novel classes on KM (`31/45` on P+CW).
  - **Near-Pretrain (`CIFAR-100 IR50`, 3 seeds paired): `REJECTED` as an overall/representation advantage over low LR.** `Dual-Pow`'s `+7.82 pp` `RAW+KM` lead over `Raw-Cal` is **Known-driven (`Old +9.40 pp` vs `New +1.50 pp`)**. Against **3-seed paired `Host LR=0.2`**, `Dual-Pow` trails on `PLDA+CW All` (`81.18 ± 0.67` vs **`81.56 ± 0.15`**) and ties `RAW+KM` (`78.34 ± 0.20` vs `78.21 ± 0.80`; `KM New` `75.03 ± 0.88` vs `75.58 ± 3.37`) and `PLDA+CW New` (`78.76 ± 0.78` vs `78.35 ± 1.48`, both trailing `Raw-Cal` `79.24%` and `Shuffled-Known` `80.14%`), retaining only niche gains on `HEAD New` (`44.52` vs `33.90`, `+10.62 pp`) and `PLDA+CW uFew` (`80.63` vs `72.99`, `+7.64 pp`).
- **Strongest Counterexamples:** `CIFAR-100 IR50` `Host LR=0.2` (beats SW-GCD on Novel), `SEAL Herbarium-19` (`PLDA+CW 45.75 < RAW+CW 49.16` due to 341 low-shot Known classes), `SelEx-V2 Aircraft` (`w=2.0` collapse).

---

### Question 4: Which components are genuinely necessary, and which are redundant?
- **Verdict:** **`PARTIALLY SUPPORTED` (Core 3 components necessary; 4 bells & whistles redundant/regime-specific)** | **Confidence:** High
- **Component Ledger (`a3_10way_e3_intervention.csv`, `a3_progressive_restoration.csv`, `a4_9component_isolation.csv`, `a5_e4_36runs_old_new_exact.csv`):**
  - **GENUINELY NECESSARY:**
    1. **True Known labels** (`Shuffled-Known` drops `-9` to `-19 pp` across all datasets).
    2. **Within-class covariance whitening ($\Sigma_W^{-1/2}$)** — **the primary engine (~80–90% of gains!)**: `+18.0 pp` offline KM and `+16.8 pp` training KM on `Aircraft`, `+7.1 pp` training KM on `C100`.
    3. **OAS Shrinkage** (`NoOAS 1e-4` drops `-4.6 pp` Novel `pur@5` / `-5.0 pp` CW on `Aircraft`, `-4.0 pp` KM on `C100`).
    4. **Continuous spectral weighting (`Wiener` / `Dual-Pow` via $\Sigma_T$) — necessary on Domain-Shift:** On `Aircraft`, `Dual-Pow` beats `Within-Only` by `+3.97 pp` All / **`+5.51 pp` New** on `PLDA+CW` across 3/3 seeds (cutting `N→N` `-7.8 pp`), and permuting $\gamma$ (`Rand_Eig_Perm`) collapses `-7.4..-10.7 pp`.
  - **REDUNDANT / OVERCLAIMED (Prune or Clearly Scope!):**
    1. **Hard binary removal ($\gamma \le 1$):** `REJECTED` vs within-whitening on `pur@5` (`9/21`, `+0.06 pp`), even though Fisher SNR improves monotonically (`18/18` restoration steps).
    2. **Class-balanced $W$ weights (`EB w_k`):** Marginal/neutral offline (`Unweighted_W` ties or beats `ClassBal_W` on `IN100` and `C100`).
    3. **Dual-Pow exponent ($\beta = 0.2$) vs Wiener ($\beta = 0$):** Pure empirical heuristic (offline `Wiener` beats `Dual-Pow` on `IN100` & `Aircraft`; `Dual-Pow` wins on `C100`).
    4. **Cap-Ward mass cap:** Only helpful on long-tailed $D_U$; on balanced Test splits ordinary `Anchored-Ward` matches or beats `Cap-Ward`.
    5. **Hard 55%/80% regime thresholds:** Too brittle (`DTD` counterexample at `81.3%`); replace with continuous anchor scaling.

---

### Question 5: What is the defensible scientific novelty after removing ALL unsupported claims?
After ruthlessly stripping every rejected or overclaimed element (passive gradient projection, hard $\gamma \le 1$ drop superiority, Near-Pretrain SW-GCD Novel superiority over low LR, `x^T A^2 y` math claim, single-head BaCon surrogate), **three genuinely strong, ICML-defensible contributions remain:**

1. **A Regime-Split, Loss-Disentangled Diagnosis of Foundation-Model LT-GCD Failure (Independent of Method):**
   - Demonstrating that per-class sample scarcity (`Matched-N`, ~80–85%) + skew (~15–20%) invert adaptation sign, and isolating **`SupCon` + `Self-Distillation` + discriminative `CE`** (not random SGD norm, not `InfoNCE`, not `Me-Max` alone) across both `SimGCD` and **Official Dual-Branch BaCon**, while cleanly distinguishing `N→K` vs `N→N` failure modes across regimes.
2. **OAS-Shrunk Within-Class Whitening + Open-World Spectral Relational Anchoring for Domain-Shift GCD:**
   - **Honest, clean positioning (and simplified formulation!):** Rather than overselling `SW-GCD` on Near-Pretrain (where simple `Host LR=0.2` already preserves Novel better!), present the **Two-Regime Prescription**:
     - *Near-Pretrain:* Low backbone LR (`bb_lr=0.2`) + post-hoc `PLDA+CW` is simpler and stronger for Novel.
     - *Domain-Shift (`FGVC-Aircraft-100`, fine-grained adaptation):* Low LR (`46.8 KM / 52.6 P+CW`), `L2-SP` (`27.4 / 46.3`), `Raw-Cal` (`36.5 / 50.0`), and `CloSeR-reimpl` (`42.4 / 49.7`) all fail to separate Novel classes (`N→N = 28.5–40.5%`). Here, **OAS within-class whitening ($\Sigma_W^{-1/2}$) + open-world $\Sigma_T$ spectral relational distillation** cuts `N→N` confusion to `23.9%` and lifts Novel `+5.5 to +18.2 pp` across 3 seeds.
3. **Audited Open-World Cross-Kernel Theory & Verified Operational Boundaries:**
   - Exact cross-kernel identity $\langle \phi(\xi^{(1)}), \phi(\xi^{(2)})\rangle = \langle \xi^{(1)}, \hat{\mu}_{\text{MMSE}}(\xi^{(2)})\rangle$ (corrected Proposition 2), verified robustness to ±20% mis-specified cluster budgets $\hat{K}$ (`13/15` vs `RAW+KM`), and explicitly verified low-shot $\hat{\Sigma}_W$ & multi-block (`SelEx-V2`) failure boundaries.
