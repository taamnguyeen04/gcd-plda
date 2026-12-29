# Pre-registration Log (`prereg.md`) — ICML LT-GCD Investigation

**Timestamp:** 2026-12-28 01:18:00 +07:00  
**Workspace:** `D:\gcd-hosts\icml_investigation_20261228\`  
**Strict Invariant:** All historical data (`research_redesign/evidence/`, `Tong_hop_So_lieu_Diem_Yeu_IJCAI.xlsx`) is treated as exploratory. No labels from Novel or Test are ever used for fitting filters, selecting hyperparameters, or checkpoint selection.

---

## P1 — Audit & E1 (Problem Existence Independent of SW-GCD)
- **Question:** Where does adaptation in standard LT-GCD hosts (`SimGCD`, `BaCon`, `SelEx`) break Novel category discovery, and is the failure in the **representation geometry** (pre-clustering) or only in the **head / decoder**?
- **Primary Hypothesis:** On Near-Pretrain datasets (`IN100-LT`, `CIFAR-100 IR50/100`), default fine-tuning degrades raw feature geometry (lowering Novel `purity@k`, shrinking Novel margins, increasing `N→K` & `N→N` errors) even BEFORE clustering, whereas on Domain-Shift (`Aircraft`), adaptation improves raw geometry up to an optimal LR before over-adapting.
- **Strongest Competing Hypothesis:** Representation geometry stays intact or improves, and observed accuracy drops come solely from parametric head calibration bias or K-means centroid starvation (meaning swapping decoders on frozen/raw features would explain the gap).
- **Primary Endpoints:** Exact 4-way error decomposition (`K→K`, `K→N`, `N→K`, `N→N`) with assertion `sum(Δerror) == ΔAll`; sample-level `right→wrong` vs `wrong→right` transition rates; pre-clustering `purity@k` (`k=5, 10`) & nearest-competitor margin on raw features; decoder separation (`HEAD` vs `RAW+KM` vs `Anchored-Ward` vs `Cap-Ward`).
- **Falsification Criterion:** If `purity@k` and margins on raw features stay unchanged or improve while only `HEAD` drops, restrict the problem statement to classifier/decoder calibration rather than representation degradation.

## P2 — E3 (Does Known Within-Class Covariance $\Sigma_W$ Isolate Shared Nuisance or Hurt Novel?)
- **Question:** In pretrained DINOv2 space, do high-variance within-class directions estimated from Known classes ($\Sigma_W$, suppressed when $\gamma \le 1$) actually correspond to high within-class nuisance in unseen Novel classes, or do they carry between-class discriminative signal needed for Novel-tail separation?
- **Primary Hypothesis:** High-$\Sigma_W$ / low-$\gamma$ directions are genuinely shared nuisance directions across Known and unseen Novel classes; removing them improves pseudo-Novel and true-Novel `purity@k` and clustering accuracy significantly more than removing matched random directions or shuffled-label directions, and restoring them reverses the gain.
- **Strongest Competing Hypothesis:** The gain of PLDA / `dual_pow` comes purely from generic centering / isotropic whitening / spectrum flattening rather than semantic alignment of Known class labels (so `Shuffled Known Labels`, `Total Whitening`, or `Random Basis` with matched eigenvalue spectrum will match `dual_pow` within ±0.5 pp).
- **Primary Endpoints:** Paired comparison on identical query sets across 8 transforms (`Raw`, `Center`, `Total-Whiten`, `Within-Only`, `Wiener β=0`, `Dual-Pow β=0.2`, `Shuffled-Known`, `Random-Basis`), plus direct quantile-intervention (drop/restore $\gamma \le 1$, low-$\gamma$, high-$\gamma$ subspaces) and LT frequency perturbation (fix $W$ vary $T$ frequency; fix $T$ vary $W$ source).
- **Falsification Criterion:** If `Shuffled-Known` or `Random-Basis` matches `Dual-Pow` within 0.5 pp across datasets, or if removing $\gamma \le 1$ hurts Novel-tail more than random removal, downgrade the PLDA semantic-nuisance claim to generic spectral whitening / regularization.

## P3 — E2-H3 (Single-Step & Short-Run Gradient Intervention on CIFAR-100 IR50)
- **Question:** Which exact training objective term in standard GCD causes immediate degradation of Novel neighborhood geometry?
- **Primary Hypothesis:** Supervised Known classification / SupCon gradients disproportionately pull Known representations while distorting adjacent Novel neighborhoods more than unsupervised contrastive / entropy terms or norm-matched random updates.
- **Strongest Competing Hypothesis:** Unsupervised pseudo-label / Me-Max entropy terms or sheer update magnitude (norm-matched random perturbation) cause equal or greater Novel neighborhood distortion.
- **Primary Endpoints:** Paired `Δpurity@5` and `Δmargin` on independent Novel probe samples after 1 step and 5 epochs under locked checkpoint/RNG/batch across: `Full`, `Sup-Only`, `Unsup-Only`, `No-MeMax`, and `Norm-Matched Random Update`.
- **Falsification Criterion:** If `Norm-Matched Random Update` causes equal Novel degradation to `Sup-Only` / `Full`, the mechanism is generic update magnitude (drift) rather than directional supervised interference.

## P4 — E4 & Held-Out Domain Validation (Modal 5-Profile Parallel Suite)
- **Question:** In real end-to-end training, how much of SW-GCD's gain comes from (a) generic relational distillation (`Calibrated Raw`), (b) generic whitening / spectrum (`Within-Only`, `Total-Whiten`, `Random-Basis`, `Shuffled-Known`), vs (c) true Known-aligned spectral filtering (`Wiener`, `Dual-Pow`)? And does it transfer to a held-out long-tailed domain (`Herbarium-19`) and a new host (`SEAL`)?
- **Pre-registered Runs (Locked before launch):**
  1. **Modal `tam06` (Held-out Domain + New Host, Herbarium-19, 100 ep, seed 0):** `SimGCD Plain`, `SimGCD SW-GCD`, `SEAL Plain`, `SEAL SW-GCD`.
  2. **Modal `tam04` (IN100-LT, SimGCD, 100 ep, seed 0):** `Calibrated Raw`, `Within-Only`, `Shuffled-Known`, `Full SW-GCD (dual_pow)` (exact matched recipe/seed).
  3. **Modal `tam10` (CIFAR-100 IR50, BaCon V2, 100 ep, seed 0):** `Host LR-tuned (bb_lr=0.2)`, `Calibrated Raw`, `Within-Only`, `Total-Whiten`.
  4. **Modal `tam11` (CIFAR-100 IR50, BaCon V2, 100 ep, seed 0):** `Shuffled-Known`, `Random-Basis`, `Wiener (β=0)`, `Full SW-GCD (dual_pow)`.
  5. **Modal `tam12` (E2-H2 Paired LT vs Balanced on CIFAR-100 + Aircraft E4 control):** `SimGCD CIFAR-100 Balanced (matched N)` vs `SimGCD CIFAR-100 IR50` + `Aircraft Shuffled-Known` vs `Aircraft Full SW-GCD`.
- **Falsification Criterion:** If `Shuffled-Known` or `Random-Basis` achieves within ±0.5 pp of `Full SW-GCD` on BOTH `IN100-LT` and `CIFAR-100 IR50`, then SW-GCD's training gain is primarily relational/spectral regularization rather than Known-class nuisance filtering.
