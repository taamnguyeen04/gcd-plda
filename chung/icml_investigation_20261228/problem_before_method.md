# Problem Statement Before Method (`problem_before_method.md`)

**Timestamp:** 2026-12-28 01:40:00 +07:00  
**Status:** Locked **before** inspecting any new Modal E4 / Herbarium-19 confirmation runs. Written strictly from method-independent diagnostics (Audit + E1 + E3 on pretrained / standard host checkpoints).

---

## 1. Core Scientific Problem (Method-Independent)

In Long-Tailed Generalized Category Discovery (LT-GCD) on strong pretrained ViT backbones (DINOv2), standard end-to-end fine-tuning of upper transformer blocks exhibits an **asymmetric, regime-dependent geometric failure on unseen Novel categories** that originates **directly in the learned representation before clustering** and is then **amplified by parametric heads and centroid-starved decoders**:

1. **Pre-clustering Novel Representation Degradation (Near-Pretrain Regime, e.g. `ImageNet-100-LT`):**
   - Starting from frozen DINOv2 (`pur@5 Old/New = 89.2% / 91.2%`, LOO cosine margin `N-vs-K = 0.432`, `N-vs-N = 0.447`), default fine-tuning (`bb_lr = 1.0`) keeps Known neighborhood purity intact or slightly higher (`BaCon: 89.2% → 89.7%`, `SimGCD: 89.2% → 87.8%`), while **degrading Novel neighborhood purity by `-5.3` to `-7.7 pp` within the first 10 epochs** (`91.2% → 84.6% / 83.5%`).
   - Simultaneously, Novel LOO margins collapse by **2.4×–3.4×** (`0.447 → 0.132–0.151`), `N→N'` wrong-neighbor rate roughly **doubles** (`4.65% → 9.02%–9.74%`), and `N→K` encroachment rises (`4.17% → 6.35%–6.72%`).
   - Because this drop occurs across **every** independent decoder on the same raw features (`RAW_KM: -12.4 to -15.6 pp`, `RAW_AnchoredWard: -5.8 to -10.5 pp`, `HEAD: -12.8 to -16.7 pp`, with `right→wrong = 12%–23%`), it **cannot** be explained as a purely classifier/head calibration artifact or K-means artifact alone — although the parametric head strongly amplifies it (collapsing `BaCon` Novel accuracy to `30.2%` vs `73.8%` on Anchored Ward).

2. **Sign Reversal & Over-Adaptation (Domain-Shift Regime, e.g. `FGVC-Aircraft-100`):**
   - On domains misaligned with pretraining (`frozen pur@5 = 28.3% / 29.1%`, negative LOO margin `-0.016`), adaptation is essential and raises raw purity by `+28 to +32 pp` (`56.5% / 56.2%` on BaCon `lr=0.3`; `63.0% / 58.8%` on SimGCD).
   - However, even here, pushing backbone updates past the optimum (`lr=0.3 → 1.0` on BaCon) **reverses** raw geometry (`pur@5: 56.3% → 54.4%`, margin `0.049 → 0.027`, `N→K` neighbors `18.8% → 20.7%`).

3. **Shared Cross-Class Nuisance Subspace in Pretrained Features (Direct Subspace Evidence, E3):**
   - Splitting Known classes into disjoint `Source` and `Pseudo-Novel` groups (zero Novel labels used) reveals that directions with high within-class variance in `Source` ($\gamma \le 1$ under generalized eigen-spectrum $\Sigma_W^{-1/2}\Sigma_T\Sigma_W^{-1/2}$) carry **23×–31× lower discriminative Fisher SNR** on unseen `Pseudo-Novel` classes (`Q1–Q2: 0.058–0.077` vs `Q4: 1.34–2.15`).
   - Directly deleting those $\gamma \le 1$ directions (`367–565` of `768` dimensions!) improves unseen `Pseudo-Novel` `purity@5` over matched-dimension random deletion on **9/9 splits** (`+0.60 pp` on IN100, `+3.24 pp` on Aircraft), while deleting the top-$\gamma$ directions collapses purity by `-26` to `-31 pp`, and restoring half of the deleted low-$\gamma$ directions reverses the gain.
   - On true unseen Novel + All Test queries, matching the exact singular-value spectrum with a **Random Basis** yields **zero gain** (`Aircraft: 20.5 vs 20.5`, `IN100: 81.8 vs 81.4`), **Total Whitening (ZCA)** crashes Near-Pretrain (`IN100 CW: 81.4 → 59.5`), and **Shuffled Known Labels** destroys Known classes (`IN100 Old: 87.7 → 39.9`, `C100 Old: 81.6 → 56.1`). Thus, **semantic alignment from Known within-class covariance $\Sigma_W$**—not generic whitening or spectrum flattening—is what isolates shared nuisance directions.

---

## 2. Strongest Counterexamples & Failure Boundaries Discovered

1. **Strict 3-way Fisher ordering (`F_Kn/0 > F_Nv/0 > F_uF/0`) is NOT universal:** Recomputing exact denominators on `step1_drift_and_asymmetry.csv` shows **46/69 (66.7%)** strict 3-way and **62/69 (89.9%)** 2-way (`F_Kn/0 > F_Nv/0`); failures occur mainly under `BIA` and `NO-PLDA` where `F_Nv/0` and `F_uF/0` invert or flatten.
2. **Within-group `sepN` sign flip:** Although `sepN` correlates positively across mixed checkpoints, inside single-host `IN100-LT` LR sweeps (`n=4`), `Spearman(sepN, Test PLDA+CW) = -1.000` because tighter Known clusters inflate `sepN` even as Novel clustering collapses. `sepN` must therefore NOT be claimed as a universal monotonic surrogate inside single-knob sweeps.
3. **Low-shot $\Sigma_W$ estimation boundary on fine-grained Domain-Shift:** Under OAS shrinkage, $\Sigma_W$ is insensitive to low sample counts on `IN100-LT` (`+0.26 pp`) and `C100-IR50` (`-0.21 pp`), but capping Known classes to 5 samples/class on `Aircraft` degrades Novel `pur@5` by **`-3.75 pp`**.
4. **Multi-block host instability (`SelEx V2` Aircraft):** Adding strong relational regularization (`a0`) to `SelEx V2`'s multi-block training collapsed raw `pur@5` from `58.5%` to `37.7%` (raw teacher) and `36.5%` (spectral teacher) — proving that host-objective compatibility is a real boundary condition.

---

## 3. Functional Requirements for Any Principled Intervention

Any solution addressing this problem must satisfy three criteria without accessing Novel labels:
1. **Regime-aware geometric preservation:** Suppress destructive drift of Novel neighborhoods during early epochs when pretrained geometry is already strong, while allowing adaptation when pretrained margins are negative/tangled.
2. **Directional nuisance suppression rather than isotropic whitening:** Down-weight shared within-class nuisance directions identified from Known classes ($\Sigma_W$) while preserving open-world total variance ($\Sigma_T$) that carries Novel-between-class signal.
3. **Tail-safe grouping:** Separate representation quality from centroid-budget starvation so gains hold under fixed decoders (not merely from swapping decoders).

*(Two distinct ways to meet these requirements: (a) closed-form spectral filtering of pairwise relations used as a training teacher + inference metric, or (b) gradient projection / low-rank LoRA constrained to the high-$\gamma$ semantic subspace.)*
