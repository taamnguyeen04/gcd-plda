# Reproduction & Provenance Audit (`reproduction_diff.md`)

- Total `.npz` artifacts indexed under `research_redesign/evidence`: **238** (status ok: **238**).

## 1. Duplicate Run Names Across Campaigns (3 unique names duplicated)

- `selex_v2_air_s1_50ep_noplda_a0` appears in 2 paths: `colab_pack3/selex_v2_air_s1_50ep_noplda_a0/final_features.npz`, `colab_pack4_audit/selex_v2_air_s1_50ep_noplda_a0/final_features.npz`
- `selex_v2_air_s1_50ep_plain` appears in 2 paths: `colab_pack3/selex_v2_air_s1_50ep_plain/final_features.npz`, `colab_pack4_audit/selex_v2_air_s1_50ep_plain/final_features.npz`
- `selex_v2_air_s1_50ep_swgcd_a0` appears in 2 paths: `colab_pack3/selex_v2_air_s1_50ep_swgcd_a0/final_features.npz`, `colab_pack4_audit/selex_v2_air_s1_50ep_swgcd_a0/final_features.npz`

## 2. Audit of Raw IJCAI CSVs (`so_lieu/`, 11 files)

### Crack #2 — Fisher Ordering (`f_kn_ratio > f_nov_ratio > f_uf_ratio`) in `step1_drift_and_asymmetry.csv`
- Total rows: **75**, adapted (`f_kn_ratio != 1.0`): **69**.
- Strict 3-way order `f_kn_ratio > f_nov_ratio > f_uf_ratio`: **46/69** (66.7%).
- 2-way order `f_kn_ratio > f_nov_ratio`: **62/69** (89.9%).
- **Counterexamples (23 rows failing strict 3-way):**
  - `air_s0_200ep_bia004`: `F_Kn=0.82`, `F_Nv=0.51`, `F_uF=0.53`
  - `audit_bacon_v3par_c100_ir50_s0_ema_noplda`: `F_Kn=1.72`, `F_Nv=1.77`, `F_uF=1.75`
  - `audit_bacon_v3par_c100_ir50_s0_ema_swgcd`: `F_Kn=2.63`, `F_Nv=2.29`, `F_uF=2.37`
  - `audit_simgcd_lpft_air_s0_noplda`: `F_Kn=0.88`, `F_Nv=0.75`, `F_uF=0.77`
  - `bacon_c100_ir50_s0_100ep_bia004`: `F_Kn=1.32`, `F_Nv=0.71`, `F_uF=1.03`
  - `bacon_v2_air_s0_100ep_bia004`: `F_Kn=0.82`, `F_Nv=0.47`, `F_uF=0.52`
  - `bacon_v2_c100_ir50_s0_100ep_bia004`: `F_Kn=1.48`, `F_Nv=0.73`, `F_uF=1.08`
  - `bacon_v2_c100_ir50_s0_100ep_noplda_t0`: `F_Kn=1.74`, `F_Nv=1.79`, `F_uF=1.76`
  - `bacon_v2_c100_ir50_s0_100ep_swgcd_t0d`: `F_Kn=2.67`, `F_Nv=2.31`, `F_uF=2.40`
  - `bacon_v2_c100_ir50_s1_100ep_noplda_t0`: `F_Kn=1.70`, `F_Nv=1.73`, `F_uF=1.68`
  - `bacon_v2_c100_ir50_s2_100ep_noplda_t0`: `F_Kn=1.70`, `F_Nv=1.73`, `F_uF=1.69`
  - `bacon_v2_cub_s0_100ep_noplda_t0`: `F_Kn=1.24`, `F_Nv=1.24`, `F_uF=1.20`
  - `bacon_v2_in100_s0_100ep_bia004`: `F_Kn=1.64`, `F_Nv=0.78`, `F_uF=1.13`
  - `c100_ir100_s0_200ep_bia004`: `F_Kn=1.63`, `F_Nv=0.95`, `F_uF=1.24`
  - `c100_ir100_s0_200ep_swgcd_t0d`: `F_Kn=2.68`, `F_Nv=2.36`, `F_uF=2.48`

### Crack #2 — Fisher Ordering (`F_Kn_r > F_Nv_r > F_uF_r`) in `step2_and_closer_summary.csv`
- Total rows: **36**, adapted (`F_Kn_r != 1.0`): **30**.
- Strict 3-way order `F_Kn_r > F_Nv_r > F_uF_r`: **27/30** (90.0%).
- 2-way order `F_Kn_r > F_Nv_r`: **29/30** (96.7%).
- **Counterexamples (3 rows failing strict 3-way):**
  - `bacon_v2_in100_s0_100ep_noplda_t0`: `F_Kn=1.66`, `F_Nv=1.67`, `F_uF=1.62`
  - `closer_bacon_v2_c100_ir50_s0_100ep`: `F_Kn=7.11`, `F_Nv=3.13`, `F_uF=3.65`
  - `closer_simgcd_c100_ir50_s0_200ep`: `F_Kn=7.23`, `F_Nv=3.32`, `F_uF=3.58`

### Crack #5 — Within-Group `sepN` Correlation in `step2_and_closer_summary.csv`
- `BaCon IN100 LR sweep` (`n=4`): Spearman `rho(sepN, test_plda_cw) = -1.000` (p=0)
- `SimGCD IN100 LR sweep` (`n=4`): Spearman `rho(sepN, test_plda_cw) = -1.000` (p=0)
- `BaCon Aircraft LR sweep` (`n=4`): Spearman `rho(sepN, test_plda_cw) = +0.800` (p=0.2)

### Crack #2 — Fisher Ordering (`F_Kn_r > F_Nv_r > F_uF_r`) in `step3_epoch_trajectories.csv`
- Total rows: **180**, adapted (`F_Kn_r != 1.0`): **119**.
- Strict 3-way order `F_Kn_r > F_Nv_r > F_uF_r`: **117/119** (98.3%).
- 2-way order `F_Kn_r > F_Nv_r`: **119/119** (100.0%).
- **Counterexamples (2 rows failing strict 3-way):**
  - `dr_bacon_air_s0_60ep_swgcd`: `F_Kn=2.06`, `F_Nv=1.67`, `F_uF=1.69`
  - `dr_bacon_air_s1_60ep_lr10`: `F_Kn=4.70`, `F_Nv=4.31`, `F_uF=4.47`

### Crack #4 — Cap-Ward vs Anchored-Ward in `step4a_clustering_comparators.csv`
- `PLDA` / `DU` (`n=14`): `cap_ward` vs `eb_ward` -> Wins=9, Losses=4, Mean Δ=+0.28 pp
- `PLDA` / `Test` (`n=14`): `cap_ward` vs `eb_ward` -> Wins=13, Losses=1, Mean Δ=+0.47 pp
- `RAW` / `DU` (`n=14`): `cap_ward` vs `eb_ward` -> Wins=6, Losses=6, Mean Δ=-0.01 pp
- `RAW` / `Test` (`n=14`): `cap_ward` vs `eb_ward` -> Wins=11, Losses=3, Mean Δ=+0.24 pp

