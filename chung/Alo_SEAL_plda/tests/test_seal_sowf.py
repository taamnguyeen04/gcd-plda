"""CPU unit & integration tests verifying SEAL + PLDA + Cap-Ward + SW-GCD + unified LT dataloaders."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aircraft_category import trees as aircraft_trees
from backbone_adapter import forward_blocks_from, forward_frozen_prefix, split_cls_patches
from birds_category import trees as birds_trees
from cars_category import trees as cars_trees
from data.get_datasets import get_class_splits, get_dataset_funcs
from model import DistillLoss, SupConLoss, info_nce_logits_smooth, vit_threeHeads_v2, vit_twoHeads_v2
from sowf_a6000.ebward_plugin import eb_ward_merge
from sowf_a6000.eval_suite import eval_locked_3seed
from sowf_a6000.spectral_filter import SpectralOpenWorldFilter
from sowf_a6000.swgt_losses import OnlineSOWFBuffer, spectral_relational_distill_loss
from sowf_a6000.train_seal_sowf import (
    _LabelSmoothingLoss,
    _RemappedTaxonomyMapper,
    _hierarchical_similarity,
    _init_hierarchy_matrices,
    _update_hierarchy_matrices,
    clone_tail_blocks,
    forward_cloned_cls,
)


class _DummyViT(nn.Module):
    """Minimal DINOv2-reg4-like ViT (with 4 register tokens) to verify prefix/tail/split_cls_patches."""

    def __init__(self, dim: int = 768, n_blocks: int = 4, n_reg: int = 4) -> None:
        super().__init__()
        self.num_register_tokens = n_reg
        self.proj = nn.Linear(16, dim)
        self.blocks = nn.ModuleList([nn.Sequential(nn.Linear(dim, dim), nn.GELU()) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(dim)

    def prepare_tokens_with_masks(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).unsqueeze(1).repeat(1, 1 + self.num_register_tokens + 3, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.prepare_tokens_with_masks(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        cls_tok, _ = split_cls_patches(h, self)
        return cls_tok


def test_class_splits_and_imb_precedence() -> None:
    expected = {"cub", "aircraft", "scars", "cifar100", "imagenet_100", "herbarium_19", "rp2k", "pets"}
    assert expected.issubset(set(get_dataset_funcs.keys()))
    for ds in ("cub", "aircraft", "scars", "cifar100", "imagenet_100", "herbarium_19", "rp2k"):
        ns = argparse.Namespace(dataset_name=ds, use_ssb_splits=True, imb_ratio=None)
        ns = get_class_splits(ns)
        assert len(ns.train_classes) > 0 and len(ns.unlabeled_classes) > 0

    # Verify --imb_ratio takes precedence over use_ssb_splits on cub / aircraft / scars
    with patch("data.cub.get_cub_imb_class_splits", return_value=(list(range(0, 200, 2)), list(range(1, 200, 2)))) as m_cub, \
         patch("data.fgvc_aircraft.get_aircraft_imb_class_splits", return_value=(list(range(0, 100, 2)), list(range(1, 100, 2)))) as m_air, \
         patch("data.stanford_cars.get_scars_imb_class_splits", return_value=(list(range(0, 196, 2)), list(range(1, 196, 2)))) as m_car:
        for ds, mock_fn, exp_k in (("cub", m_cub, 100), ("aircraft", m_air, 50), ("scars", m_car, 98)):
            ns = argparse.Namespace(dataset_name=ds, use_ssb_splits=True, imb_ratio=10)
            ns = get_class_splits(ns)
            mock_fn.assert_called_once_with(10)
            assert len(ns.train_classes) == exp_k and ns.train_classes[0] == 0 and ns.train_classes[1] == 2


def test_remapped_taxonomy_exactness() -> None:
    # Verify remapped species index -> orig_cls -> true order & family on real SSB splits!
    for ds, trees, o_col, f_col in (
        ("cub", birds_trees, 1, 2),
        ("aircraft", aircraft_trees, 2, 1),
        ("scars", cars_trees, 1, None),
    ):
        ns = get_class_splits(argparse.Namespace(dataset_name=ds, use_ssb_splits=True, imb_ratio=None))
        orig_classes = [int(c) for c in list(ns.train_classes) + list(ns.unlabeled_classes)]
        mapper = _RemappedTaxonomyMapper(orig_classes, trees, order_col=o_col, family_col=f_col)
        test_ids = torch.tensor([0, 1, len(ns.train_classes) - 1, len(ns.train_classes), len(orig_classes) - 1])
        out = mapper(test_ids)
        if f_col is not None:
            orders, fams = out
            for j, rid in enumerate(test_ids.tolist()):
                oc = orig_classes[rid]
                assert int(orders[j]) == trees[oc][o_col] - 1
                assert int(fams[j]) == trees[oc][f_col] - 1
        else:
            orders = out
            for j, rid in enumerate(test_ids.tolist()):
                oc = orig_classes[rid]
                assert int(orders[j]) == trees[oc][o_col] - 1


def test_plda_capward_swgcd_and_full_seal_step() -> None:
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    dim, K, C = 768, 10, 20

    centers = rng.normal(size=(C, dim)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=-1, keepdims=True)
    xl = np.vstack([centers[c] + 0.1 * rng.normal(size=(6, dim)) for c in range(K)]).astype(np.float32)
    yl = np.repeat(np.arange(K, dtype=np.int64), 6)
    xu = np.vstack([centers[c] + 0.1 * rng.normal(size=(8, dim)) for c in range(C)]).astype(np.float32)
    yu = np.repeat(np.arange(C, dtype=np.int64), 8)

    sowf = SpectralOpenWorldFilter(mode="dual_pow", shrinkage="oas", class_balanced_w=True)
    tr = sowf.fit(xl, yl, xu)
    zu = tr.transform(xu)
    assert zu.shape == xu.shape and np.isfinite(zu).all()

    cw = eb_ward_merge(zu, num_classes=C, xl=tr.transform(xl), yl=yl, mode="eb_ward", seed=0)
    assert cw["pred"].shape == (len(xu),)

    lt = rng.normal(size=(len(xu), C)).astype(np.float32)
    ev = eval_locked_3seed(xl, yl, xu, yu, xu, yu, C=C, K=K, logits_du=lt, logits_test=lt, seeds=(0,), include_hyb50=True)
    assert "raw_te_cw" in ev and "plda_te_cw" in ev and "hyb50_te_cw" in ev and "head_te_mac" in ev

    buf = OnlineSOWFBuffer(dim=dim, mode="dual_pow").cpu()
    buf.refresh(xl, yl, xu, is_epoch0=True)

    # Verify prefix + tail forward matches full backbone & clone_tail_blocks strips 4 register tokens
    bb = _DummyViT(dim=dim, n_blocks=4, n_reg=4)
    x_in = torch.randn(16, 16)
    prefix = forward_frozen_prefix(bb, x_in, grad_from_block=3)
    h = bb.norm(forward_blocks_from(prefix, bb, start=3))
    cls_split, patches = split_cls_patches(h, bb)
    assert patches.shape == (16, 3, dim)
    assert torch.allclose(cls_split, bb(x_in), atol=1e-5)

    ep0_tail, ep0_norm = clone_tail_blocks(bb, grad_from_block=3)
    z_ep0 = forward_cloned_cls(prefix, ep0_tail, ep0_norm, bb)
    assert torch.allclose(z_ep0, cls_split, atol=1e-5)

    # Verify short-epoch DistillLoss (epochs=5 < default warmup=30) never crashes
    d_short = DistillLoss(min(30, 5), 5, 2, 0.07, 0.04)
    assert len(d_short.teacher_temp_schedule) == 5

    # Full SEAL + SW-GCD loss backward on BOTH 3-level and 2-level models
    s_args = argparse.Namespace(n_views=2, device=torch.device("cpu"))
    smooth_ce = _LabelSmoothingLoss()
    sup_con = SupConLoss()
    for is_three, model in (
        (True, vit_threeHeads_v2(_DummyViT(dim=dim), in_dim=dim, num_class=38, num_superclass=13, num_fine=C, nlayers=2)),
        (False, vit_twoHeads_v2(_DummyViT(dim=dim), in_dim=dim, num_class=0, num_superclass=9, num_fine=C, nlayers=2)),
    ):
        cls_feat = model.backbone(x_in)
        outputs = model(x_in)
        sim_cos = _hierarchical_similarity(outputs[0][0], outputs[1][0], outputs[2][0], method="cos")
        sim_euc = _hierarchical_similarity(outputs[0][0], outputs[1][0], outputs[2][0], method="euc")
        mask_lab = torch.tensor([True, True, True, True, False, False, False, False])
        y_sp = torch.arange(8) % K
        y_ord = torch.arange(8) % (13 if is_three else 9)
        y_fam = (torch.arange(8) % 38) if is_three else None
        labels_list = [y_ord, y_fam, y_sp]

        loss = cls_feat.new_tensor(0.0)
        for lvl in range(3):
            if not is_three and lvl == 1:
                continue
            sp, so = outputs[lvl][0].float(), outputs[lvl][1].float()
            loss = loss + d_short(so, so.detach(), 0)
            cl_a, lb_a, sm_a = info_nce_logits_smooth(sp, sim_cos[lvl], s_args, similarity="cos")
            cl_d, lb_d, sm_d = info_nce_logits_smooth(sp, sim_euc[lvl], s_args, similarity="euc")
            loss = loss + 0.5 * smooth_ce(cl_a, lb_a, sm_a, 0.5) + 0.5 * smooth_ce(cl_d, lb_d, sm_d, 0.5)
            pair = F.normalize(torch.cat([f[mask_lab].unsqueeze(1) for f in sp.chunk(2)], dim=1), dim=-1)
            loss = loss + sup_con(pair, labels=labels_list[lvl][mask_lab])

        l_srd = spectral_relational_distill_loss(cls_feat, cls_feat.detach(), buf, z_ep0=cls_feat.detach(), n_views=2)
        total = loss + l_srd
        assert torch.isfinite(total)
        total.backward()

    # Verify M_sf / M_fo init + update for both 3-level and 2-level (strictly on CPU)
    cpu = torch.device("cpu")
    mapper3 = _RemappedTaxonomyMapper(list(range(C)), birds_trees, order_col=1, family_col=2)
    M_sf, M_fo, kf, _ = _init_hierarchy_matrices(list(range(K)), C, 38, 13, mapper3, True, device=cpu)
    M_sf, M_fo = _update_hierarchy_matrices(
        torch.randn(32, C), torch.randn(32, 13), torch.randn(32, 38),
        M_sf, M_fo, list(range(K)), kf, C, 38, True, momentum=0.9, update_thd=0.0,
    )
    assert torch.allclose(M_sf.sum(dim=1), torch.ones(C), atol=1e-4)
    assert torch.allclose(M_fo.sum(dim=1), torch.ones(38), atol=1e-4)

    mapper2 = _RemappedTaxonomyMapper(list(range(C)), cars_trees, order_col=1, family_col=None)
    M_sf2, M_fo2, kf2, _ = _init_hierarchy_matrices(list(range(K)), C, 0, 9, mapper2, False, device=cpu)
    M_sf2, M_fo2 = _update_hierarchy_matrices(
        torch.randn(32, C), torch.randn(32, 9), None,
        M_sf2, M_fo2, list(range(K)), kf2, C, 0, False, momentum=0.9, update_thd=0.0,
    )
    assert M_fo2 is None and torch.allclose(M_sf2.sum(dim=1), torch.ones(C), atol=1e-4)


def test_split_files_present() -> None:
    assert (ROOT / "data_uq_idxs_bacon" / "cifar100_k80_imb50" / "l_k_uq_idxs.pt").is_file()
    assert (ROOT / "data_uq_idxs_bacon" / "cub200_ssb_k100_imb10" / "l_k_uq_idxs.pt").is_file()
    assert (ROOT / "splits" / "imagenet100" / "imageNet_100_LT_train_cmc.txt").is_file()


if __name__ == "__main__":
    test_class_splits_and_imb_precedence()
    test_remapped_taxonomy_exactness()
    test_plda_capward_swgcd_and_full_seal_step()
    test_split_files_present()
    print("ALL AUDITED SEAL + PLDA + CW + SW TESTS PASSED!")
