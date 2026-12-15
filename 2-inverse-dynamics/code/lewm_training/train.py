import os
from functools import partial
from pathlib import Path

import hydra
import lightning as pl
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from lightning.pytorch.loggers import WandbLogger
from omegaconf import OmegaConf, open_dict

from jepa import JEPA
from module import ARPredictor, Embedder, MLP, SIGReg
from inv_dyn import InvDynHead, inv_dyn_loss
from opf import (
    FactorInterface,
    projector_orthogonality_loss,
    factor_activity_loss,
    encoder_variance_loss,
    factor_prediction_loss,
)
from fast_transforms import imagenet_norm
from utils import get_column_normalizer, get_img_preprocessor, ModelObjectCallBack
from ram_dataset import RamH5Dataset

def lejepa_forward(self, batch, stage, cfg):
    """encode observations, predict next states, compute losses."""

    ctx_len = cfg.wm.history_size
    n_preds = cfg.wm.num_preds
    lambd = cfg.loss.sigreg.weight

    # If pixel normalization is deferred to the GPU (data.gpu_img_norm=True), at this point the batch is already on the device,
    # pixels remain uint8. In-place/device-local normalization; the formula is bit-for-bit identical to ToImage+Normalize.
    if batch["pixels"].dtype != torch.float32:
        batch = {**batch, "pixels": imagenet_norm(batch["pixels"])}

    # Replace NaN values with 0 (occurs at sequence boundaries)
    batch["action"] = torch.nan_to_num(batch["action"], 0.0)

    # Fix: The dataset reshapes the action into frameskip*16=80 dimensions, but the action_encoder has already reverted to 16 dimensions (see above).
    # Here, take the [last 16 dimensions] as the single-step pose to feed to the encoder and inverse dynamics head.
    # Note: Which frame (first/last) from the original 80-dimensional space is used for training must be aligned with the old checkpoint — by default, the last frame is used;
    # if evaluation is abnormal after retraining (especially for the inverse dynamics head/rollout direction), prioritize checking this slice (changing -_act_dim: to :_act_dim uses the first frame).
    _act_dim = cfg.wm.action_dim
    batch = {**batch, "action": batch["action"][..., -_act_dim:]}

    output = self.model.encode(batch)

    emb = output["emb"]  # (B, T, D)
    act_emb = output["act_emb"]

    ctx_emb = emb[:, :ctx_len]
    ctx_act = act_emb[:, : ctx_len]

    tgt_emb = emb[:, n_preds:] # label

    # ... The preceding part is feature extraction, yielding the historical trajectory ctx_emb and the future true labels tgt_emb ...
    # 1. Derivation of dynamic evolution
    # Using the historical state and action, compute \hat{z}
    pred_emb = self.model.predict(ctx_emb, ctx_act) # pred

    # LeWM loss
    # 2. First term: prediction loss L_{pred} (dynamic approximation)
    # Minimize the mean squared error (MSE) between the predicted \hat{z} and the true future z
    # Mathematical expression: || \hat{z} - z ||^2_2
    #
    # ---- OPF (JEPA-Anything) branch ----
    # If factor_interface is disabled, project both the prediction and the target into an orthogonal factor space to compute MSE
    # (when P is orthogonal and complete, this loss ≡ the original full-vector MSE, which provides free decoupling regularization without altering the inference path),
    # and add three regularizers: orthogonal constraint / factor activation / encoder activation.
    P = getattr(self.model, "factor_interface", None)
    sigreg_loss = self.sigreg(emb.transpose(0, 1))
    output["sigreg_loss"] = sigreg_loss
    if P is not None:
        opf = cfg.wm.get("opf", {})
        pred_f = P.decompose(pred_emb)            # (B, T, K, r)
        tgt_f = P.decompose(tgt_emb)              # The target is not detached (per the paper, basis/prediction gradients need to be propagated back to the target encoder).
        output["pred_loss"] = factor_prediction_loss(pred_f, tgt_f)
        output["orth_loss"] = projector_orthogonality_loss(P.basis, reduction="sum")
        output["fac_loss"] = factor_activity_loss(tgt_f, min_std=opf.get("min_std", 0.1))
        loss = (output["pred_loss"]
                + lambd * sigreg_loss
                + opf.get("weight_orth", 1.0) * output["orth_loss"]
                + opf.get("weight_fac", 1.0) * output["fac_loss"])
        if opf.get("weight_enc", 0.0) > 0.0:
            output["enc_loss"] = encoder_variance_loss(ctx_emb, min_std=opf.get("min_std", 0.1))
            loss = loss + opf.get("weight_enc", 0.0) * output["enc_loss"]
    else:
        output["pred_loss"] = (pred_emb - tgt_emb).pow(2).mean()
        loss = output["pred_loss"] + lambd * sigreg_loss

    # ---- Inverse dynamics/grounding auxiliary loss (training side; active only when inv_dyn_head is disabled)----
    # Motivation see inv_dyn.py: force the encoder to encode "pose" into the latent state, addressing the issue of "the latent state failing to extract the target direction".
    inv_head = getattr(self.model, "inv_dyn_head", None)
    if inv_head is not None:
        output["inv_loss"] = inv_dyn_loss(
            inv_head, emb, batch["action"], cfg.wm.inv_dyn.get("weight", 0.5)
        )
        loss = loss + output["inv_loss"]

    # 4. Overall objective for gradient descent
    output["loss"] = loss

    losses_dict = {f"{stage}/{k}": v.detach() for k, v in output.items() if "loss" in k}
    self.log_dict(losses_dict, on_step=True, sync_dist=True)
    return output

@hydra.main(version_base=None, config_path="./config/train", config_name="lewm_invdyn")
def run(cfg):
    # ---- Optional: global random seed (active when cfg.seed_all=True; disabled by default, original behavior unchanged verbatim)----
    if cfg.get("seed_all", False):
        pl.seed_everything(int(cfg.seed), workers=True)
        print(f"[seed] pl.seed_everything({cfg.seed}, workers=True)", flush=True)

    #########################
    ##       dataset       ##
    #########################

    # ---- Data loading: supports RAM caching of a subset (eliminates h5 random read IO bottleneck) ----
    # When ram_cache.enabled=True, preload the selected subset (drawn proportionally from the three materials) into memory, clip index logic
    # Byte-for-byte identical to the original HDF5Dataset (see ram_dataset.py + validate_ram.py); otherwise, follow the original HDF5Dataset path.
    data_block = cfg.data.dataset
    frameskip = int(data_block.get("frameskip", 5))
    num_steps = int(data_block.get("num_steps", 4))  # From wm.num_preds + wm.history_size (after eval parsing)
    fps = data_block.get("filenames", None)
    if fps is None:
        fp = data_block.get(
            "filename",
            data_block.get("dataset_name", data_block.get("name", "<REPO_ROOT>/<DATA_ROOT>/navdp_single")),
        )
        fps = [fp] if isinstance(fp, str) else list(fp)

    packed_cfg = data_block.get("packed_cache", {})
    ram_cfg = data_block.get("ram_cache", {})
    if packed_cfg.get("enabled", False):
        # Use pack_h5.py to generate an uncompressed memmap cache (eliminates the lzf decompression bottleneck; see the header comment in pack_h5.py).
        from packed_dataset import PackedH5Dataset
        cache_dir = packed_cfg.get("cache_dir", "/dev/shm/lewm_cache")
        _mc = packed_cfg.get("max_clips_per_material", None)
        sub_datasets = []
        for fp in fps:
            _key = fp.rstrip("/").split("/")[-1]
            sub_datasets.append(
                PackedH5Dataset(
                    _key, cache_dir=cache_dir, frameskip=frameskip,
                    num_steps=num_steps, transform=None, max_clips=_mc,
                )
            )
    elif ram_cfg.get("enabled", False):
        import h5py
        # Total number of clips for each material, with target_clips allocated proportionally (ensuring the distribution across the three materials matches that of the full set).
        totals = []
        for fp in fps:
            with h5py.File(fp + ".h5", "r") as _f:
                _el = _f["ep_len"][:]
                totals.append(max(int((_el - (num_steps * frameskip) + 1).clip(0).sum()), 1))
        total_all = max(sum(totals), 1)
        target = int(ram_cfg.get("target_clips", total_all))
        sub_datasets = []
        for fp, _t in zip(fps, totals):
            _mc = max(1, int(target * _t / total_all))
            sub_datasets.append(
                RamH5Dataset(
                    fp, frameskip=frameskip, num_steps=num_steps, transform=None,
                    max_clips=_mc, seed=int(ram_cfg.get("seed", 3072)),
                )
            )
    else:
        data_kwargs = dict(data_block)
        for _k in ("filename", "dataset_name", "name", "filenames"):
            data_kwargs.pop(_k, None)
        sub_datasets = [
            swm.data.HDF5Dataset(fp, **data_kwargs, transform=None) for fp in fps
        ]

    # Normalizer (only for action; pixels are not normalized). All sub-datasets have the same schema; you can build it from the first (replica) one.
    # pixels' ImageNet normalization: by default, it uses stable_pretraining's ToImage+Resize, but it is
    # Frame-by-frame Python loop, empirically ~1.6s per 256-batch (~4x the data bottleneck). When fast_img_norm=True
    # Replace with vectorized FastImageNetNorm (bit-for-bit identical to the former, see validate_fast_pre.py).
    if data_block.get("gpu_img_norm", False):
        # Preferred: keep pixels as uint8 through DataLoader (154 MB per batch vs. 616 MB for float32),
        # delay normalization to the training step on the GPU (see lejepa_forward). Measured DataLoader throughput ceiling
        # is determined by the byte count of collate/pin/shm (~300 MB/s); thus, the 4x transmission overhead is directly eliminated here.
        pre = None
        print("[data] pixel ImageNet norm DEFERRED TO GPU (uint8 through DataLoader)")
    elif data_block.get("fast_img_norm", False):
        from fast_transforms import FastImageNetNorm
        pre = FastImageNetNorm(source="pixels", target="pixels")
        print("[data] using FastImageNetNorm (vectorized; bit-exact vs get_img_preprocessor)")
    else:
        pre = get_img_preprocessor(source='pixels', target='pixels', img_size=cfg.img_size)
    with open_dict(cfg):
        nz = get_column_normalizer(sub_datasets[0], "action", "action")
        setattr(cfg.wm, "action_dim", sub_datasets[0].get_dim("action"))
    transform = (
        spt.data.transforms.Compose(nz) if pre is None
        else spt.data.transforms.Compose(pre, nz)
    )
    for ds in sub_datasets:
        ds.transform = transform
    dataset = (
        torch.utils.data.ConcatDataset(sub_datasets)
        if len(sub_datasets) > 1
        else sub_datasets[0]
    )

    rnd_gen = torch.Generator().manual_seed(cfg.seed)
    train_set, val_set = spt.data.random_split(
        dataset, lengths=[cfg.train_split, 1 - cfg.train_split], generator=rnd_gen
    )

    train = torch.utils.data.DataLoader(train_set, **cfg.loader, shuffle=True, drop_last=True, generator=rnd_gen)
    val = torch.utils.data.DataLoader(val_set, **cfg.loader, shuffle=False, drop_last=False)
    
    ##############################
    ##       model / optim      ##
    ##############################

    encoder = spt.backbone.utils.vit_hf(
        cfg.encoder_scale,
        patch_size=cfg.patch_size,
        image_size=cfg.img_size,
        pretrained=False,
        use_mask_token=False,
    )

    hidden_dim = encoder.config.hidden_size
    embed_dim = cfg.wm.get("embed_dim", hidden_dim)
    # Fix: revert action_encoder dimension to 16 (aligned with the deployed ckpt / brain_server inference side).
    # Previously, frameskip(5)*action_dim(16)=80 was used; retraining would produce an 80-dimensional encoder, which would be discarded entirely at the inference side (16 dimensions) → rollout fails.
    effective_act_dim = cfg.wm.action_dim

    predictor = ARPredictor(
        num_frames=cfg.wm.history_size,
        input_dim=embed_dim,
        hidden_dim=hidden_dim,
        output_dim=hidden_dim,
        **cfg.predictor,
    )

    action_encoder = Embedder(input_dim=effective_act_dim, emb_dim=embed_dim)
    
    # Fix: projector/pred_proj normalization layers must match the deployed ckpt (measured ckpt uses LayerNorm).
    # Previously, BatchNorm1d was used here, which was inconsistent with the brain_server inference side (and the checkpoint), resulting in misalignment of the latent space distribution.
    projector = MLP(
        input_dim=hidden_dim,
        output_dim=embed_dim,
        hidden_dim=2048,
        norm_fn=torch.nn.LayerNorm,
    )

    predictor_proj = MLP(
        input_dim=hidden_dim,
        output_dim=embed_dim,
        hidden_dim=2048,
        norm_fn=torch.nn.LayerNorm,
    )

    # ---- OPF (JEPA-Anything) Optional Orthogonal Factor Analysis Basis ----
    # Instantiated only when cfg.wm.opf.enabled=True; otherwise, the original LeWM flow remains unchanged.
    factor_interface = None
    opf_cfg = cfg.wm.get("opf", {})
    if opf_cfg.get("enabled", False):
        factor_interface = FactorInterface(
            dim=embed_dim,
            K=opf_cfg.get("num_factors", 4),
            r=opf_cfg.get("factor_dim", None),  # None -> embed_dim // K
        )
        print(
            f"[OPF] enabled: K={factor_interface.K}, r={factor_interface.r}, "
            f"dim={factor_interface.dim} (K*r={factor_interface.K * factor_interface.r})"
        )

    world_model = JEPA(
        encoder=encoder,
        predictor=predictor,
        action_encoder=action_encoder,
        projector=projector,
        pred_proj=predictor_proj,
        factor_interface=factor_interface,
    )

    # ---- Optional: Hot start from "object ckpt" (cfg.wm.init_object_ckpt, default None ⇒ not active)----
    # Note: The object ckpt is the JEPA module itself, saved using torch.save; it is not in Lightning’s state_dict format.
    # Here, weight injection is performed directly via load_state_dict, and key names are printed for verification (strict=False makes it extremely easy to silently drop parameters).
    _init_ckpt = cfg.wm.get("init_object_ckpt", None)
    if _init_ckpt:
        _obj = torch.load(_init_ckpt, map_location="cpu", weights_only=False)
        _sd = _obj.state_dict()
        _miss, _unexp = world_model.load_state_dict(_sd, strict=False)
        print(f"[init] warm-start from {_init_ckpt}")
        print(f"[init] keys in ckpt = {len(_sd)}")
        print(f"[init] missing (in model, not in ckpt) = {list(_miss)}")
        print(f"[init] unexpected (in ckpt, not in model) = {list(_unexp)}")
        _unexp_bad = [k for k in _unexp
                  if not k.startswith("factor_interface")
                  and not k.startswith("encoder.embeddings.mask_token")]
        _miss_bad = [k for k in _miss if not k.startswith("inv_dyn_head")]
        print(f"[init] Allowlist Release: factor_interface.* x{len(_unexp) - len(_unexp_bad)}"
              f"(Intentional discarding of the OPF factor basis), inv_dyn_head.* x{len(_miss) - len(_miss_bad)}")
        assert len(_unexp_bad) == 0, f"Key name mismatch, likely inconsistent structure:{_unexp_bad}"
        assert len(_miss_bad) == 0, f"Missing Key (Not inv_dyn_head):{_miss_bad}"

    # ---- Optional: Reverse Kinematics/Grounding Head (auxiliary supervision on the training side; not constructed at all when enabled=False)----
    _inv = cfg.wm.get("inv_dyn", {})
    if _inv.get("enabled", False):
        world_model.inv_dyn_head = InvDynHead(
            dim=embed_dim,
            out_dim=effective_act_dim,
            hidden=_inv.get("hidden", 1024),
            dropout=_inv.get("dropout", 0.0),
        )
        print(
            f"[inv_dyn] enabled: weight={_inv.get('weight', 0.5)}, dim={embed_dim}, "
            f"out_dim={effective_act_dim}, hidden={_inv.get('hidden', 1024)}"
        )

    optimizers = {
        'model_opt': {
            "modules": 'model',
            "optimizer": dict(cfg.optimizer),
            "scheduler": {"type": "LinearWarmupCosineAnnealingLR"},
            "interval": "epoch",
        },
    }

    data_module = spt.data.DataModule(train=train, val=val)
    world_model = spt.Module(
        model = world_model,
        sigreg = SIGReg(**cfg.loss.sigreg.kwargs),
        forward=partial(lejepa_forward, cfg=cfg),
        optim=optimizers,
    )

    ##########################
    ##       training       ##
    ##########################

    run_id = cfg.get("subdir") or ""
    run_dir = Path(swm.data.utils.get_cache_dir(), run_id)

    logger = None
    if cfg.wandb.enabled:
        logger = WandbLogger(**cfg.wandb.config)
        logger.log_hyperparams(OmegaConf.to_container(cfg))

    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w") as f:
        OmegaConf.save(cfg, f)

    object_dump_callback = ModelObjectCallBack(
        dirpath=run_dir, filename=cfg.output_model_name, epoch_interval=1,
    )

    trainer = pl.Trainer(
        **cfg.trainer,
        callbacks=[object_dump_callback],
        num_sanity_val_steps=1,
        logger=logger,
        enable_checkpointing=True,
    )

    manager = spt.Manager(
        trainer=trainer,
        module=world_model,
        data=data_module,
        ckpt_path=run_dir / f"{cfg.output_model_name}_weights.ckpt",
    )

    manager()
    return


if __name__ == "__main__":
    run()
