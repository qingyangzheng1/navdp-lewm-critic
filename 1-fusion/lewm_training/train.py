import os
import numpy as np
from functools import partial
from pathlib import Path

import hydra
import lightning as pl
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from torch.utils.data import ConcatDataset
from lightning.pytorch.loggers import WandbLogger
from omegaconf import OmegaConf, open_dict

from jepa import JEPA
from module import ARPredictor, Embedder, MLP, SIGReg
from utils import ModelObjectCallBack

# ==========================================
# 1. Lightweight Transform (only responsible for type conversion)
# ==========================================
class BulletproofTransform:
    def __init__(self, img_size, normalizers):
        """Maintain parameter signature compatibility, but reduce CPU load"""
        self.img_size = img_size 
        self.normalizers = normalizers

    def __call__(self, step_dict):
        # Only convert numpy to tensor and adjust dimensions (T, H, W, C) -> (T, C, H, W)
        if 'pixels' in step_dict:
            px = step_dict['pixels']
            if isinstance(px, np.ndarray):
                px = torch.from_numpy(px)
            if px.ndim == 4 and px.shape[-1] == 3:
                px = px.permute(0, 3, 1, 2)
            # Preserve the original uint8 state to save CPU computational power and inter-process communication bandwidth
            step_dict['pixels'] = px
            
        # Action vector normalization (vectors are very small; CPU processing is sufficient)
        for col, (mean, std) in self.normalizers.items():
            if col in step_dict:
                val = step_dict[col]
                if not torch.is_tensor(val):
                    val = torch.from_numpy(np.array(val))
                step_dict[col] = (val.float() - mean) / std
        return step_dict

# ==========================================
# 2. GPU-accelerated forward propagation
# ==========================================
def lejepa_forward(self, batch, stage, cfg):
    """
Perform image preprocessing on the GPU side here (Resize & Norm)
    """
    # --- GPU Image Acceleration Pipeline ---
    px = batch["pixels"].float() # Convert to float
    if px.max() > 2.0: px.div_(255.0) # Scale to [0, 1]
    
    B, T, C, H, W = px.shape
    px_flat = px.flatten(0, 1) # (B*T, C, H, W)
    
    # Bilinear interpolation on an A100 GPU is several orders of magnitude faster than on the CPU
    if px_flat.shape[-1] != cfg.img_size:
        px_flat = torch.nn.functional.interpolate(
            px_flat, size=(cfg.img_size, cfg.img_size), 
            mode='bilinear', antialias=True
        )
    
    # GPU normalization
    mean = torch.tensor([0.485, 0.456, 0.406], device=px.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=px.device).view(1, 3, 1, 1)
    px_flat = (px_flat - mean) / std
    
    # Write back to batch and restore dimensions
    batch["pixels"] = px_flat.view(B, T, C, cfg.img_size, cfg.img_size)

    # --- Subsequent JEPA Logic ---
    ctx_len = cfg.wm.history_size
    n_preds = cfg.wm.num_preds
    lambd = cfg.loss.sigreg.weight

    batch["action"] = torch.nan_to_num(batch["action"], 0.0)
    output = self.model.encode(batch)

    emb = output["emb"] 
    act_emb = output["act_emb"]

    ctx_emb = emb[:, :ctx_len]
    ctx_act = act_emb[:, : ctx_len]

    tgt_emb = emb[:, n_preds: n_preds + ctx_len] 
    pred_emb = self.model.predict(ctx_emb, ctx_act) 

    output["pred_loss"] = (pred_emb - tgt_emb).pow(2).mean()
    output["sigreg_loss"] = self.sigreg(emb.transpose(0, 1))
    output["loss"] = output["pred_loss"] + lambd * output["sigreg_loss"]

    # [Insert these two lines of "zero-gradient camouflage" code directly below this]:
    if hasattr(self.model.encoder, "embeddings") and hasattr(self.model.encoder.embeddings, "mask_token"):
        output["loss"] = output["loss"] + 0.0 * self.model.encoder.embeddings.mask_token.sum()

    losses_dict = {f"{stage}/{k}": v.detach() for k, v in output.items() if "loss" in k}
    self.log_dict(losses_dict, on_step=True, sync_dist=True, prog_bar=True)
    return output

@hydra.main(version_base=None, config_path="./config/train", config_name="lewm")
def run(cfg):
    # --- Dataset Mounting ---
    data_kwargs = dict(cfg.data.dataset)
    file_paths = data_kwargs.pop("filenames", None)
    
    datasets = []
    print(f"\n🚀 Start distributed cache engine, preload metadata index...")
    for fp in file_paths:
        ds = swm.data.HDF5Dataset(
            fp, 
            **data_kwargs, 
            keys_to_cache=[], 
            transform=None
        )
        datasets.append(ds)
        
    ref_dataset = datasets[0]
    normalizers = {}
    
    with open_dict(cfg):
        keys_to_load = cfg.data.dataset.get("keys_to_load", ["pixels", "action"])
        for col in keys_to_load:
            if col.startswith("pixels"): continue
            col_data = ref_dataset.get_col_data(col)
            data = torch.from_numpy(np.array(col_data))
            data = data[~torch.isnan(data).any(dim=1)]
            mean = data.mean(0, keepdim=True)
            std = torch.clamp(data.std(0, keepdim=True), min=1e-6)
            normalizers[col] = (mean, std)
            setattr(cfg.wm, f"{col}_dim", ref_dataset.get_dim(col))

    transform_pipeline = BulletproofTransform(cfg.img_size, normalizers)
    for ds in datasets:
        ds.transform = transform_pipeline

    dataset = ConcatDataset(datasets) if len(datasets) > 1 else datasets[0]
    rnd_gen = torch.Generator().manual_seed(cfg.seed)
    train_set, val_set = spt.data.random_split(dataset, lengths=[cfg.train_split, 1 - cfg.train_split], generator=rnd_gen)

    train = torch.utils.data.DataLoader(train_set, **cfg.loader, shuffle=True, drop_last=True, generator=rnd_gen)
    val = torch.utils.data.DataLoader(val_set, **cfg.loader, shuffle=False, drop_last=False)
    
    # --- Model and Optimizer ---
    encoder = spt.backbone.utils.vit_hf(cfg.encoder_scale, patch_size=cfg.patch_size, image_size=cfg.img_size, pretrained=False)
    hidden_dim = encoder.config.hidden_size
    embed_dim = cfg.wm.get("embed_dim", hidden_dim)
    effective_act_dim = cfg.data.dataset.get("frameskip", 1) * cfg.wm.get("action_dim", 16)

    world_model = JEPA(
        encoder=encoder,
        predictor=ARPredictor(num_frames=cfg.wm.history_size, input_dim=embed_dim, hidden_dim=hidden_dim, output_dim=hidden_dim, **cfg.predictor),
        action_encoder=Embedder(input_dim=effective_act_dim, emb_dim=embed_dim),
        projector=MLP(input_dim=hidden_dim, output_dim=embed_dim, hidden_dim=2048),
        pred_proj=MLP(input_dim=hidden_dim, output_dim=embed_dim, hidden_dim=2048)
    )

    module = spt.Module(
        model=world_model,
        sigreg=SIGReg(**cfg.loss.sigreg.kwargs),
        forward=partial(lejepa_forward, cfg=cfg),
        optim={'model_opt': {"modules": 'model', "optimizer": dict(cfg.optimizer), 
                             "scheduler": {"type": "LinearWarmupCosineAnnealingLR"}, "interval": "epoch"}}
    )

    # --- trainer ---
    run_dir = Path(os.environ.get("WB_RUN_DIR", str(Path(__file__).resolve().parent)))
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. copy the config and drop conflicting keys
    trainer_cfg = dict(cfg.trainer)
    trainer_cfg.pop("strategy", None)  # drop if present to avoid duplicate strategy

    # 2. build the Trainer
    trainer = pl.Trainer(
        **trainer_cfg,
        strategy="ddp_find_unused_parameters_true",  # force DDP
        callbacks=[ModelObjectCallBack(dirpath=run_dir, filename=cfg.output_model_name)],
        logger=WandbLogger(**cfg.wandb.config) if cfg.wandb.enabled else None
    )

    data_mod = spt.data.DataModule(train=train, val=val)
    resume_ckpt = os.environ.get("WB_RESUME_CKPT") or None

    if resume_ckpt:
        print(f"Resuming training from checkpoint: {resume_ckpt}")

    trainer.fit(model=module, datamodule=data_mod, ckpt_path=resume_ckpt)

if __name__ == "__main__":
    run()