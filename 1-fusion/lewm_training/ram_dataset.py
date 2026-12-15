"""In-RAM cached dataset for LeWM training.

Loads a (optionally subsampled) set of episodes' pixels+action into RAM ONCE via
large sequential h5 block reads (this avoids the catastrophic read-amplification
caused by the h5 chunk shape (1109,14,14,1), which makes per-episode/seeking
reads ~256x slower). After loading, clips are served from RAM with the SAME clip
indexing logic as stable_worldmodel.data.HDF5Dataset, so the training pipeline is
byte-for-byte equivalent on the selected subset.
"""
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from collections import defaultdict


class RamH5Dataset(Dataset):
    def __init__(
        self,
        name,
        frameskip=5,
        num_steps=4,
        transform=None,
        keep_frac=1.0,
        seed=0,
        max_clips=None,
        block=200000,
        verbose=True,
    ):
        self.frameskip = int(frameskip)
        self.num_steps = int(num_steps)
        self.span = self.num_steps * self.frameskip
        self.transform = transform

        with h5py.File(name + ".h5", "r") as f:
            ep_len = f["ep_len"][:].astype(np.int64)
        offsets = np.concatenate([[0], np.cumsum(ep_len)]).astype(np.int64)
        clip_counts = np.maximum(ep_len - self.span + 1, 0)
        total_clips = int(clip_counts.sum())

        if max_clips is not None:
            keep_frac = min(1.0, float(max_clips) / max(total_clips, 1))
        rng = np.random.default_rng(seed)
        selected = [
            e
            for e in range(len(ep_len))
            if clip_counts[e] > 0 and rng.random() < keep_frac
        ]

        # ---- sequential block scan: read big contiguous slices, extract selected eps ----
        ep_acc_pix = defaultdict(list)
        ep_acc_act = defaultdict(list)
        total_frames = int(offsets[-1])
        with h5py.File(name + ".h5", "r") as f:
            pix = f["pixels"]
            act = f["action"]
            a = 0
            while a < total_frames:
                b = min(a + block, total_frames)
                pix_blk = pix[a:b]   # (b-a,224,224,3) uint8  -- one sequential read
                act_blk = act[a:b]   # (b-a,16)
                for e in selected:
                    s = int(offsets[e])
                    L = int(ep_len[e])
                    lo = max(s, a)
                    hi = min(s + L, b)
                    if hi > lo:
                        ep_acc_pix[e].append(pix_blk[lo - a : hi - a])
                        ep_acc_act[e].append(act_blk[lo - a : hi - a])
                a = b

        self.ep_pixels = []
        self.ep_action = []
        self.clip_indices = []
        new_offsets = [0]
        for e in selected:
            if not ep_acc_pix[e]:
                continue
            pa = np.ascontiguousarray(np.concatenate(ep_acc_pix[e], axis=0))
            aa = np.ascontiguousarray(np.concatenate(ep_acc_act[e], axis=0))
            self.ep_pixels.append(pa)
            self.ep_action.append(aa)
            L = pa.shape[0]
            for start in range(0, L - self.span + 1):
                self.clip_indices.append((len(self.ep_pixels) - 1, start))
            new_offsets.append(new_offsets[-1] + L)

        self.new_offsets = np.array(new_offsets, dtype=np.int64)
        self.new_ep_len = np.array([a.shape[0] for a in self.ep_pixels], dtype=np.int64)
        self._action_cache = (
            np.concatenate(self.ep_action, axis=0)
            if self.ep_action
            else np.zeros((0, 16), dtype=np.float32)
        )
        if verbose:
            gb = sum(a.nbytes for a in self.ep_pixels) / 1e9
            print(
                f"[RamH5] {name.split('/')[-1]} total_clips={total_clips} "
                f"kept={len(self.clip_indices)} eps={len(self.ep_pixels)} "
                f"ram_pixels={gb:.1f}GB"
            )

    def __len__(self):
        return len(self.clip_indices)

    def _load_slice(self, ep_local, start, end):
        # mirrors stable_worldmodel.data.HDF5Dataset._load_slice:
        #   non-action cols are frame-skipped; action keeps the full span so the
        #   16-dim normalizer applies, then __getitem__ reshapes it to (num_steps,-1).
        p = self.ep_pixels[ep_local][start:end]      # (span,224,224,3) uint8
        p = p[:: self.frameskip]                     # (num_steps,224,224,3)
        steps = {
            "pixels": torch.from_numpy(np.ascontiguousarray(p)).permute(0, 3, 1, 2),
        }
        a = self.ep_action[ep_local][start:end]      # (span,16) -- NOT frame-skipped
        steps["action"] = torch.from_numpy(np.ascontiguousarray(a).astype(np.float32))
        return self.transform(steps) if self.transform else steps

    def __getitem__(self, idx):
        ep_local, start = self.clip_indices[idx]
        steps = self._load_slice(ep_local, start, start + self.span)
        if "action" in steps:
            steps["action"] = steps["action"].reshape(self.num_steps, -1)
        return steps

    # ---- compatibility with utils.get_column_normalizer / get_dim ----
    def get_col_data(self, col):
        if col == "action":
            return self._action_cache
        raise NotImplementedError(f"get_col_data: {col}")

    def get_dim(self, col):
        if col == "action":
            return int(self._action_cache.shape[1])
        raise NotImplementedError(f"get_dim: {col}")
