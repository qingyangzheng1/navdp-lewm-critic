"""PackedH5Dataset: serve LeWM training clips from uncompressed memmaps created
by pack_h5.py.

The clip indexing logic (episode -> clip start -> frames [start:start+span] taken
every `frameskip`) is IDENTICAL to stable_worldmodel.data.HDF5Dataset and to
RamH5Dataset, so training on the packed cache is byte-for-byte equivalent on the
selected episodes -- only the storage backend changes (memmap instead of h5).

Layout expected under <cache_dir>/<key>/:
    pix.npy (N,224,224,3) uint8, act.npy (N,16) float32, eplen.npy (E,) int64
"""
import os

import numpy as np
import torch
from torch.utils.data import Dataset


class PackedH5Dataset(Dataset):
    def __init__(
        self,
        key,
        cache_dir="/dev/shm/lewm_cache",
        frameskip=5,
        num_steps=4,
        transform=None,
        max_clips=None,
        seed=0,
        verbose=True,
    ):
        self.key = key
        self.frameskip = int(frameskip)
        self.num_steps = int(num_steps)
        self.span = self.num_steps * self.frameskip
        self.transform = transform

        d = f"{cache_dir}/{key}"
        # /dev/shm is tmpfs (memory disk): contents are lost after restart/power outage (directory still exists but is empty).
        # If the cache is lost, report an error that can be followed directly, rather than a cryptic FileNotFoundError.
        missing = [fn for fn in ("pix.npy", "act.npy", "eplen.npy") if not os.path.exists(f"{d}/{fn}")]
        if missing:
            raise FileNotFoundError(
                f"packed cache missing under {d}: {missing}\n"
                f"-> regenerate it first:  python pack_h5.py 24   (idempotent, ~15 min, 365GB)\n"
                f"   NOTE: cache lives on tmpfs /dev/shm and is LOST ON REBOOT. "
                f"Training weights under the run_dir are on disk and are NOT affected."
            )
        self.pix = np.load(f"{d}/pix.npy", mmap_mode="r")
        self.act = np.load(f"{d}/act.npy", mmap_mode="r")
        eplen = np.load(f"{d}/eplen.npy").astype(np.int64)

        offsets = np.concatenate([[0], np.cumsum(eplen)]).astype(np.int64)
        clip_counts = np.maximum(eplen - self.span + 1, 0)
        total_clips = int(clip_counts.sum())

        keep_frac = 1.0
        if max_clips is not None:
            keep_frac = min(1.0, float(max_clips) / max(total_clips, 1))
        rng = np.random.default_rng(seed)
        selected = [
            e for e in range(len(eplen)) if clip_counts[e] > 0 and rng.random() < keep_frac
        ]

        self.ep_off = []
        self.ep_len = []
        self.clip_indices = []
        for e in selected:
            L = int(eplen[e])
            off = int(offsets[e])
            if L < self.span:
                continue
            li = len(self.ep_off)
            self.ep_off.append(off)
            self.ep_len.append(L)
            for start in range(0, L - self.span + 1):
                self.clip_indices.append((li, start))
        self.ep_off = np.asarray(self.ep_off, dtype=np.int64)
        self.ep_len = np.asarray(self.ep_len, dtype=np.int64)

        if verbose:
            print(
                f"[PackedH5] {key}: episodes={len(self.ep_off)} "
                f"clips={len(self.clip_indices)} (total={total_clips}) "
                f"N={self.pix.shape[0]}",
                flush=True,
            )

    def __len__(self):
        return len(self.clip_indices)

    def _load_slice(self, ep_local, start, end):
        # Mirrors stable_worldmodel.data.HDF5Dataset._load_slice:
        #   * non-action cols are frame-skipped: data[::frameskip]
        #   * action keeps the FULL span (so the 16-dim normalizer applies),
        #     and is reshaped to (num_steps, frameskip*act_dim) in __getitem__
        #     AFTER the transform has run.
        off = int(self.ep_off[ep_local])
        g0, g1 = off + start, off + end
        steps = {}

        p = self.pix[g0:g1:self.frameskip]     # (num_steps,224,224,3) strided view, no 20-frame copy
        steps["pixels"] = torch.from_numpy(np.array(p)).permute(0, 3, 1, 2)

        a = self.act[g0:g1]                    # (span,16) float32 -- NOT frame-skipped
        # np.array(copy) keeps the tensor writable (memmap slices are read-only and
        # torch warns otherwise); dtype matches HDF5Dataset (float32).
        steps["action"] = torch.from_numpy(np.array(a, dtype=np.float32))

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
            return np.asarray(self.act)        # (N,16), same as HDF5Dataset keys_to_cache
        raise NotImplementedError(f"get_col_data: {col}")

    def get_dim(self, col):
        if col == "action":
            return int(self.act.shape[1])
        raise NotImplementedError(f"get_dim: {col}")
