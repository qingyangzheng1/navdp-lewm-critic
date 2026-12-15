"""pack_h5: parallel transcode of the three navdp h5 files into uncompressed
numpy memmaps under a fast cache dir (default /dev/shm/lewm_cache).

Why this exists
---------------
The h5 `pixels` datasets are lzf-compressed. Measured on this box:
  * single-process h5py read  -> ~47 MB/s  (lzf decompression is CPU-bound,
    single-threaded; raw NVMe dd is 933 MB/s, so storage is NOT the limit)
  * the read rate scales ~linearly across processes (4 procs ~= 4x)
  * hssd chunks are (100,224,224,3) while a training clip only needs a 20-frame
    span -> extra chunk-granularity read amplification

So we transcode ONCE, in parallel, into flat uncompressed memmaps. After that the
training loop never decompresses anything and reads at RAM/NVMe speed.

Layout (per material key = basename of the h5 prefix):
    <cache>/<key>/pix.npy    uint8   (N, 224, 224, 3)
    <cache>/<key>/act.npy    float32 (N, 16)
    <cache>/<key>/eplen.npy  int64   (E,)
    <cache>/<key>/meta.json  {'done':1,'N':N,'A':A}

Usage:
    python pack_h5.py [procs]            # default procs = 24
    LEWM_CACHE=/other/dir python pack_h5.py
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import h5py
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

MATS = {
    "navdp_replica": "<REPO_ROOT>/<DATA_ROOT>/replica_trajectory_test/navdp_replica",
    "navdp_hssd": "<REPO_ROOT>/<DATA_ROOT>/hssd_trajectory_test/navdp_hssd",
    "navdp_matterport": "<REPO_ROOT>/<DATA_ROOT>/matterport_trajectory_test/navdp_matterport",
}
CACHE = os.environ.get("LEWM_CACHE", "/dev/shm/lewm_cache")
FRAME_BYTES = 224 * 224 * 3


def _pack_block(a):
    key, fp, lo, hi = a
    d = f"{CACHE}/{key}"
    pix = np.load(f"{d}/pix.npy", mmap_mode="r+")
    act = np.load(f"{d}/act.npy", mmap_mode="r+")
    with h5py.File(fp + ".h5", "r") as f:
        pix[lo:hi] = f["pixels"][lo:hi]
        act[lo:hi] = f["action"][lo:hi]
    pix.flush()
    act.flush()
    return hi - lo


def main(procs):
    os.makedirs(CACHE, exist_ok=True)
    print(f"[pack] cache={CACHE} procs={procs}", flush=True)
    for key, fp in MATS.items():
        d = f"{CACHE}/{key}"
        os.makedirs(d, exist_ok=True)
        meta_p = f"{d}/meta.json"
        with h5py.File(fp + ".h5", "r") as f:
            N = int(f["pixels"].shape[0])
            A = int(f["action"].shape[1])
            eplen = f["ep_len"][:].astype(np.int64)
        if os.path.exists(meta_p):
            m = json.load(open(meta_p))
            if m.get("done") and int(m.get("N", -1)) == N:
                print(f"[pack] {key}: already packed (N={N}), skip", flush=True)
                continue
        np.save(f"{d}/eplen.npy", eplen)
        # create + close the memmaps so children can open them r+
        mm = np.lib.format.open_memmap(f"{d}/pix.npy", mode="w+", dtype=np.uint8, shape=(N, 224, 224, 3))
        del mm
        mm = np.lib.format.open_memmap(f"{d}/act.npy", mode="w+", dtype=np.float32, shape=(N, A))
        del mm

        nblk = max(procs * 4, 32)
        edges = np.linspace(0, N, nblk + 1).astype(np.int64)
        args = [(key, fp, int(edges[i]), int(edges[i + 1])) for i in range(nblk) if edges[i + 1] > edges[i]]
        t0 = time.time()
        tot = 0
        with Pool(procs) as pool:
            for k, done in enumerate(pool.imap_unordered(_pack_block, args)):
                tot += done
                el = time.time() - t0
                if (k + 1) % 20 == 0 or k == len(args) - 1:
                    print(
                        f"[pack] {key}: {tot}/{N} frames {el:.0f}s "
                        f"{tot * FRAME_BYTES / 1e9 / max(el, 1e-3):.2f} GB/s",
                        flush=True,
                    )
        json.dump({"done": 1, "N": N, "A": A}, open(meta_p, "w"))
        print(f"[pack] {key}: DONE {N} frames in {time.time()-t0:.0f}s", flush=True)
    print("[pack] ALL DONE", flush=True)


if __name__ == "__main__":
    p = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    main(p)
