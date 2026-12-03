"""Converts the 24-source COMSOL output (<slice>_efield24.mat) into a single npz file.

The conventions are the same as in the build script of the earlier 8-antenna set:
  * Ez [24, 16384] is flattened in MATLAB column-major order -> reshape(24, 128, 128, order="F"),
  * in the .mat file x decreases with the column and y with the row -> both axes are flipped (package convention: row = y increasing, column = x increasing).
Slice id (pid), patient, side and tissue maps (tissue, tissue_fine, rho) are taken from dataset_ali.npz.
eps and sigma are read from the diel field of the new file itself; verify_dataset24.py checks whether they equal the earlier ones.

Output: data/dataset_ali24[_<tag>].npz
  pids, name, patient, side, slice [P]
  Ez [P, 24, 128, 128] complex64   (row k, 0-based: angle 90 + 15 k degrees; earlier antenna i = row 3 i)
  eps, sigma, rho [P, 128, 128] float32   tissue, tissue_fine [P, 128, 128] int8
  x_mm, y_mm [128]   ant_deg [24]

python prep/build_dataset24.py [--src <folder>] [--tag S1]
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import scipy.io as sio

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[1]
REF = HERE / "data" / "dataset_ali.npz"        # earlier 8-antenna dataset (slice ids, tissue maps, grid); not included, see README
NPOS = 24
ANT_DEG = 90.0 + 15.0 * np.arange(NPOS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(HERE / "data" / "raw_24ant" / "efield_2D_24ant"))
    ap.add_argument("--tag", default="S1", help="output name suffix; leave empty for the full set: --tag \"\"")
    a = ap.parse_args()
    t0 = time.time()
    files = sorted(Path(a.src).glob("*_efield24.mat"))
    if not files:
        raise SystemExit(f"no *_efield24.mat in {a.src}")
    ref = np.load(REF, allow_pickle=False)
    ref_names = [str(n) for n in ref["name"]]
    pos = {n: i for i, n in enumerate(ref_names)}
    stems = [f.name.replace("_efield24.mat", "") for f in files]
    missing = [s for s in stems if s not in pos]
    if missing:
        raise SystemExit(f"slices not in the earlier set: {missing}")
    order = sorted(range(len(files)), key=lambda i: pos[stems[i]])          # order of the earlier set
    idx = np.array([pos[stems[i]] for i in order])
    P = len(order)
    x_ref, y_ref = ref["x_mm"].astype(np.float64), ref["y_mm"].astype(np.float64)
    Ez = np.zeros((P, NPOS, 128, 128), np.complex64)
    eps = np.zeros((P, 128, 128), np.float32); sig = np.zeros_like(eps)
    for o, i in enumerate(order):
        d = sio.loadmat(files[i], squeeze_me=True, struct_as_record=False)["sonuclar"]   # struct name in the COMSOL export ("results")
        X, Y = np.asarray(d.X, float), np.asarray(d.Y, float)
        assert np.allclose(X[0, ::-1], x_ref) and np.allclose(Y[::-1, 0], y_ref), f"grid differs: {files[i].name}"
        E = np.asarray(d.Efield.Ez)
        assert E.shape == (NPOS, 128 * 128), f"{files[i].name}: Ez shape {E.shape}"
        Ez[o] = E.reshape(NPOS, 128, 128, order="F")[:, ::-1, ::-1]
        eps[o] = np.asarray(d.diel.perm, float)[::-1, ::-1]
        sig[o] = np.asarray(d.diel.cond, float)[::-1, ::-1]
    suffix = f"_{a.tag}" if a.tag else ""
    out = HERE / "data" / f"dataset_ali24{suffix}.npz"
    np.savez(out, pids=ref["pids"][idx], name=ref["name"][idx], patient=ref["patient"][idx], side=ref["side"][idx],
             slice=ref["slice"][idx], Ez=Ez, eps=eps, sigma=sig, rho=ref["rho"][idx], tissue=ref["tissue"][idx],
             tissue_fine=ref["tissue_fine"][idx], x_mm=ref["x_mm"], y_mm=ref["y_mm"], ant_deg=ANT_DEG)
    meta = dict(source=str(a.src), n_slices=P, names=[stems[i] for i in order], n_positions=NPOS,
                ant_deg=ANT_DEG.tolist(), ring_mm=70.0, frequency_hz=2.45e9,
                old_antenna_rows="earlier antenna i (0-based) = new row 3 i", built=time.strftime("%Y-%m-%d %H:%M"))
    out.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{out.name}: {P} slices, {out.stat().st_size / 1e6:.0f} MB ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
