"""Verification of the 24-source dataset (checks D1-D6 and D8; D7 is in the E0 script).

D1 file list           all expected slices are present, no extra ones
D2 shape and values    Ez [P, 24, 128, 128], no NaN, no all-zero row
D3 tissue map          eps and sigma equal those of the earlier set
D4 antenna order       the point of maximum |Ez| of each row lies in the direction of its own source (deviation < 7.5 degrees)
D5 earlier fields      relative L2 difference in tissue between row 3 i and earlier antenna i (< 0.5% expected)
D6 Helmholtz residual  the residual of the new 16 rows is at the same level as that of the earlier 8 rows
D8 reciprocity         E_a(r_b) = E_b(r_a), for source pairs inside the grid

python prep/verify_dataset24.py [--tag S1]
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_erosion
from scipy.interpolate import RegularGridInterpolator

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[1]
REF = HERE / "data" / "dataset_ali.npz"        # earlier 8-antenna dataset; not included, see README
S1 = ["6L_51", "6L_52", "18L_34", "22L_39", "25L_29", "88L_23", "94L_32", "102L_12", "103L_33", "112L_37"]
C0, EPS0, F0 = 299792458.0, 8.854187817e-12, 2.45e9
OMEGA = 2 * np.pi * F0
K2H2 = (OMEGA / C0 * 1e-3) ** 2
R_RING = 70.0


def residual_mask(fine, d=2):
    m = fine > 0
    keep = np.zeros_like(m)
    for lab in np.unique(fine[m]):
        keep |= binary_erosion(fine == lab, iterations=d, border_value=0)
    return keep & binary_erosion(m, iterations=d, border_value=0)


def helm_rel(E, eps, sig, mask):
    """[K] relative Helmholtz residual: ||lap E + (k0 h)^2 eps_c E|| / ||(k0 h)^2 eps_c E|| over the mask."""
    ec = eps - 1j * sig / (OMEGA * EPS0)
    Ep = np.pad(E, ((0, 0), (1, 1), (1, 1)))
    lap = Ep[:, 2:, 1:-1] + Ep[:, :-2, 1:-1] + Ep[:, 1:-1, 2:] + Ep[:, 1:-1, :-2] - 4 * E
    r = lap + K2H2 * ec * E
    react = K2H2 * ec * E
    return np.sqrt((np.abs(r[:, mask]) ** 2).sum(1) / (np.abs(react[:, mask]) ** 2).sum(1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="S1"); a = ap.parse_args()
    suffix = f"_{a.tag}" if a.tag else ""
    z = np.load(HERE / "data" / f"dataset_ali24{suffix}.npz", allow_pickle=False)
    ref = np.load(REF, allow_pickle=False)
    names = [str(n) for n in z["name"]]; P = len(names)
    rpos = {str(n): i for i, n in enumerate(ref["name"])}
    ri = np.array([rpos[n] for n in names])
    Ez = z["Ez"]; old = ref["Ez"][ri]                     # complex64; complex128 per slice in precision-sensitive operations
    tissue = z["tissue"]; fine = z["tissue_fine"]
    x, y = z["x_mm"].astype(float), z["y_mm"].astype(float)
    X, Y = np.meshgrid(x, y)
    ang = np.deg2rad(z["ant_deg"]); src = np.stack([R_RING * np.cos(ang), R_RING * np.sin(ang)], 1)
    rep = {}; L = []

    # D1
    expected = S1 if a.tag == "S1" else [str(n) for n in ref["name"]]
    miss = sorted(set(expected) - set(names)); extra = sorted(set(names) - set(expected))
    rep["D1"] = dict(ok=not miss and not extra, missing=miss, extra=extra)
    L.append(f"D1 file list: {P} slices, {len(miss)} missing, {len(extra)} extra -> {'PASSED' if rep['D1']['ok'] else 'FAILED'}")

    # D2
    nan = 0; zero_rows = 0                                # slice by slice: np.abs on the full array needed 1.4 GB of extra memory
    for p in range(P):
        nan += int(np.isnan(Ez[p]).sum()); zero_rows += int((np.abs(Ez[p]).reshape(24, -1).max(-1) == 0).sum())
    rep["D2"] = dict(ok=Ez.shape[1:] == (24, 128, 128) and nan == 0 and zero_rows == 0, shape=list(Ez.shape), nan=nan, zero_rows=zero_rows)
    L.append(f"D2 shape {tuple(Ez.shape)}, NaN {nan}, zero rows {zero_rows} -> {'PASSED' if rep['D2']['ok'] else 'FAILED'}")

    # D3
    de = float(np.abs(z["eps"] - ref["eps"][ri]).max()); ds = float(np.abs(z["sigma"] - ref["sigma"][ri]).max())
    rep["D3"] = dict(ok=de < 1e-4 and ds < 1e-5, max_eps_diff=de, max_sigma_diff=ds)
    L.append(f"D3 tissue map: max difference eps {de:.1e}, sigma {ds:.1e} -> {'PASSED' if rep['D3']['ok'] else 'FAILED'}")

    # D4: the maximum |Ez| is searched in air only (r > 63.5 mm). For a source outside the grid, the maximum falls in some slices
    # in the tissue just below it (6 cases in 938 slices, at most 11.5 degrees), not an ordering error.
    air = (np.hypot(X, Y) > 63.5).ravel()
    dev = np.zeros((P, 24))
    for p in range(P):
        A_ = np.where(air[None], np.abs(Ez[p]).reshape(24, -1), 0).argmax(1)
        r, c = np.divmod(A_, 128)
        dev[p] = np.rad2deg(np.angle(np.exp(1j * (np.arctan2(y[r], x[c]) - ang))))
    rep["D4"] = dict(ok=bool(np.abs(dev).max() < 7.5), max_dev_deg=float(np.abs(dev).max()))
    L.append(f"D4 antenna order: max direction deviation {np.abs(dev).max():.1f} degrees (threshold 7.5) -> {'PASSED' if rep['D4']['ok'] else 'FAILED'}")

    # D5
    tm = tissue > 0
    rel = np.zeros((P, 8)); best_row = np.zeros((P, 8), int)
    for p in range(P):
        m = tm[p]; Ep = Ez[p][:, m].astype(np.complex128)
        for i in range(8):
            ref_i = old[p, i][m].astype(np.complex128)
            d_all = np.linalg.norm(Ep - ref_i[None], axis=1) / np.linalg.norm(ref_i)
            rel[p, i] = d_all[3 * i]; best_row[p, i] = int(d_all.argmin())
    rep["D5"] = dict(ok=bool(rel.max() < 0.005), max_rel=float(rel.max()), median_rel=float(np.median(rel)),
                     row_match=bool((best_row == 3 * np.arange(8)[None]).all()), per_slice_max=dict(zip(names, rel.max(1).round(5).tolist())))
    L.append(f"D5 overlap with the earlier 8 fields: relative L2 median {np.median(rel):.2e}, max {rel.max():.2e} (threshold 5e-3); "
             f"nearest new row to each earlier antenna is 3i: {'yes' if rep['D5']['row_match'] else 'NO'} -> {'PASSED' if rep['D5']['ok'] else 'FAILED'}")

    # D6
    h_old = np.zeros((P, 8)); h_new = np.zeros((P, 24))
    eps_n, sig_n, eps_r, sig_r = z["eps"], z["sigma"], ref["eps"], ref["sigma"]   # read once (npz reopens the file on every access)
    for p in range(P):
        msk = residual_mask(fine[p])
        h_new[p] = helm_rel(Ez[p].astype(np.complex128), eps_n[p].astype(float), sig_n[p].astype(float), msk)
        h_old[p] = helm_rel(old[p].astype(np.complex128), eps_r[ri[p]].astype(float), sig_r[ri[p]].astype(float), msk)
    new16 = np.delete(h_new, np.arange(0, 24, 3), axis=1)
    ok6 = np.median(new16) < 1.5 * np.median(h_old) and np.percentile(new16, 95) < 1.5 * np.percentile(h_old, 95)
    rep["D6"] = dict(ok=bool(ok6), old8_median=float(np.median(h_old)), old8_p95=float(np.percentile(h_old, 95)),
                     new16_median=float(np.median(new16)), new16_p95=float(np.percentile(new16, 95)),
                     same_rows_median=float(np.median(h_new[:, ::3])))
    L.append(f"D6 Helmholtz residual: earlier 8 median {100 * np.median(h_old):.2f}% (95th percentile: {100 * np.percentile(h_old, 95):.2f}%), "
             f"new 16 median {100 * np.median(new16):.2f}% (95th percentile: {100 * np.percentile(new16, 95):.2f}%) -> {'PASSED' if ok6 else 'FAILED'}")

    # D8 reciprocity: sources inside the grid
    inside = np.flatnonzero((np.abs(src) < 62.5).all(1))
    errs = []
    for p in range(P):
        itp = [RegularGridInterpolator((y, x), Ez[p, k].astype(np.complex128)) for k in range(24)]
        for ia, ka in enumerate(inside):
            for kb in inside[ia + 1:]:
                eab = itp[ka]([[src[kb, 1], src[kb, 0]]])[0]; eba = itp[kb]([[src[ka, 1], src[ka, 0]]])[0]
                errs.append(abs(eab - eba) / max(abs(eab), abs(eba)))
    errs = np.array(errs)
    rep["D8"] = dict(ok=bool(np.median(errs) < 0.02), n_pairs=int(len(errs)), median_rel=float(np.median(errs)), p95_rel=float(np.percentile(errs, 95)))
    L.append(f"D8 reciprocity: {len(inside)} sources inside the grid, {len(errs)} pairs, relative difference median {np.median(errs):.1e}, 95th percentile {np.percentile(errs, 95):.1e} "
             f"-> {'PASSED' if rep['D8']['ok'] else 'FAILED'}")

    txt = "\n".join(L); print(txt)
    (HERE / "prep" / f"verify24{suffix}_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    (HERE / "prep" / f"verify24{suffix}_summary.txt").write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
