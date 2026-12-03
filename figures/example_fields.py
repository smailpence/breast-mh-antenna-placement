# -*- coding: utf-8 -*-
"""For Fig. 2(a): field amplitude of candidate positions 1, 13 and 24 on the example slice (example_data.npz, t1).

Does not load the whole dataset. data/dataset_ali24.npz is an uncompressed zip. Only the block of the example slice
(24 x 128 x 128, about 3 MB) is read from Ez.npy. Check: in the same block the amplitudes of candidates 3, 11 and 19
must equal fig1_E2, fig1_E10 and fig1_E18 in example_data.npz. Output: example_fields.npz (example_data.npz is not modified).
"""
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
z = np.load(HERE / "example_data.npz")
R = 1
pid = int(z[f"t{R}_meta"][0]); tis = z[f"t{R}_tissue"]; pm = tis > 0
with zipfile.ZipFile(ROOT / "data" / "dataset_ali24.npz") as zf:
    assert zf.getinfo("Ez.npy").compress_type == 0, "Ez.npy is compressed, the block cannot be read"
    with zf.open("pids.npy") as f:
        pids = np.lib.format.read_array(f).tolist()
    with zf.open("tissue.npy") as f:
        ver = np.lib.format.read_magic(f)
        shape_t, _, dt_t = np.lib.format.read_array_header_1_0(f) if ver == (1, 0) else np.lib.format.read_array_header_2_0(f)
        j = pids.index(pid); nb = int(np.prod(shape_t[1:])) * dt_t.itemsize
        f.seek(f.tell() + j * nb); tis_ds = np.frombuffer(f.read(nb), dt_t).reshape(shape_t[1:])
    assert np.array_equal(tis_ds, tis), "slice mismatch (the tissue map differs)"
    with zf.open("Ez.npy") as f:
        ver = np.lib.format.read_magic(f)
        shape, fortran, dt = np.lib.format.read_array_header_1_0(f) if ver == (1, 0) else np.lib.format.read_array_header_2_0(f)
        assert not fortran and shape[1:] == (24, 128, 128), shape
        nb = int(np.prod(shape[1:])) * dt.itemsize
        f.seek(f.tell() + j * nb); Ez = np.frombuffer(f.read(nb), dt).reshape(shape[1:])
amp = np.abs(Ez).astype(np.float64)
for k in (2, 10, 18):                                    # check: same as the three stored fields?
    ref = z[f"fig1_E{k}"].astype(np.float64)
    assert np.isnan(ref[~pm]).all() and np.allclose(amp[k][pm], ref[pm], rtol=1e-5), f"candidate {k + 1} does not match the stored field"
out = {}
for k in (0, 12, 23):                                 # candidates 1, 13 and 24
    m = np.full(pm.shape, np.nan); m[pm] = amp[k][pm]; out[f"E{k}"] = m.astype(np.float32)
np.savez_compressed(HERE / "example_fields.npz", pid=pid, **out)
print(f"pid {pid} (index {j} in the dataset): fields of candidates 1, 13 and 24 written; candidates 3, 11 and 19 match the stored fields (check passed)")
