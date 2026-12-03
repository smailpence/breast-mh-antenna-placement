"""Regenerates the E11 summary from the stored CSV with five decimals (to avoid double rounding).

The same summarize() function and the same bootstrap seed are used. The values rounded to three decimals are checked to equal e11_summary.txt.
python experiments/e11_paper_numbers.py [dir]
"""
import re
import sys
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "experiments"))
from e2b_grad import dev_patients                 # noqa: E402
from e11_target_sensitivity import summarize, E1          # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results" / "E11_2026-11-28"
d = pd.read_csv(out / "e11_targets.csv")
dev = dev_patients(pd.read_csv(E1 / "e1_targets.csv").patient.to_numpy())
t5 = summarize(d, dev, 0.0, nd=5)
t3 = (out / "e11_summary.txt").read_text(encoding="utf-8")

num = r"(\d+\.\d+) \[(\d+\.\d+), (\d+\.\d+)\]"
a = re.findall(num, t5); b = re.findall(num, t3)
assert len(a) == len(b) > 0, (len(a), len(b))
for x, y in zip(a, b):
    assert all(abs(float(u) - float(v)) <= 0.000505 for u, v in zip(x, y)), (x, y)
body = t5.split("\n", 1)[1]
(out / "e11_summary_5digits.txt").write_text("E11 summary, five decimals (e11_paper_numbers.py, from e11_targets.csv)\n" + body + "\n", encoding="utf-8")
print(f"{len(a)} intervals equal e11_summary.txt at three decimals; written: {out / 'e11_summary_5digits.txt'}")
