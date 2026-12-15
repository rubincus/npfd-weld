"""E2: realized whitened noise of the inversion data against the stopping level.

The inversions of E2 (experiments/e2_inverse.py) and the multistart study
(experiments/e2_identifiability_checks.py) stop when the whitened residual
satisfies ||r||^2 <= 1.1 m, i.e. they use the nominal noise scale sqrt(m) of m
observations. The estimate of Theorem 4 involves instead the realized noise
norm. This script redraws the noise of each data set exactly as make_data does
(same generator, seed and array shapes: 42 candidate channels and 12 recorded
times, then the load record) and reports ||noise||/sqrt(m) for the selected
channels plus the load, next to the level sqrt(1.1) and to the final
discrepancy of each inversion. No forward solve is needed.

Output: data/processed/e2_noise.json
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed"
N_CAND, NSTEP = 2 * 7 * 3, 12          # 7 x 3 patch centers, x and y components; 12 recorded times

e2 = json.loads((OUT / "e2_results.json").read_text())
designs, inversions = e2["designs"], e2["inversions"]
cases = {"greedy8_n2": ("greedy_k8", 11), "uniform8_n2": ("uniform_k8", 11), "greedy8_n5": ("greedy_k8", 12)}
res = {}
for label, (design, seed) in cases.items():
    r = np.random.default_rng(seed)
    z_ch = r.standard_normal((N_CAND, NSTEP))
    z_ld = r.standard_normal(NSTEP)
    z = np.concatenate([z_ch[c] for c in designs[design]["sel"]] + [z_ld])
    res[label] = dict(seed=seed, m=int(z.size), noise_norm_over_sqrt_m=float(np.linalg.norm(z) / np.sqrt(z.size)),
                      final_discrepancy=float(inversions[label]["res_norm"]))
out = dict(stopping_level=float(np.sqrt(1.1)), cases=res)
(OUT / "e2_noise.json").write_text(json.dumps(out, indent=1))
for k, v in res.items():
    print(f"{k}: m={v['m']}, ||noise||/sqrt(m)={v['noise_norm_over_sqrt_m']:.4f}, "
          f"final discrepancy={v['final_discrepancy']:.4f}, level={out['stopping_level']:.4f}")
print("-> data/processed/e2_noise.json")
