"""Case study (Section 8): which side of the joint fails, and why.

The structured mapped mesh splits every cell along the same diagonal, so it is
not mirror-symmetric about the weld centerline. This check reruns the base
case and the two symmetric fusion-line variants (smooth V groove, straight
lines) of e4_butt_weld.py on

  * the mirrored triangulation ("\\": every cell along the other diagonal), and
  * a mirror-symmetric triangulation ("sym": "/" for x > 0, "\\" for x < 0),

with the same nodes, horizon, load ramp and solver as the base case.
Snapshots go to data/processed/e4/<name>.{json,npz}; the comparison with the
runs on the standard triangulation goes to data/processed/e4_mesh_symmetry.json.
"""
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import e4_butt_weld as e4  # noqa: E402

BASE = dict(nx=200, ny=50, delta=0.12)
SPECS = [
    dict(name="sym_base", diagonal="sym", **BASE),
    dict(name="sym_Vsmooth", diagonal="sym", geom=dict(wave_amp=0.0), **BASE),
    dict(name="sym_straight", diagonal="sym", geom=dict(wave_amp=0.0, straight=True), **BASE),
    dict(name="mirror_base", diagonal="\\", **BASE),
    dict(name="mirror_Vsmooth", diagonal="\\", geom=dict(wave_amp=0.0), **BASE),
]
REF = {"sym_base": "base", "sym_Vsmooth": "geom_Vsmooth", "sym_straight": "geom_straight",
       "mirror_base": "base", "mirror_Vsmooth": "geom_Vsmooth"}


def summary(r):
    sides = r["crack"]["sides"]
    return dict(diagonal=r.get("diagonal", "/"), Pc=r["Pc"], viol=r["viol"],
                initiation=r["initiation"]["nearest_feature"],
                initiation_x=r["initiation"]["x"],
                bm_fraction=r["crack"]["zone_fraction"]["BM"],
                through={k: bool(v["through"]) for k, v in sides.items()},
                coverage={k: float(v["coverage"]) for k, v in sides.items()},
                angle_deg={k: (float(v["angle_deg"]) if v["angle_deg"] == v["angle_deg"] else None)
                           for k, v in sides.items()},
                mass={k: float(v["mass"]) for k, v in sides.items()})


if __name__ == "__main__":
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(5, maxtasksperchild=1) as pool:
        runs = list(pool.imap(e4.run_spec, SPECS, chunksize=1))
    out = {}
    for spec, r in zip(SPECS, runs):
        r["diagonal"] = spec["diagonal"]
        e4.save_run(r)
        ref = json.loads((e4.SNAP / f"{REF[spec['name']]}.json").read_text())
        out[spec["name"]] = dict(run=summary(r), reference=REF[spec["name"]],
                                 reference_run=summary(ref),
                                 dPc_rel=r["Pc"] / ref["Pc"] - 1.0)
        s = out[spec["name"]]["run"]
        print(f"  {spec['name']:15s} Pc={s['Pc']:.5f} ({100 * out[spec['name']]['dPc_rel']:+.2f}% vs "
              f"{REF[spec['name']]}) init={s['initiation']} through={s['through']} "
              f"angle={s['angle_deg']} BM={s['bm_fraction']:.2f} viol={s['viol']}", flush=True)
    (ROOT / "data" / "processed" / "e4_mesh_symmetry.json").write_text(
        json.dumps(dict(runs=out, wall_s=time.perf_counter() - t0), indent=1))
    print(f"done in {time.perf_counter() - t0:.0f}s -> data/processed/e4_mesh_symmetry.json")
