#!/usr/bin/env python3
"""
Round 20 Track 3: Reproducible Deterministic Master Audit & Integrity Verification
across all Arcus Grid source invariants and Research Rounds 7-20.
Deterministic seed 20261261; strictly read-only on all repo files outside round20.
"""
import csv
import glob
import json
import math
import os
import time
from collections import Counter, defaultdict

SEED = 20261261
VAL_PATH = "/root/Projekte/Youtube/research/recording_all_validation.json"
CSV_PATH = "/root/Projekte/Youtube/research/arcus_source.csv"
RES_DIR = "/root/Projekte/Youtube/research"
OUT_PATH = "/root/Projekte/Youtube/research/round20/arcus_master_summary_r7_r20.json"

COLS = "ABCDEF"
CLRS = "ROYGBIV"
CLR_IDX = {c: i for i, c in enumerate(CLRS)}
OYGBIV_MAP = [-1, 2, 1, 4, 3, 6, 5]


def main():
    t0 = time.time()
    with open(VAL_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    recs = raw["records"]

    n_all = len(recs)
    n_strict_xy = sum(1 for r in recs if r["morse_character_statuses"][1] == "identified")
    n_all_id = sum(1 for r in recs if r["all_characters_identified"])
    n_strict_mclr = sum(1 for r in recs if r["morse_character_statuses"][2] in ("identified", "identified_terminal_fragment") and r["morse"][2] in CLRS)
    n_strict_all = sum(1 for r in recs if r["strictly_supported_for_constraint_tests"])

    by_v = defaultdict(list)
    for r in recs:
        by_v[r["video"]].append(r)
    for v in by_v:
        by_v[v].sort(key=lambda r: r["position"])

    n_strict_videos = sum(1 for v in range(1, 97) if all(r["strictly_supported_for_constraint_tests"] for r in by_v[v]))

    # Exact (M, V) counts on 563 strict
    mv_cnt = Counter((r["morse"], r["visual"]) for r in recs if r["strictly_supported_for_constraint_tests"])
    n_unique_mv = len(mv_cnt)
    n_rep_types_mv = sum(1 for c in mv_cnt.values() if c > 1)
    n_pairs_mv = sum(c * (c - 1) // 2 for c in mv_cnt.values())

    # Vxy -> Mcol MI (576)
    cx = Counter(r["visual"][:2] for r in recs)
    cy = Counter(r["morse"][0] for r in recs)
    cxy = Counter((r["visual"][:2], r["morse"][0]) for r in recs)
    mi_vxy_mcol = sum((cnt / n_all) * math.log2((cnt * n_all) / (cx[vx] * cy[mc])) for (vx, mc), cnt in cxy.items())

    # Vclr uniq/vid and XOR==1
    vclr_uniqs = [len({r["visual"][2] for r in by_v[v]}) for v in range(1, 97)]
    vclr_xor1 = sum(
        1 for v in range(1, 97) for k in range(5)
        if OYGBIV_MAP[CLR_IDX[by_v[v][k]["visual"][2]]] == CLR_IDX[by_v[v][k + 1]["visual"][2]]
    )

    # Inner 4x4 self-matches (Mxy == Vxy)
    self_matches = [r for r in recs if r["morse_character_statuses"][1] == "identified" and r["visual"][:2] == r["morse"][:2]]
    inner_4x4 = [r for r in self_matches if r["visual"][0] in "BCDE" and r["visual"][1] in "2345"]

    # Duplicate YT link check in arcus_source.csv
    links = Counter()
    with open(CSV_PATH, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            links[row["Link"].strip()] += 1
    dup_links = {k: v for k, v in links.items() if v > 1}

    # Audit Rounds 7..20 files & parseable JSONs
    rounds_audit = {}
    for rn in range(7, 21):
        rdir = os.path.join(RES_DIR, f"round{rn}")
        if not os.path.isdir(rdir):
            rounds_audit[f"round{rn}"] = {"exists": False}
            continue
        files = sorted(os.listdir(rdir))
        json_ok = []
        json_err = []
        txts = []
        for fn in files:
            fp = os.path.join(rdir, fn)
            if fn.endswith(".json"):
                try:
                    with open(fp, "r", encoding="utf-8") as jf:
                        json.load(jf)
                    json_ok.append(fn)
                except Exception as e:
                    json_err.append((fn, str(e)))
            elif fn.endswith(".txt") or fn.endswith(".md"):
                txts.append((fn, os.path.getsize(fp)))
        rounds_audit[f"round{rn}"] = {
            "exists": True,
            "n_files": len(files),
            "json_ok": len(json_ok),
            "json_err": json_err,
            "reports": txts,
        }

    # Pull key metrics from Rounds 15-20 JSONs
    highlights = {}
    try:
        r19_t4 = json.load(open(os.path.join(RES_DIR, "round19/arcus_r19_track4_results.json")))
        highlights["R19_master_causal_bits"] = {
            reg: {
                "n": d["DirB_mem"]["n"],
                "M0": d["DirB_mem"]["base"],
                "DirB_mem": d["DirB_mem"]["cand"],
                "gain": d["DirB_mem"]["gain"],
                "z": d["DirB_mem"]["z"],
            }
            for reg, d in r19_t4["regimes"].items()
        }
    except Exception as e:
        highlights["R19_err"] = str(e)

    try:
        r17_t3 = json.load(open(os.path.join(RES_DIR, "round17/arcus_r17_track3_results.json")))
        highlights["R17_changepoints"] = {
            row["observable"]: {"split_V": row["V01_96"]["split_after_video"], "z": row["V01_96"]["z"], "p": row["V01_96"]["max_p"]}
            for row in r17_t3["changepoint_atlas"]
        }
    except Exception as e:
        highlights["R17_err"] = str(e)

    elapsed = time.time() - t0
    out = {
        "meta": {"seed": SEED, "elapsed_s": elapsed},
        "core_invariants": {
            "n_all": n_all, "n_strict_xy": n_strict_xy, "n_all_id": n_all_id,
            "n_strict_mclr": n_strict_mclr, "n_strict_all": n_strict_all, "n_strict_videos": n_strict_videos,
            "n_unique_strict_MV": n_unique_mv, "n_repeated_strict_MV": n_rep_types_mv, "n_pairs_strict_MV": n_pairs_mv,
            "MI_Vxy_Mcol_576_bits": mi_vxy_mcol,
            "Vclr_uniq_per_vid_mean": sum(vclr_uniqs) / 96.0,
            "Vclr_XOR1_count_of_480": vclr_xor1,
            "self_matches_Vxy_eq_Mxy": len(self_matches),
            "self_matches_inner_4x4": len(inner_4x4),
            "csv_duplicate_youtube_links": dup_links,
        },
        "rounds_7_to_20_integrity": rounds_audit,
        "highlights": highlights,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Track 3 Master Audit done in {elapsed:.2f}s")
    print("Core invariants:", out["core_invariants"])
    for rk, rv in rounds_audit.items():
        if rv["exists"]:
            print(f"  {rk:8s}: files={rv['n_files']:2d} json_ok={rv['json_ok']} err={len(rv['json_err'])} reports={[x[0] for x in rv['reports']]}")


if __name__ == "__main__":
    main()
