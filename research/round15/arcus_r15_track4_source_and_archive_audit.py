#!/usr/bin/env python3
"""
Round 15 Track 4: Recording-Batch (file_index, play_block, source_block),
Source-Transcript Discrepancies, Audio Metrics & YouTube Video-ID Metadata Audit.
Deterministic seed 20261242; strictly read-only on repo validation & source files.
"""
import base64
import csv
import json
import math
import random
import time
from collections import Counter, defaultdict

SEED = 20261242
VAL_PATH = "/root/Projekte/Youtube/research/recording_all_validation.json"
TSV_PATH = "/root/Projekte/Youtube/research/recording_all_audio_video_summary.tsv"
CSV_PATH = "/root/Projekte/Youtube/research/arcus_source.csv"
OUT_PATH = "/root/Projekte/Youtube/research/round15/arcus_r15_track4_results.json"

COLS = "ABCDEF"
CLRS = "ROYGBIV"
CLR_IDX = {c: i for i, c in enumerate(CLRS)}


def load_all():
    with open(VAL_PATH, "r", encoding="utf-8") as f:
        val = json.load(f)
    recs = val["records"]
    tsv_by_v = {}
    with open(TSV_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            tsv_by_v[int(row["video"])] = row
    csv_by_v = {}
    with open(CSV_PATH, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Video col: 'Arcus Grid 000001'
            vnum = int(row["Video"].strip().split()[-1])
            csv_by_v[vnum] = row
    return val, recs, tsv_by_v, csv_by_v


def gen_105_pairings():
    out = []
    for single in range(7):
        rem = [x for x in range(7) if x != single]
        subs = []
        def rec(r, cur):
            if not r:
                subs.append(cur)
                return
            a = r[0]
            for i in range(1, len(r)):
                rec(r[1:i] + r[i + 1:], cur + [(a, r[i])])
        rec(rem, [])
        for prs in subs:
            s = set()
            for u, w in prs:
                s.add((u, w))
                s.add((w, u))
            lbl = "/".join(CLRS[u] + CLRS[w] for u, w in prs)
            out.append((lbl, s))
    return out


def anova_f_perm(groups, rng, n_perm=500):
    """Exact SSB/SSW permutation test across g groups of floats."""
    vals = []
    sizes = []
    for grp in groups:
        vals.extend(grp)
        sizes.append(len(grp))
    N = len(vals)
    mu = sum(vals) / N
    def ssb(seq):
        off = 0
        tot = 0.0
        for sz in sizes:
            if sz > 0:
                gm = sum(seq[off:off + sz]) / sz
                tot += sz * (gm - mu) ** 2
            off += sz
        return tot
    obs = ssb(vals)
    nulls = []
    arr = list(vals)
    for _ in range(n_perm):
        rng.shuffle(arr)
        nulls.append(ssb(arr))
    n_mu = sum(nulls) / n_perm
    n_sd = math.sqrt(sum((x - n_mu) ** 2 for x in nulls) / n_perm)
    z = (obs - n_mu) / n_sd if n_sd > 1e-12 else 0.0
    p = (1 + sum(1 for x in nulls if x >= obs)) / (n_perm + 1)
    return {"obs_ssb": obs, "null_mean": n_mu, "z": z, "p": p}


def main():
    t0 = time.time()
    rng = random.Random(SEED)
    val, recs, tsv_by_v, csv_by_v = load_all()

    by_v = defaultdict(list)
    for r in recs:
        by_v[r["video"]].append(r)

    # 1. File index, play_block, source_block mapping & batch effects
    file_vids = defaultdict(set)
    play_vids = defaultdict(set)
    srcblk_vids = defaultdict(set)
    vid_meta = {}
    for v in range(1, 97):
        v_recs = sorted(by_v[v], key=lambda r: r["position"])
        fidx = v_recs[0]["file_index"]
        pblk = v_recs[0]["play_block"]
        sblk = int(tsv_by_v[v]["source_block"])
        ums = float(tsv_by_v[v]["unit_ms"])
        fms = float(tsv_by_v[v]["fit_rms_ms"])
        file_vids[fidx].add(v)
        play_vids[pblk].add(v)
        srcblk_vids[sblk].add(v)
        # Check same file_index across all 6 pos
        assert len({r["file_index"] for r in v_recs}) == 1
        assert len({r["play_block"] for r in v_recs}) == 1

        # Compute per-video features
        # Vclr XOR==1 transitions (5 transitions)
        vc_xor1 = sum(
            1 for k in range(5)
            if ((CLR_IDX[v_recs[k]["visual"][2]] + 1) ^ (CLR_IDX[v_recs[k + 1]["visual"][2]] + 1)) == 1
        )
        # Mrow lag-2 match (if v >= 3 and strict XY)
        mr_lag2_matches = None
        if v >= 3:
            prev2 = sorted(by_v[v - 2], key=lambda r: r["position"])
            cnt_valid = 0
            cnt_hit = 0
            for a, b in zip(v_recs, prev2):
                if a["morse_character_statuses"][1] == "identified" and b["morse_character_statuses"][1] == "identified":
                    cnt_valid += 1
                    if a["morse"][1] == b["morse"][1]:
                        cnt_hit += 1
            mr_lag2_matches = cnt_hit / cnt_valid if cnt_valid > 0 else None

        vid_meta[v] = {
            "v": v, "file_index": fidx, "play_block": pblk, "source_block": sblk,
            "unit_ms": ums, "fit_rms_ms": fms, "vc_xor1": vc_xor1 / 5.0,
            "mr_lag2": mr_lag2_matches,
        }

    file_summary = {}
    for fidx in sorted(file_vids):
        vs = sorted(file_vids[fidx])
        # Compute contiguous runs
        runs = []
        s = e = vs[0]
        for x in vs[1:]:
            if x == e + 1:
                e = x
            else:
                runs.append([s, e])
                s = e = x
        runs.append([s, e])
        l2_vals = [vid_meta[v]["mr_lag2"] for v in vs if vid_meta[v]["mr_lag2"] is not None]
        file_summary[str(fidx)] = {
            "n_videos": len(vs),
            "runs": runs,
            "play_blocks": sorted({vid_meta[v]["play_block"] for v in vs}),
            "source_blocks": sorted({vid_meta[v]["source_block"] for v in vs}),
            "mean_unit_ms": sum(vid_meta[v]["unit_ms"] for v in vs) / len(vs),
            "mean_fit_rms_ms": sum(vid_meta[v]["fit_rms_ms"] for v in vs) / len(vs),
            "mean_vc_xor1": sum(vid_meta[v]["vc_xor1"] for v in vs) / len(vs),
            "mean_mr_lag2": (sum(l2_vals) / len(l2_vals)) if l2_vals else None,
        }

    # Check if V12/13, V36/37, V60/61 align with file_index or source_block changes
    boundaries = {}
    for b in [12, 24, 36, 48, 60, 72, 84]:
        boundaries[f"V{b:02d}_to_V{b+1:02d}"] = {
            "left_file": vid_meta[b]["file_index"],
            "right_file": vid_meta[b + 1]["file_index"],
            "left_src_block": vid_meta[b]["source_block"],
            "right_src_block": vid_meta[b + 1]["source_block"],
            "left_play_block": vid_meta[b]["play_block"],
            "right_play_block": vid_meta[b + 1]["play_block"],
        }

    # ANOVA across file_index
    f_keys = sorted(file_vids)
    anova_file = {
        "unit_ms": anova_f_perm([[vid_meta[v]["unit_ms"] for v in file_vids[k]] for k in f_keys], rng),
        "fit_rms_ms": anova_f_perm([[vid_meta[v]["fit_rms_ms"] for v in file_vids[k]] for k in f_keys], rng),
        "vc_xor1": anova_f_perm([[vid_meta[v]["vc_xor1"] for v in file_vids[k]] for k in f_keys], rng),
        "mr_lag2": anova_f_perm([[vid_meta[v]["mr_lag2"] for v in file_vids[k] if vid_meta[v]["mr_lag2"] is not None] for k in f_keys], rng),
    }

    # Global Vxy -> Mcol accuracy per file_index (fitted globally just for descriptive batch homogeneity)
    glob_vxy_mc = defaultdict(Counter)
    for r in recs:
        glob_vxy_mc[r["visual"][:2]][r["morse"][0]] += 1
    dom_mc = {vxy: cnt.most_common(1)[0][0] for vxy, cnt in glob_vxy_mc.items()}
    for fidx in f_keys:
        sub_r = [r for r in recs if r["file_index"] == fidx]
        hits = sum(1 for r in sub_r if r["morse"][0] == dom_mc[r["visual"][:2]])
        file_summary[str(fidx)]["glob_vxy_mcol_acc"] = hits / len(sub_r)

    # 2. Source-Transcript Discrepancies & CSV Match
    discrepancies = []
    csv_mismatches = []
    for v in range(1, 97):
        crow = csv_by_v[v]
        v_recs = sorted(by_v[v], key=lambda r: r["position"])
        full_src_m = "".join(r["source_morse"] for r in v_recs)
        csv_full = crow["Full Decoded Morse String"].strip()
        if full_src_m != csv_full:
            csv_mismatches.append({"v": v, "type": "full_morse", "val_json": full_src_m, "csv": csv_full})
        for r in v_recs:
            p = r["position"]
            c_vis = crow[f"Position {p} coords"].strip() + crow[f"Position {p} Colour"].strip()
            c_mrs = crow[f"Position {p} morse"].strip()
            if c_vis != r["source_visual"] or c_mrs != r["source_morse"]:
                csv_mismatches.append({"v": v, "p": p, "c_vis": c_vis, "src_vis": r["source_visual"], "c_mrs": c_mrs, "src_mrs": r["source_morse"]})
            if (r["visual"] != r["source_visual"]) or (r["morse"] != r["source_morse"]) or (not r["visual_matches_source"]) or (not r["identified_morse_characters_match_source"]):
                discrepancies.append({
                    "v": v, "p": p,
                    "visual": r["visual"], "source_visual": r["source_visual"],
                    "morse": r["morse"], "source_morse": r["source_morse"],
                    "vis_match": r["visual_matches_source"],
                    "id_morse_match": r["identified_morse_characters_match_source"],
                    "statuses": r["morse_character_statuses"],
                })

    # Exploratory Mclr sensitivity test substituting source_morse for the 6 '?' records
    pairings_105 = gen_105_pairings()
    def eval_mclr_set(seq_by_v, label):
        trans = []
        all_mc = []
        for v in range(1, 97):
            arr = seq_by_v[v]
            for i in range(6):
                if arr[i] is not None:
                    all_mc.append(arr[i])
                if i > 0 and arr[i - 1] is not None and arr[i] is not None:
                    trans.append((arr[i - 1], arr[i]))
        n_tr = len(trans)
        xor5 = sum(1 for a, b in trans if ((a + 1) ^ (b + 1)) == 5)
        scores = []
        for lbl, pset in pairings_105:
            c = sum(1 for a, b in trans if (a, b) in pset)
            scores.append((c, lbl))
        scores.sort(reverse=True)
        # Null via within-video perm of non-None transitions? Better: pool trans, count under 500 video-preserving perms
        return {
            "label": label,
            "n_valid_mclr": len(all_mc),
            "n_within_vid_trans": n_tr,
            "counts": {CLRS[k]: Counter(all_mc)[k] for k in range(7)},
            "xor5_count": xor5,
            "xor5_rate": xor5 / n_tr,
            "top5_pairings": [{"pair": lbl, "count": c, "rate": c / n_tr} for c, lbl in scores[:5]],
        }

    seq_strict = {}
    seq_filled = {}
    for v in range(1, 97):
        v_recs = sorted(by_v[v], key=lambda r: r["position"])
        seq_strict[v] = [CLR_IDX[r["morse"][2]] if r["morse"][2] in CLR_IDX else None for r in v_recs]
        seq_filled[v] = [
            CLR_IDX[r["morse"][2]] if r["morse"][2] in CLR_IDX
            else (CLR_IDX[r["source_morse"][2]] if r["source_morse"][2] in CLR_IDX else None)
            for r in v_recs
        ]
    mclr_sens = {
        "strict_identified_570": eval_mclr_set(seq_strict, "strict_570"),
        "exploratory_source_filled_576": eval_mclr_set(seq_filled, "source_filled_576"),
    }

    # 3. YouTube video_id audit
    yt_ids = []
    yt_ints = []
    for v in range(1, 97):
        link = csv_by_v[v]["Link"].strip()
        vid_id = link.split("watch?v=")[-1].strip()
        yt_ids.append(vid_id)
        raw_bytes = base64.urlsafe_b64decode(vid_id + "=")
        val_be = int.from_bytes(raw_bytes, "big")
        yt_ints.append(val_be)

    # Check uniqueness, char distribution, era correlations
    char_cnt = Counter("".join(yt_ids))
    # Bit balance across 64 bits
    popcounts = [x.bit_count() for x in yt_ints]
    # Test if yt_int correlates with era (V01-12, V13-36, V37-60, V61-96), file_index, mean Mrow, or sorted order
    eras = [
        [yt_ints[v - 1] for v in range(1, 13)],
        [yt_ints[v - 1] for v in range(13, 37)],
        [yt_ints[v - 1] for v in range(37, 61)],
        [yt_ints[v - 1] for v in range(61, 97)],
    ]
    yt_era_anova = anova_f_perm(eras, rng, n_perm=500)
    yt_file_anova = anova_f_perm([[yt_ints[v - 1] for v in file_vids[k]] for k in f_keys], rng, n_perm=500)
    # Correlation between video index 1..96 and yt_int
    def pearson(xs, ys):
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
        return num / den if den > 0 else 0.0

    r_vid_yt = pearson(list(range(1, 97)), yt_ints)
    # Mrow mean per video (using strict XY)
    mrow_means = []
    for v in range(1, 97):
        vals = [int(r["morse"][1]) for r in by_v[v] if r["morse_character_statuses"][1] == "identified"]
        mrow_means.append(sum(vals) / len(vals))
    r_mrow_yt = pearson(mrow_means, yt_ints)
    r_unitms_yt = pearson([vid_meta[v]["unit_ms"] for v in range(1, 97)], yt_ints)
    # Exact perm check for r_vid_yt and first-char entropy
    null_r = []
    yt_copy = list(yt_ints)
    v_idx_list = list(range(1, 97))
    for _ in range(500):
        rng.shuffle(yt_copy)
        null_r.append(abs(pearson(v_idx_list, yt_copy)))
    p_r_vid = (1 + sum(1 for x in null_r if x >= abs(r_vid_yt))) / 501

    elapsed = time.time() - t0
    out = {
        "meta": {"seed": SEED, "n_records": len(recs), "n_videos": 96, "elapsed_s": elapsed},
        "file_index_summary": file_summary,
        "boundaries_12vid": boundaries,
        "anova_across_file_index": anova_file,
        "source_discrepancies": {"count": len(discrepancies), "items": discrepancies},
        "csv_vs_validation_mismatches": {"count": len(csv_mismatches), "items": csv_mismatches},
        "mclr_exploratory_sensitivity": mclr_sens,
        "youtube_id_audit": {
            "n_unique": len(set(yt_ids)),
            "length_set": sorted({len(s) for s in yt_ids}),
            "alphabet_size_observed": len(char_cnt),
            "mean_popcount_64bit": sum(popcounts) / len(popcounts),
            "sorted_lexicographically": (yt_ids == sorted(yt_ids)),
            "era_anova": yt_era_anova,
            "file_index_anova": yt_file_anova,
            "pearson_v_vs_yt_int": r_vid_yt,
            "p_abs_r_vid": p_r_vid,
            "pearson_mrow_mean_vs_yt": r_mrow_yt,
            "pearson_unitms_vs_yt": r_unitms_yt,
            "first5_ids": yt_ids[:5],
        },
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Track 4 done in {elapsed:.2f}s")
    print("File index mapping:")
    for k, v in file_summary.items():
        print(f"  file {k} (n={v['n_videos']}): runs={v['runs']} src_blks={v['source_blocks']} "
              f"unit_ms={v['mean_unit_ms']:.2f} xor1={v['mean_vc_xor1']:.3f} lag2={v['mean_mr_lag2']:.3f} mc_acc={v['glob_vxy_mcol_acc']:.3f}")
    print("ANOVA across file_index:", {k: (round(v["z"], 2), round(v["p"], 3)) for k, v in anova_file.items()})
    print("Boundaries:", boundaries)
    print(f"Discrepancies (validation vs source): {len(discrepancies)} | CSV mismatches: {len(csv_mismatches)}")
    for d in discrepancies:
        print(" ", d)
    print("Mclr sensitivity:", mclr_sens)
    print("YouTube ID audit:", out["youtube_id_audit"])


if __name__ == "__main__":
    main()
