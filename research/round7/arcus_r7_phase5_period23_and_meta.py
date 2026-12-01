"""Round 7 Phase 5: Confirmatory L=23 cross-half litmus test, I/O/V block-stratified control,
exact balanced 6x6 and 36x36 Hungarian assignments, and metadata audit.

Reads research/recording_all_validation.json, research/arcus_source.csv, and
research/arcus_sourcecheck_verified.json without modifying any validated files.
"""
from __future__ import annotations

import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

SEED = 20261205
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT.parent / "recording_all_validation.json"
SOURCE_CSV = ROOT.parent / "arcus_source.csv"
SOURCE_VER = ROOT.parent / "arcus_sourcecheck_verified.json"
OUT_JSON = ROOT / "arcus_r7_phase5_results.json"
OUT_REPORT = ROOT / "Arcus_Runde_7_Bericht.txt"

COLS = "ABCDEF"
ROWS = "123456"
CLRS = "ROYGBIV"


def ioc_int(seq: list[int]) -> float:
    n = len(seq)
    if n < 2:
        return 0.0
    c = Counter(seq)
    return sum(v * (v - 1) for v in c.values()) / (n * (n - 1))


def hungarian_max(weights: list[list[int]]) -> list[int]:
    """Exact O(n^3) Hungarian algorithm for maximizing sum of weights[i][assign[i]]."""
    n = len(weights)
    max_w = max(max(row) for row in weights)
    cost = [[max_w - weights[i][j] for j in range(n)] for i in range(n)]
    u = [0] * (n + 1)
    v = [0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [10**12] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = 10**12
            j1 = 0
            row_c = cost[i0 - 1]
            for j in range(1, n + 1):
                if not used[j]:
                    cur = row_c[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    ans = [0] * n
    for j in range(1, n + 1):
        if p[j] > 0:
            ans[p[j] - 1] = j - 1
    return ans


def encode_list(vals: list) -> list[int]:
    mp = {}
    out = []
    for v in vals:
        idx = mp.get(v)
        if idx is None:
            idx = len(mp)
            mp[v] = idx
        out.append(idx)
    return out


def mutual_info_int(xi: list[int], yi: list[int]) -> float:
    n = len(xi)
    cx = Counter(xi)
    cy = Counter(yi)
    cxy = Counter(zip(xi, yi))
    return sum((v / n) * math.log2((v * n) / (cx[x] * cy[y])) for (x, y), v in cxy.items())


def test1_period23(records: list[dict], rng: random.Random) -> dict:
    streams = {
        "Vfull": encode_list([r["visual"] for r in records]),
        "Vxy": encode_list([r["visual"][:2] for r in records]),
        "Vclr": encode_list([r["visual"][2] for r in records]),
        "Mfull": encode_list([r["morse"] for r in records]),
        "Mxy": encode_list([r["morse"][:2] for r in records]),
    }

    # 1a: Cross-half column alignment for L=23 (H1=0..287, H2=288..575)
    # Note: bucket H1 by i % 23 and H2 by j % 23
    cross_half = {}
    for name, seq in streams.items():
        h1_cols = [Counter(seq[i] for i in range(c, 288, 23)) for c in range(23)]
        h2_cols = [Counter(seq[j] for j in range(288 + c, 576, 23)) for c in range(23)]

        def score_align(perm_cols: list[int]) -> int:
            tot = 0
            for c1 in range(23):
                c2 = perm_cols[c1]
                for val, cnt1 in h1_cols[c1].items():
                    tot += cnt1 * h2_cols[c2].get(val, 0)
            return tot

        obs = score_align(list(range(23)))
        # Null 1: 2000 permutations of the 23 column labels in H2
        perm = list(range(23))
        col_nulls = []
        for _ in range(2000):
            rng.shuffle(perm)
            col_nulls.append(score_align(perm))
        mc = sum(col_nulls) / len(col_nulls)
        sdc = math.sqrt(sum((x - mc) ** 2 for x in col_nulls) / len(col_nulls))
        pc = (sum(1 for x in col_nulls if x >= obs) + 1) / (len(col_nulls) + 1)

        # Null 2: 1000 event-level permutations within H2
        h2_seq = seq[288:]
        ev_nulls = []
        for _ in range(1000):
            rng.shuffle(h2_seq)
            h2_tmp = [Counter(h2_seq[j] for j in range(c, 288, 23)) for c in range(23)]
            tot = 0
            for c1 in range(23):
                for val, cnt1 in h1_cols[c1].items():
                    tot += cnt1 * h2_tmp[c1].get(val, 0)
            ev_nulls.append(tot)
        me = sum(ev_nulls) / len(ev_nulls)
        sde = math.sqrt(sum((x - me) ** 2 for x in ev_nulls) / len(ev_nulls))
        pe = (sum(1 for x in ev_nulls if x >= obs) + 1) / (len(ev_nulls) + 1)

        cross_half[name] = {
            "obs_cross_matches": obs,
            "col_perm_null_mean": round(mc, 2),
            "col_perm_z": round((obs - mc) / sdc if sdc else 0.0, 2),
            "col_perm_p": round(pc, 5),
            "h2_event_null_mean": round(me, 2),
            "h2_event_z": round((obs - me) / sde if sde else 0.0, 2),
            "h2_event_p": round(pe, 5),
        }

    # 1b: Max-over-L in [2..60] multiple-testing correction (300 global + 300 video-block shuffles)
    def max_ioc_L(seq: list[int]) -> tuple[float, int]:
        best_v, best_l = -1.0, 2
        for L in range(2, 61):
            val = sum(ioc_int(seq[r::L]) for r in range(L)) / L
            if val > best_v:
                best_v, best_l = val, L
        return best_v, best_l

    max_l_tests = {}
    for name in ("Vfull", "Vxy"):
        seq = streams[name]
        obs_23 = sum(ioc_int(seq[r::23]) for r in range(23)) / 23
        obs_max, obs_max_l = max_ioc_L(seq)

        glob_max = []
        s_glob = list(seq)
        for _ in range(300):
            rng.shuffle(s_glob)
            glob_max.append(max_ioc_L(s_glob)[0])

        vid_blocks = [seq[v * 6:(v + 1) * 6] for v in range(96)]
        blk_max = []
        for _ in range(300):
            rng.shuffle(vid_blocks)
            flat = [x for blk in vid_blocks for x in blk]
            blk_max.append(max_ioc_L(flat)[0])

        max_l_tests[name] = {
            "obs_L23": round(obs_23, 5),
            "obs_max_L_2_60": {"L": obs_max_l, "IoC": round(obs_max, 5)},
            "global_max_null_mean": round(sum(glob_max) / len(glob_max), 5),
            "p_L23_vs_global_max": round((sum(1 for x in glob_max if x >= obs_23) + 1) / (len(glob_max) + 1), 4),
            "vidblock_max_null_mean": round(sum(blk_max) / len(blk_max), 5),
            "p_L23_vs_vidblock_max": round((sum(1 for x in blk_max if x >= obs_23) + 1) / (len(blk_max) + 1), 4),
        }

    # 1c: Does i % 23 improve (Mcol, i%23)->Vxy or (Vxy, i%23)->Mcol?
    mod23 = [i % 23 for i in range(576)]
    mcol_i = encode_list([r["morse"][0] for r in records])
    vxy_i = streams["Vxy"]
    vfull_i = streams["Vfull"]
    mfull_i = streams["Mfull"]

    def cond_mod23_test(base_i: list[int], tgt_i: list[int], label: str) -> dict:
        mi_base = mutual_info_int(base_i, tgt_i)
        obs_joint = encode_list(list(zip(base_i, mod23)))
        obs_gain = mutual_info_int(obs_joint, tgt_i) - mi_base
        by_base = defaultdict(list)
        for idx, b in enumerate(base_i):
            by_base[b].append(idx)
        nulls = []
        m23_p = list(mod23)
        for _ in range(400):
            for idxs in by_base.values():
                if len(idxs) > 1:
                    sub = [mod23[i] for i in idxs]
                    rng.shuffle(sub)
                    for i, v in zip(idxs, sub):
                        m23_p[i] = v
            j_p = encode_list(list(zip(base_i, m23_p)))
            nulls.append(mutual_info_int(j_p, tgt_i) - mi_base)
        mn = sum(nulls) / len(nulls)
        sd = math.sqrt(sum((x - mn) ** 2 for x in nulls) / len(nulls))
        return {"label": label, "obs_gain": round(obs_gain, 5), "null_mean": round(mn, 5), "z": round((obs_gain - mn) / sd if sd else 0.0, 2)}

    cond_23 = [
        cond_mod23_test(vxy_i, mcol_i, "(Vxy, i%23)->Mcol"),
        cond_mod23_test(mcol_i, vxy_i, "(Mcol, i%23)->Vxy"),
        cond_mod23_test(mfull_i, vfull_i, "(Mfull, i%23)->Vfull"),
    ]

    # 1d: 2D grid width scan W = 2..48 (vertical lag W match rate)
    width_scan = {}
    for name in ("Vfull", "Vxy", "Vclr", "Mfull", "Mxy"):
        seq = streams[name]
        # Permute seq once? Compute analytical/empirical mean & sd across 100 shuffles per W is cheap if batched
        rows_w = []
        for W in range(2, 49):
            n_w = 576 - W
            obs_r = sum(1 for i in range(n_w) if seq[i] == seq[i + W]) / n_w
            rows_w.append((obs_r, W))
        # Estimate null mean/sd with 200 global shuffles for top 5 widths
        rows_w.sort(reverse=True)
        top5 = []
        s_tmp = list(seq)
        for obs_r, W in rows_w[:5]:
            n_w = 576 - W
            ns = []
            for _ in range(200):
                rng.shuffle(s_tmp)
                ns.append(sum(1 for i in range(n_w) if s_tmp[i] == s_tmp[i + W]) / n_w)
            mn = sum(ns) / len(ns)
            sd = math.sqrt(sum((x - mn) ** 2 for x in ns) / len(ns))
            top5.append({"W": W, "rate": round(obs_r, 5), "null": round(mn, 5), "z": round((obs_r - mn) / sd if sd else 0.0, 2)})
        width_scan[name] = top5

    return {
        "1a_cross_half_L23": cross_half,
        "1b_max_over_L_correction": max_l_tests,
        "1c_cond_mod23_gain": cond_23,
        "1d_width_scan_top5": width_scan,
    }


def test2_iov_vs_ygrb(records: list[dict], rng: random.Random) -> dict:
    dom_all = {}
    for c in COLS:
        for rw in ROWS:
            xy = c + rw
            dom_all[xy] = Counter(r["morse"][0] for r in records if r["visual"][:2] == xy).most_common(1)[0][0]

    ident = [r for r in records if r["morse"][2] != "?"]
    iov_set = set("IOV")

    per_color = {}
    for k in CLRS:
        sub = [r for r in ident if r["morse"][2] == k]
        hits = sum(1 for r in sub if dom_all[r["visual"][:2]] == r["morse"][0])
        per_color[k] = {"n": len(sub), "hits": hits, "rate": round(hits / len(sub), 4)}

    by_24 = {}
    for lo in (1, 25, 49, 73):
        hi = lo + 23
        sub = [r for r in ident if lo <= r["video"] <= hi]
        s_iov = [r for r in sub if r["morse"][2] in iov_set]
        s_ygrb = [r for r in sub if r["morse"][2] not in iov_set]
        r_iov = sum(1 for r in s_iov if dom_all[r["visual"][:2]] == r["morse"][0]) / len(s_iov)
        r_ygrb = sum(1 for r in s_ygrb if dom_all[r["visual"][:2]] == r["morse"][0]) / len(s_ygrb)
        by_24[f"V{lo:02d}_{hi:02d}"] = {
            "n_IOV": len(s_iov), "IOV_rate": round(r_iov, 4),
            "n_YGRB": len(s_ygrb), "YGRB_rate": round(r_ygrb, 4),
            "diff": round(r_iov - r_ygrb, 4),
        }

    # Stratified permutation test within 12-video blocks (1000 perms)
    blocks = defaultdict(list)
    for r in ident:
        blk = (r["video"] - 1) // 12
        is_iov = 1 if r["morse"][2] in iov_set else 0
        is_hit = 1 if dom_all[r["visual"][:2]] == r["morse"][0] else 0
        blocks[blk].append((is_iov, is_hit))

    def diff_stat(blk_dict) -> float:
        iov_h = iov_n = y_h = y_n = 0
        for lst in blk_dict.values():
            for is_iov, is_hit in lst:
                if is_iov:
                    iov_n += 1
                    iov_h += is_hit
                else:
                    y_n += 1
                    y_h += is_hit
        return (iov_h / iov_n) - (y_h / y_n)

    obs_diff = diff_stat(blocks)
    null_diffs = []
    for _ in range(1000):
        sim = {}
        for blk, lst in blocks.items():
            flags = [a for a, _ in lst]
            hits = [b for _, b in lst]
            rng.shuffle(flags)
            sim[blk] = list(zip(flags, hits))
        null_diffs.append(diff_stat(sim))
    mn = sum(null_diffs) / len(null_diffs)
    sd = math.sqrt(sum((x - mn) ** 2 for x in null_diffs) / len(null_diffs))
    p_ge = (sum(1 for x in null_diffs if x >= obs_diff) + 1) / (len(null_diffs) + 1)

    return {
        "per_color_dom_Mcol_hit": per_color,
        "by_24vid_block": by_24,
        "stratified_12vid_block_perm_1000": {
            "obs_diff_IOV_minus_YGRB": round(obs_diff, 4),
            "null_mean": round(mn, 4),
            "z": round((obs_diff - mn) / sd if sd else 0.0, 2),
            "p_ge": round(p_ge, 5),
        },
    }


def test3_hungarian_assignments(records: list[dict], rng: random.Random) -> dict:
    cells = [c + rw for c in COLS for rw in ROWS]
    cell_idx = {xy: i for i, xy in enumerate(cells)}

    # Unconstrained dom_all vs strictly balanced 6-cells-per-Mcol (Hungarian 36x36)
    counts_all = [[0] * 36 for _ in range(6)]
    for r in records:
        counts_all[COLS.index(r["morse"][0])][cell_idx[r["visual"][:2]]] += 1

    # Replicate each of the 6 Mcol rows 6 times -> 36x36 weight matrix
    w36 = [counts_all[i // 6][:] for i in range(36)]
    assign_bal = hungarian_max(w36)
    bal_map = {}
    bal_groups = {c: [] for c in COLS}
    for row_i, col_j in enumerate(assign_bal):
        mc = COLS[row_i // 6]
        xy = cells[col_j]
        bal_map[xy] = mc
        bal_groups[mc].append(xy)

    dom_all = {xy: COLS[max(range(6), key=lambda m: counts_all[m][cell_idx[xy]])] for xy in cells}

    block_cmp = {}
    for b in range(8):
        lo, hi = b * 12 + 1, (b + 1) * 12
        sub = [r for r in records if lo <= r["video"] <= hi]
        h_dom = sum(1 for r in sub if dom_all[r["visual"][:2]] == r["morse"][0])
        h_bal = sum(1 for r in sub if bal_map[r["visual"][:2]] == r["morse"][0])
        block_cmp[f"V{lo:02d}_{hi:02d}"] = {"dom_all": h_dom, "bal_6x6": h_bal, "out_of": len(sub)}

    # Held-out 36x36 bijection Mxy -> Vxy fit on V1-24, tested on V25-96
    w_mxy_24 = [[0] * 36 for _ in range(36)]
    for r in records:
        if r["video"] <= 24:
            w_mxy_24[cell_idx[r["morse"][:2]]][cell_idx[r["visual"][:2]]] += 1
    bi_assign = hungarian_max(w_mxy_24)
    bi_map = {cells[i]: cells[j] for i, j in enumerate(bi_assign)}

    held = [r for r in records if r["video"] >= 25]
    obs_bi_hits = sum(1 for r in held if bi_map[r["morse"][:2]] == r["visual"][:2])
    # Within-Mcol permutation null on held-out V25-96
    by_mc = defaultdict(list)
    for idx, r in enumerate(held):
        by_mc[r["morse"][0]].append(idx)
    vxys = [r["visual"][:2] for r in held]
    mxs = [r["morse"][:2] for r in held]
    null_bi = []
    for _ in range(400):
        vp = list(vxys)
        for idxs in by_mc.values():
            sub = [vxys[i] for i in idxs]
            rng.shuffle(sub)
            for i, val in zip(idxs, sub):
                vp[i] = val
        null_bi.append(sum(1 for mx, vx in zip(mxs, vp) if bi_map[mx] == vx))
    mb = sum(null_bi) / len(null_bi)
    sdb = math.sqrt(sum((x - mb) ** 2 for x in null_bi) / len(null_bi))

    return {
        "balanced_6_per_Mcol_groups": bal_groups,
        "balanced_total_hits": sum(v["bal_6x6"] for v in block_cmp.values()),
        "dom_all_total_hits": sum(v["dom_all"] for v in block_cmp.values()),
        "block_comparison": block_cmp,
        "bijection_Mxy_Vxy_fit_V1_24_test_V25_96": {
            "train_V1_24_hits": sum(1 for r in records if r["video"] <= 24 and bi_map[r["morse"][:2]] == r["visual"][:2]),
            "held_V25_96_hits": obs_bi_hits,
            "held_out_of": len(held),
            "within_Mcol_null_mean": round(mb, 2),
            "z": round((obs_bi_hits - mb) / sdb if sdb else 0.0, 2),
        },
    }


def test4_metadata_audit() -> dict:
    with SOURCE_CSV.open("r", encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
    ver_rows = json.loads(SOURCE_VER.read_text(encoding="utf-8"))
    lengths = Counter(r.get("lengthSeconds") for r in ver_rows)
    statuses = Counter(r.get("status") for r in ver_rows)
    authors = Counter(r.get("author") for r in ver_rows)
    return {
        "arcus_source_csv_rows": len(csv_rows),
        "arcus_source_csv_columns": list(csv_rows[0].keys()) if csv_rows else [],
        "sourcecheck_verified_count": len(ver_rows),
        "verified_lengths_s": dict(lengths),
        "verified_statuses": dict(statuses),
        "verified_authors": dict(authors),
    }


def main() -> None:
    rng = random.Random(SEED)
    records = json.loads(DATA_PATH.read_text(encoding="utf-8"))["records"]

    res = {
        "seed": SEED,
        "test1_period23": test1_period23(records, rng),
        "test2_iov_vs_ygrb": test2_iov_vs_ygrb(records, rng),
        "test3_hungarian": test3_hungarian_assignments(records, rng),
        "test4_metadata": test4_metadata_audit(),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    t1, t2, t3, t4 = res["test1_period23"], res["test2_iov_vs_ygrb"], res["test3_hungarian"], res["test4_metadata"]
    lines = [
        "",
        "======================================================================",
        "PHASE 5: L=23 KREUZ-HALB-LITMUSTEST, I/O/V-KONTROLLE & HUNGARIAN",
        "======================================================================",
        "",
        "--- TEST 1a: L=23 KREUZ-HALB-SPALTENABGLEICH (H1: V01-48 vs H2: V49-96) ---",
    ]
    for name, d in t1["1a_cross_half_L23"].items():
        lines.append(
            f"  {name:5s}: obs={d['obs_cross_matches']} | col_perm null={d['col_perm_null_mean']} (z={d['col_perm_z']:+5.2f}, p={d['col_perm_p']:.4f}) | "
            f"H2_event null={d['h2_event_null_mean']} (z={d['h2_event_z']:+5.2f})"
        )
    lines += [
        "",
        "--- TEST 1b/c/d: MAX-OVER-L (2..60), MOD-23 MI-GEWINN & BREITENSCAN ---",
        f"  Max-over-L Vfull: {t1['1b_max_over_L_correction']['Vfull']}",
        f"  Max-over-L Vxy  : {t1['1b_max_over_L_correction']['Vxy']}",
        f"  Cond mod-23 MI  : {t1['1c_cond_mod23_gain']}",
        f"  Width scan Vfull top5: {t1['1d_width_scan_top5']['Vfull']}",
        f"  Width scan Vxy   top5: {t1['1d_width_scan_top5']['Vxy']}",
        "",
        "--- TEST 2: I/O/V vs Y/G/R/B KONTROLLE NACH 12er-/24er-VIDEOBLÖCKEN ---",
        f"  Je Farbe: {t2['per_color_dom_Mcol_hit']}",
        f"  Je 24er-Block: {t2['by_24vid_block']}",
        f"  Stratifizierte 12er-Block-Permutation: {t2['stratified_12vid_block_perm_1000']}",
        "",
        "--- TEST 3: BALANCIERTE 6x6-ZUORDNUNG & 36x36-BIJEKTION (HUNGARIAN) ---",
        f"  Treffer dom_all={t3['dom_all_total_hits']}/576 vs balanciert (6 je Spalte)={t3['balanced_total_hits']}/576",
        f"  Balancierte Gruppen: {t3['balanced_6_per_Mcol_groups']}",
        f"  36x36 Bijektion (Train V1-24, Test V25-96): {t3['bijection_Mxy_Vxy_fit_V1_24_test_V25_96']}",
        "",
        "--- TEST 4: METADATEN-AUDIT ---",
        f"  {t4}",
    ]

    prev = OUT_REPORT.read_text(encoding="utf-8")
    OUT_REPORT.write_text(prev + "\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON} and appended Phase 5 to {OUT_REPORT}")


if __name__ == "__main__":
    main()
