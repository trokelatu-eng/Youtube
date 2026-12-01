"""Round 8 Track 1: Grid Algebra, Mirror-X Symmetry, 31/36 Binary Law & Arcus Curve Search.

Reads research/recording_all_validation.json without modifying any validated files.
"""
from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from itertools import combinations, permutations
from pathlib import Path

SEED = 20261208
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT.parent / "recording_all_validation.json"
OUT_JSON = ROOT / "arcus_r8_track1_results.json"
OUT_REPORT = ROOT / "Arcus_Runde_8_Bericht.txt"

COLS = "ABCDEF"
ROWS = "123456"
COL_I = {c: i for i, c in enumerate(COLS)}
ROW_I = {r: i for i, r in enumerate(ROWS)}


def cos_vec(u: list[float], v: list[float]) -> float:
    nu = math.sqrt(sum(x * x for x in u))
    nv = math.sqrt(sum(x * x for x in v))
    return sum(x * y for x, y in zip(u, v)) / (nu * nv) if nu and nv else 0.0


def mutual_info(xs: list, ys: list) -> float:
    n = len(xs)
    cx, cy = Counter(xs), Counter(ys)
    cxy = Counter(zip(xs, ys))
    return sum((v / n) * math.log2((v * n) / (cx[x] * cy[y])) for (x, y), v in cxy.items())


def all_3pairings(items: list[int]) -> list[list[tuple[int, int]]]:
    if not items:
        return [[]]
    first = items[0]
    out = []
    for i in range(1, len(items)):
        pair = (first, items[i])
        rest = items[1:i] + items[i + 1:]
        for sub in all_3pairings(rest):
            out.append([pair] + sub)
    return out


def main() -> None:
    rng = random.Random(SEED)
    records = json.loads(DATA_PATH.read_text(encoding="utf-8"))["records"]
    v1_24 = [r for r in records if r["video"] <= 24]

    def build_vecs(sub: list[dict]) -> dict[str, list[float]]:
        vecs = {}
        for c in COLS:
            for rw in ROWS:
                xy = c + rw
                cnt = Counter(r["morse"][0] for r in sub if r["visual"][:2] == xy)
                tot = sum(cnt.values())
                vecs[xy] = [cnt[k] / tot for k in COLS] if tot else [1.0 / 6] * 6
        return vecs

    vecs_all = build_vecs(records)
    vecs_24 = build_vecs(v1_24)

    # 1. Mirror-X (A<->F, B<->E, C<->D) exact permutation significance (2000 perms of 6 columns)
    def mirror_x_cos(vecs: dict[str, list[float]], col_perm: list[int]) -> float:
        # Pair col_perm[0]<->col_perm[5], col_perm[1]<->col_perm[4], col_perm[2]<->col_perm[3]
        vals = []
        for a, b in ((col_perm[0], col_perm[5]), (col_perm[1], col_perm[4]), (col_perm[2], col_perm[3])):
            for rw in ROWS:
                vals.append(cos_vec(vecs[COLS[a] + rw], vecs[COLS[b] + rw]))
        return sum(vals) / len(vals)

    obs_mx_all = mirror_x_cos(vecs_all, list(range(6)))
    obs_mx_24 = mirror_x_cos(vecs_24, list(range(6)))

    # All 15 pairings of columns and all 15 pairings of rows
    col_pairings = []
    for p in all_3pairings(list(range(6))):
        sc = sum(cos_vec(vecs_all[COLS[a] + rw], vecs_all[COLS[b] + rw]) for a, b in p for rw in ROWS) / 18.0
        col_pairings.append({"pairs": [(COLS[a], COLS[b]) for a, b in p], "mean_cos": round(sc, 4)})
    col_pairings.sort(key=lambda x: -x["mean_cos"])

    row_pairings = []
    for p in all_3pairings(list(range(6))):
        sc = sum(cos_vec(vecs_all[c + ROWS[a]], vecs_all[c + ROWS[b]]) for a, b in p for c in COLS) / 18.0
        row_pairings.append({"pairs": [(ROWS[a], ROWS[b]) for a, b in p], "mean_cos": round(sc, 4)})
    row_pairings.sort(key=lambda x: -x["mean_cos"])

    # Also test exact permutation null of mirror_X by shuffling Vxy cell assignments (1000 perms of 36 cells)
    cells = [c + rw for c in COLS for rw in ROWS]
    null_mx = []
    perm_cells = list(cells)
    for _ in range(1000):
        rng.shuffle(perm_cells)
        mp = dict(zip(cells, perm_cells))
        sc = sum(cos_vec(vecs_all[mp[COLS[a] + rw]], vecs_all[mp[COLS[5 - a] + rw]]) for a in range(3) for rw in ROWS) / 18.0
        null_mx.append(sc)
    mmx = sum(null_mx) / len(null_mx)
    sdmx = math.sqrt(sum((x - mmx) ** 2 for x in null_mx) / len(null_mx))

    # Symmetric vs antisymmetric MI decomposition: (|x-2.5|, y) vs (x, y)
    mcol_all = [r["morse"][0] for r in records]
    vxy_all = [r["visual"][:2] for r in records]
    sym_x_y = [(min(COL_I[r["visual"][0]], 5 - COL_I[r["visual"][0]]), r["visual"][1]) for r in records]
    side_lr = ["L" if COL_I[r["visual"][0]] < 3 else "R" for r in records]
    mi_full = mutual_info(vxy_all, mcol_all)
    mi_sym = mutual_info(sym_x_y, mcol_all)
    mi_lr = mutual_info(side_lr, mcol_all)

    # 2. Exact significance of 31/36 binary law & 2x2 block purity (1000 shuffles of 36 Vxy labels)
    # Shuffle Mcol across the 36 Vxy cells? No: shuffle the 36 Vxy->record groups (i.e. reassign 36 cell positions randomly!)
    by_cell = {xy: [r["morse"][0] for r in records if r["visual"][:2] == xy] for xy in cells}

    def max_binary_and_quadrant(cell_map: dict[str, list[str]]) -> tuple[int, int]:
        # Precompute counts per cell: {xy: [c_A..c_F]}
        cc = {xy: [cell_map[xy].count(k) for k in COLS] for xy in cells}
        # Best 3-vs-3 Vrow -> Mcol
        # Sum per row
        row_cnt = [[sum(cc[COLS[c] + ROWS[rw]][m] for c in range(6)) for m in range(6)] for rw in range(6)]
        row_masks = [s for s in combinations(range(6), 3) if 0 in s]
        m_masks = [s for s in combinations(range(6), 3) if 0 in s]
        best_row_m = 0
        for rs in row_masks:
            rset = set(rs)
            g1 = [sum(row_cnt[r][m] for r in rset) for m in range(6)]
            g0 = [sum(row_cnt[r][m] for r in range(6) if r not in rset) for m in range(6)]
            for ms in m_masks:
                hit1 = sum(g1[m] for m in ms)
                miss1 = sum(g1[m] for m in range(6) if m not in ms)
                hit0 = sum(g0[m] for m in ms)
                miss0 = sum(g0[m] for m in range(6) if m not in ms)
                sc = max(hit1 + miss0, miss1 + hit0)
                if sc > best_row_m:
                    best_row_m = sc

        # Best 2x2 quadrant purity over all 10x10x10
        col_masks = row_masks
        best_quad = 0
        # Precompute (col_mask_idx, row_mask_idx) -> 6-vec
        for cs in col_masks:
            cset = set(cs)
            for rs in row_masks:
                rset = set(rs)
                q = [[0] * 6 for _ in range(4)]
                for ci in range(6):
                    for ri in range(6):
                        qi = (0 if ci in cset else 2) + (0 if ri in rset else 1)
                        vec = cc[COLS[ci] + ROWS[ri]]
                        for m in range(6):
                            q[qi][m] += vec[m]
                for ms in m_masks:
                    mset = set(ms)
                    sc = 0
                    for qi in range(4):
                        c1 = sum(q[qi][m] for m in mset)
                        c0 = sum(q[qi][m] for m in range(6) if m not in mset)
                        sc += max(c1, c0)
                    if sc > best_quad:
                        best_quad = sc
        return best_row_m, best_quad

    obs_row_m, obs_quad = max_binary_and_quadrant(by_cell)
    null_rm, null_qd = [], []
    for _ in range(500):
        rng.shuffle(perm_cells)
        sim_map = {cells[i]: by_cell[perm_cells[i]] for i in range(36)}
        rm, qd = max_binary_and_quadrant(sim_map)
        null_rm.append(rm)
        null_qd.append(qd)
    m_rm = sum(null_rm) / len(null_rm)
    sd_rm = math.sqrt(sum((x - m_rm) ** 2 for x in null_rm) / len(null_rm))
    m_qd = sum(null_qd) / len(null_qd)
    sd_qd = math.sqrt(sum((x - m_qd) ** 2 for x in null_qd) / len(null_qd))

    # Row 1 <-> Row 4 correlation across all 720 Mcol permutations on Row 4
    r1_vecs = [vecs_all[c + "1"] for c in COLS]
    r4_vecs = [vecs_all[c + "4"] for c in COLS]
    r1_r4_perms = []
    for perm in permutations(range(6)):
        sc = sum(cos_vec(r1_vecs[c], [r4_vecs[c][perm[k]] for k in range(6)]) for c in range(6)) / 6.0
        r1_r4_perms.append((round(sc, 4), "".join(COLS[k] for k in perm)))
    r1_r4_perms.sort(reverse=True)

    # 3. 2D Geometric / "Arcus" / Curve / Quadratic scan for Vxy -> Mcol
    # Test various scalar features f(x, y) partitioned into 6 quantile/mod-6 buckets via MI(bucket; Mcol)
    dom_all = {xy: COLS[max(range(6), key=lambda m: by_cell[xy].count(COLS[m]))] for xy in cells}

    def eval_curve(order_cells: list[str]) -> float:
        # 6 contiguous chunks of 6 cells
        hits = 0
        for b in range(6):
            chunk = order_cells[b * 6:(b + 1) * 6]
            c = Counter(m for xy in chunk for m in by_cell[xy])
            hits += c.most_common(1)[0][1]
        return hits

    # Standard scans
    scans = {
        "row_major": [COLS[x] + ROWS[y] for y in range(6) for x in range(6)],
        "col_major": [COLS[x] + ROWS[y] for x in range(6) for y in range(6)],
        "boustrophedon_row": [COLS[x if y % 2 == 0 else 5 - x] + ROWS[y] for y in range(6) for x in range(6)],
        "boustrophedon_col": [COLS[x] + ROWS[y if x % 2 == 0 else 5 - y] for x in range(6) for y in range(6)],
        "diagonal": sorted(cells, key=lambda xy: (COL_I[xy[0]] + ROW_I[xy[1]], COL_I[xy[0]])),
        "anti_diagonal": sorted(cells, key=lambda xy: (COL_I[xy[0]] - ROW_I[xy[1]], COL_I[xy[0]])),
        "dist_center": sorted(cells, key=lambda xy: ((COL_I[xy[0]] - 2.5) ** 2 + (ROW_I[xy[1]] - 2.5) ** 2, xy)),
        "dist_bottom_center_arch": sorted(cells, key=lambda xy: ((COL_I[xy[0]] - 2.5) ** 2 + (ROW_I[xy[1]] - 5.0) ** 2, xy)),
        "dist_top_center_arch": sorted(cells, key=lambda xy: ((COL_I[xy[0]] - 2.5) ** 2 + (ROW_I[xy[1]] - 0.0) ** 2, xy)),
        "angle_from_bottom_center": sorted(cells, key=lambda xy: (math.atan2(5.5 - ROW_I[xy[1]], COL_I[xy[0]] - 2.5), xy)),
        "angle_from_center": sorted(cells, key=lambda xy: (math.atan2(ROW_I[xy[1]] - 2.5, COL_I[xy[0]] - 2.5), xy)),
    }
    scan_scores = {k: eval_curve(v) for k, v in scans.items()}

    # Best quadratic mod 6: (a*x^2 + b*y^2 + c*x*y + d*x + e*y) mod 6 (greedy / full 6^5 = 7776)
    best_q_hits = 0
    best_q_params = None
    cell_xy = [(COL_I[xy[0]], ROW_I[xy[1]], [by_cell[xy].count(k) for k in COLS]) for xy in cells]
    for a in range(6):
        for b in range(6):
            for c in range(6):
                for d in range(6):
                    for e in range(6):
                        if a == b == c == d == e == 0:
                            continue
                        buckets = [[0] * 6 for _ in range(6)]
                        for x, y, vec in cell_xy:
                            bk = (a * x * x + b * y * y + c * x * y + d * x + e * y) % 6
                            for m in range(6):
                                buckets[bk][m] += vec[m]
                        h = sum(max(bk) for bk in buckets)
                        if h > best_q_hits:
                            best_q_hits = h
                            best_q_params = (a, b, c, d, e)

    # 4. Exceptions & within-group confusion of {1,4,5}->{A,C,F} vs {2,3,6}->{B,D,E}
    r145 = set("145")
    acf = set("ACF")
    exceptions = [xy for xy in cells if (xy[1] in r145) != (dom_all[xy] in acf)]
    in_group_145 = Counter(r["morse"][0] for r in records if r["visual"][1] in r145)
    in_group_236 = Counter(r["morse"][0] for r in records if r["visual"][1] not in r145)

    # For errors where dom_all[Vxy] != Mcol, does Mcol stay in same parity group {ACF} vs {BDE}?
    err_same_grp = err_tot = 0
    for r in records:
        pred = dom_all[r["visual"][:2]]
        act = r["morse"][0]
        if pred != act:
            err_tot += 1
            if (pred in acf) == (act in acf):
                err_same_grp += 1

    res = {
        "seed": SEED,
        "mirror_symmetry": {
            "mirror_X_cos_all": round(obs_mx_all, 4),
            "mirror_X_cos_V1_24": round(obs_mx_24, 4),
            "mirror_X_cell_perm_null_mean": round(mmx, 4),
            "mirror_X_cell_perm_z": round((obs_mx_all - mmx) / sdmx if sdmx else 0.0, 2),
            "top5_col_pairings": col_pairings[:5],
            "top5_row_pairings": row_pairings[:5],
            "MI_Vxy_to_Mcol": round(mi_full, 4),
            "MI_symX_to_Mcol": round(mi_sym, 4),
            "MI_left_vs_right_to_Mcol": round(mi_lr, 4),
        },
        "binary_31_of_36_and_quadrants": {
            "obs_max_3vs3_Vrow_Mcol": obs_row_m,
            "null_3vs3_mean": round(m_rm, 2),
            "null_3vs3_z": round((obs_row_m - m_rm) / sd_rm if sd_rm else 0.0, 2),
            "obs_max_2x2_quadrant": obs_quad,
            "null_2x2_mean": round(m_qd, 2),
            "null_2x2_z": round((obs_quad - m_qd) / sd_qd if sd_qd else 0.0, 2),
            "row1_vs_row4_identity_cos": round(sum(cos_vec(r1_vecs[c], r4_vecs[c]) for c in range(6)) / 6.0, 4),
            "row1_vs_row4_top5_Mcol_perms": r1_r4_perms[:5],
        },
        "geometric_curves_and_quadratic": {
            "scan_hits_out_of_576": scan_scores,
            "best_quadratic_mod6_hits": best_q_hits,
            "best_quadratic_mod6_params": best_q_params,
            "unconstrained_dom_all_hits": sum(max(by_cell[xy].count(k) for k in COLS) for xy in cells),
        },
        "exceptions_and_confusion": {
            "rule_31_of_36_exceptions": [(xy, dom_all[xy]) for xy in exceptions],
            "Vrow_145_Mcol_counts": dict(sorted(in_group_145.items())),
            "Vrow_236_Mcol_counts": dict(sorted(in_group_236.items())),
            "errors_staying_in_same_ACF_BDE_group": f"{err_same_grp}/{err_tot} ({err_same_grp/err_tot:.3f})",
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    lines = [
        "ARCUS GRID – RUNDE 8 (TRACK 1: GITTER-ALGEBRA, SPIEGELSYMMETRIE & ARCUS-KURVEN)",
        "Stand: 1. Dezember 2026",
        "",
        f"1. Mirror-X (A<->F, B<->E, C<->D) Cosinus: all={obs_mx_all:.4f} (V1-24={obs_mx_24:.4f}), Null={mmx:.4f} (z={res['mirror_symmetry']['mirror_X_cell_perm_z']:+.2f})",
        f"   Top Spalten-Paarungen: {col_pairings[:3]}",
        f"   Top Zeilen-Paarungen : {row_pairings[:3]}",
        f"   MI(|x-2.5|, y -> Mcol) = {mi_sym:.4f} vs voll {mi_full:.4f} (Anteil {mi_sym/mi_full:.1%}, Links/Rechts={mi_lr:.4f})",
        f"2. 31/36-Regel (Vrow {{1,4,5}} <-> Mcol {{A,C,F}}): {obs_row_m}/576 (Null={m_rm:.2f}, z={res['binary_31_of_36_and_quadrants']['null_3vs3_z']:+.2f})",
        f"   2x2-Quadranten-Reinheit: {obs_quad}/576 (Null={m_qd:.2f}, z={res['binary_31_of_36_and_quadrants']['null_2x2_z']:+.2f})",
        f"   Zeile 1 vs Zeile 4 beste Mcol-Perm: {r1_r4_perms[:3]}",
        f"3. Kurvenscans (max 576): {scan_scores}",
        f"   Bestes Quadrat mod 6: {best_q_hits}/576 (Params {best_q_params}) vs dom_all {res['geometric_curves_and_quadratic']['unconstrained_dom_all_hits']}/576",
        f"4. 5 Ausnahmen von 31/36: {res['exceptions_and_confusion']['rule_31_of_36_exceptions']}",
        f"   Fehler innerhalb {{ACF}}/{{BDE}}: {res['exceptions_and_confusion']['errors_staying_in_same_ACF_BDE_group']}",
    ]
    OUT_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON} and {OUT_REPORT}")


if __name__ == "__main__":
    main()
