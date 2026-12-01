"""Deterministic recheck of the principal round-6 findings from the validated dataset.

Run: python3 research/round6_recheck.py
No external packages; does not modify the validated data.
This is a reconstruction, not the original round-6 program.
"""
import json
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations
from statistics import mean
from math import comb

root = Path(__file__).resolve().parent
records = json.loads((root / "recording_all_validation.json").read_text())["records"]
strict = [r for r in records if r["strictly_supported_for_constraint_tests"]]
groups = defaultdict(list)
for r in strict:
    groups[(r["morse"], r["visual"])].append((r["video"], r["position"]))
pairs = [(a,b) for g in groups.values() for a,b in combinations(g,2)]
hist = Counter(abs(a[0]-b[0]) for a,b in pairs)
blocks = {str(s): [sum((a[0]-1)//s == (b[0]-1)//s == j for a,b in pairs) for j in range(96//s)] for s in (16,24,32)}
matrix = [[0]*96 for _ in range(96)]
for a,b in pairs:
    matrix[a[0]-1][b[0]-1] += 1
    if a[0]!=b[0]:
        matrix[b[0]-1][a[0]-1] += 1
vertical = [{k:r[k] for k in ("video","position","morse","visual")} for r in strict if r["morse"][:2]==r["visual"][:2]]
def expected_collision(rows):
    a=Counter(r["morse"] for r in rows)
    b=Counter(r["visual"] for r in rows)
    return sum(comb(n,2) for n in a.values())*sum(comb(n,2) for n in b.values())/comb(len(rows),2)
summary = {
    "records":len(records), "strict":len(strict), "unique_types":len(groups),
    "repeated_types":sum(len(g)>1 for g in groups.values()),
    "identical_event_pairs":len(pairs),
    "multiplicities":dict(sorted(Counter(map(len,groups.values())).items())),
    "mean_video_lag":mean(abs(a[0]-b[0]) for a,b in pairs),
    "lag_histogram":dict(sorted(hist.items())),
    "block_counts":blocks,
    "global_marginal_expected_collisions":expected_collision(strict),
    "repeated_edges":[{"morse":a,"visual":b,"positions":g} for (a,b),g in groups.items() if len(g)>1],
    "same_xy_strict":vertical,
    "matrix":matrix,
}
(root/"round6_recheck.json").write_text(json.dumps(summary,indent=2)+"\n")
print({k:v for k,v in summary.items() if k not in ("matrix","repeated_edges","same_xy_strict")})
# Simple self-contained SVG heatmap, preserving absolute video positions.
cell=6
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="640" height="640" viewBox="0 0 640 640"><rect width="640" height="640" fill="white"/><g transform="translate(40 40)">']
for i,row in enumerate(matrix):
    for j,value in enumerate(row):
        if value:
            color={1:"#7aaed3",2:"#3274a6"}.get(value,"#17456b")
            svg.append(f'<rect x="{j*cell}" y="{i*cell}" width="{cell}" height="{cell}" fill="{color}"><title>Videos {i+1}, {j+1}: {value}</title></rect>')
for v in range(0,96,12):
    svg.append(f'<path d="M {v*cell} 0 V 576 M 0 {v*cell} H 576" stroke="#ddd" stroke-width=".5" fill="none"/>')
    svg.append(f'<text x="{v*cell}" y="-5" font-size="9">{v+1}</text><text x="-5" y="{v*cell+6}" font-size="9" text-anchor="end">{v+1}</text>')
svg.append('<rect width="576" height="576" fill="none" stroke="#444"/></g></svg>')
(root/"round6_heatmap.svg").write_text("".join(svg))
