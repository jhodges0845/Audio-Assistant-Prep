"""Validation only. Incomplete planned panels cannot authorize a new gain."""
import math
from statistics import fmean

def select(rows, planned):
    gains=(-4,0,4)
    planned=set(planned)
    panel={}
    for direction,i,g,*scores in rows:
        key=(i,int(g))
        if str(direction)!='1' or i not in planned or key in panel or key[1] not in gains:
            raise ValueError("unexpected validation row")
        panel[key]=tuple(map(float,scores[:4]))
    excluded={g:sorted(i for i in planned if len(panel.get((i,g),()))!=4 or
                    not all(map(math.isfinite,panel[i,g]))) for g in gains}
    paired=sorted(planned-set().union(*excluded.values()))
    report=dict(planned=len(planned),paired=len(paired),missing=excluded,gain=0,ranked=False)
    if not paired or len(paired)!=len(planned):
        return report
    means={g:[fmean(panel[i,g][k] for i in paired) for k in range(4)] for g in gains}
    feasible=[g for g in gains if all(means[g][k]<=means[0][k]+limit for k,limit in
                                      enumerate((.05,.002,.1),1))]
    return dict(report,gain=min(feasible,key=lambda g:(means[g][0],abs(g),g)),ranked=True)

if __name__ == "__main__":
    import argparse, csv, json
    from pathlib import Path
    parser = argparse.ArgumentParser(description="Audit a three-gain validation panel only.")
    parser.add_argument("validation_csv", type=Path)
    parser.add_argument("planned_ids", type=Path, help="Predeclared validation IDs, one per line")
    args = parser.parse_args()
    with args.validation_csv.open(newline="") as stream:
        rows = csv.reader(stream)
        if next(rows)[:7] != ["dir","id","variant","harmonic_gap_db","envelope_db","periodicity_gap","upper_db"]:
            parser.error("unexpected validation header")
        print(json.dumps(select(rows,args.planned_ids.read_text().splitlines()),sort_keys=True))
