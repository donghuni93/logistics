"""빔 복구 실험: 설정 × 시드를 프로세스 4개로 동시에 돌린다 (각 프로세스는 단일 스레드).
실행: python exp_beam.py data15.txt --time 55 --seeds 0-7 --out exp_beam.csv
"""
import argparse
import csv
import os
import statistics as st
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

CONFIGS = {
    "base":        dict(beam=1),
    "b2m2":        dict(beam=2, beam_m=2),
    "b3m3":        dict(beam=3, beam_m=3),
    "b3m3_ghost":  dict(beam=3, beam_m=3, beam_score="ghost"),
    "b3m3_p30":    dict(beam=3, beam_m=3, beam_p=0.3),
    "b3m3_k4":     dict(beam=3, beam_m=3, beam_kmax=4),
    "b3m3_k3":     dict(beam=3, beam_m=3, beam_kmax=3),
    "b3m3_k6":     dict(beam=3, beam_m=3, beam_kmax=6),
    "b4m4_k4":     dict(beam=4, beam_m=4, beam_kmax=4),
    "b3m3_k4_d04": dict(beam=3, beam_m=3, beam_kmax=4, descent_p=0.4),
    # [Gemini 검토 실험]
    "rw_all":      dict(row_win=None),                                   # 줄 디코더 후보 창 무제한 (1D 디코더 누락 주장 대리 검증)
    "k4_rw_all":   dict(beam=3, beam_m=3, beam_kmax=4, row_win=None),
    "dq":          dict(dq=True),                                        # Dirty-Queue 국소탐색
    "k4_dq":       dict(beam=3, beam_m=3, beam_kmax=4, dq=True),
    "repass":      dict(repass=True),
    "sbeam":       dict(beam=3, beam_m=3, beam_kmax=4, beam_T=0.002),
    "kesc":        dict(kick_esc=True),
    "repass_kesc": dict(repass=True, kick_esc=True),
}


def one(job):
    name, seed, data, tl = job
    import hs_alns_beam as hs
    d = hs.load_data(data)
    rows, val, s = hs.solve(d, tl, seed=seed, cfg=CONFIGS[name])
    bad = hs.check_rows(s.I, rows)
    return dict(cfg=name, seed=seed, val=round(val, 4), iters=s.it_total, beam_used=s.n_beam, viol=len(bad))


def parse_seeds(txt):
    a, _, b = txt.partition("-")
    return list(range(int(a), int(b or a) + 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--time", type=float, default=55.0)
    ap.add_argument("--seeds", default="0-7")
    ap.add_argument("--cfgs", default=",".join(CONFIGS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="exp_beam.csv")
    a = ap.parse_args()
    names = a.cfgs.split(",")
    jobs = [(n, s, a.data, a.time) for s in parse_seeds(a.seeds) for n in names]
    res = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for r in ex.map(one, jobs):
            res.append(r)
            print(r, flush=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0]))
        w.writeheader(); w.writerows(res)
    print(f"\n{'설정':<12} {'n':>3} {'최선':>10} {'중앙':>10} {'평균':>10} {'<32700':>7} {'반복(평균)':>10} {'빔사용':>7} {'위반':>4}")
    for n in names:
        rs = [r for r in res if r["cfg"] == n]
        v = [r["val"] for r in rs]
        print(f"{n:<12} {len(v):>3} {min(v):>10.2f} {st.median(v):>10.2f} {st.mean(v):>10.2f} "
              f"{sum(x < 32700 for x in v):>7} {st.mean(r['iters'] for r in rs):>10.0f} "
              f"{st.mean(r['beam_used'] for r in rs):>7.0f} {sum(r['viol'] for r in rs):>4}")
    sys.stdout.flush()
