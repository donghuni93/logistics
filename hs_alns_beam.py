"""
Project 2 : 기둥이 있는 공장의 개별 설비 배치 — 9조 최종 솔버 (HS-ALNS, 설정 K3)
-----------------------------------------------------------------
실행 (터미널):   python hs_alns_final.py Project2_data.txt --out result.csv --time 55
실행 (노트북):   import hs_alns_final as hs;  hs.main("Project2_data.txt", "result.csv", 55)
필요 패키지: numpy (필수), scipy (있으면 마지막 LP 마무리에 사용, 없으면 자동으로 건너뜀), numba (있으면 가속, 없으면 순수 Python)
시간: --time 은 main 호출부터 result.csv 저장·재검사까지의 전체 시간 한도 (기본 55초, 제한 60초 대비 여유). 단일 프로세스.
출처: 팀 실험 ⑧ (강종훈 노트북, 분기한정 재삽입 + ALNS) 을 바탕으로 Harmonic-Spectral 초기 배치·kick/blink·Numba 가속·LP 마무리를 더함.

방법 요약
  해 표현   : 그룹마다 (방향 t, 줄 직교 좌표 c, 줄 위 설비 중심 s_1 < … < s_N)
              → 같은 방향·한 줄 정렬은 표현 자체로 항상 성립
  디코더    : 기둥(본체)·구역(버퍼 포함)·다른 설비(마주 보는 버퍼 max)·끼어들기를 모두
              줄 방향의 '금지 구간'으로 바꾼 뒤, 설비를 한 대씩 밀어 올리거나(내리거나) 놓는다
              → 기둥이 있으면 그 사이 간격만 벌어지고, 결과는 항상 실행가능
  그룹 재삽입 : 그룹 하나를 빼고 최선 (방향, 위치)을 분기한정으로 찾는다.
              목적함수 증가량 = Fu(c) + Fv(s) (분리 가능한 볼록 1차원 절댓값 합 + 외곽 둘레)
              · c 후보 = 장애물 경계에 맞닿는 점 + Fu 최소점 c* (두 경계 사이에서는 금지 구간이 같으므로 충분)
              · 하한 LB(c) = Fu(c) + min Fv 순서로 열고, LB ≥ 현재 최선이면 중단
              · 각 c 에서는 Fv 의 볼록성 때문에 최적점 s* 바로 위/아래의 실행가능 줄만 정확히 평가
  메타휴리스틱: 탐욕 구성(다중 시작) → 재삽입 국소탐색
              → 파괴·재건 LNS (무작위 / 물동량 연관 / 공간 근접 / 고비용 / 공간 띠 / 두 그룹 교환)
                · 연산자 가중치는 성과에 따라 적응(학습), 수용은 담금질(온도 감소), 정체 시 최선해에서 재출발
                · 재건 때 파괴된 그룹의 이전 포트를 '유령'으로 남겨 상대 그룹의 위치 판단에 사용
                · 페로몬 τ[그룹, 방향]: 최선해 갱신 때 강화, 주기적 증발, 확률적 재건 때 가중치로 사용
  마무리    : 방향과 모든 쌍의 분리 방향을 고정한 신뢰 영역 순차 LP (모든 좌표·줄 간격을 동시에 최적화)
  검사      : result.csv 를 다시 읽어 공장 경계·구역·기둥·간격·정렬·끼어들기를 독립적으로 재확인
"""
import bisect
import csv
import heapq
import math
import os
import random
import time

import numpy as np

os.environ.setdefault("NUMBA_NUM_THREADS", "1")
try:
    from numba import njit
    HAVE_NUMBA = True
except Exception:
    HAVE_NUMBA = False

T0 = time.perf_counter()
EPS = 1e-7          # 기하 판정 허용오차 (맞닿음은 허용)
PAD = 1e-5          # 기둥/구역/설비 경계에 붙일 때 남기는 아주 작은 여유 (CSV 반올림 대비)


# =====================================================================
# 1. 데이터 읽기
# =====================================================================
def load_data(path):
    """과제 txt 파일(파이썬 대입문 형식)을 그대로 실행해 변수들을 읽는다."""
    ns = {}
    try:
        with open(path, encoding="utf-8-sig") as f:
            src = f.read()
    except UnicodeDecodeError:                 # 윈도우에서 cp949 로 저장된 경우
        with open(path, encoding="cp949") as f:
            src = f.read()
    exec(src, ns)          # 전역=지역 하나의 사전 (파이썬 3.11 이하의 컴프리헨션 범위 문제 방지)
    ns.pop("__builtins__", None)
    return ns


class Instance:
    def __init__(self, d):
        self.d = d
        self.X, self.Y = float(d["X"]), float(d["Y"])
        self.alpha = float(d["alpha"])
        self.groups = list(d["P"])
        self.G = len(self.groups)
        self.docks = list(d["P_dock"])
        self.N = [int(d["N"][p]) for p in self.groups]
        self.names = [list(d["I"][p]) for p in self.groups]
        gi = {p: i for i, p in enumerate(self.groups)}
        for k, dk in enumerate(self.docks):
            gi[dk] = self.G + k
        self.gi = gi
        self.dock_xy = [np.array([[float(d["D_X"][dk]), float(d["D_Y"][dk])]]) for dk in self.docks]

        # ---- (그룹, 방향) 별 기하: 시계 방향 회전 규약 ----
        self.geo = [[None] * 4 for _ in range(self.G)]
        for g, p in enumerate(self.groups):
            W, H = float(d["W_0"][p]), float(d["H_0"][p])
            R, L, A, B = (float(d[k][p]) for k in ("B_R", "B_L", "B_A", "B_B"))
            ein = (float(d["E_X_in"][p]), float(d["E_Y_in"][p]))
            eout = (float(d["E_X_out"][p]), float(d["E_Y_out"][p]))
            for t in range(4):
                th = 90 * t
                rot = lambda u, v: {0: (u, v), 90: (v, -u), 180: (-u, -v), 270: (-v, u)}[th]
                w, h = (W, H) if t % 2 == 0 else (H, W)
                bR, bL, bA, bB = {0: (R, L, A, B), 90: (A, B, L, R), 180: (L, R, B, A), 270: (B, A, R, L)}[th]
                pin, pout = rot(*ein), rot(*eout)
                vert = (t % 2 == 0)              # 0°/180° → 세로 줄 (u=x, v=y), 90°/270° → 가로 줄 (u=y, v=x)
                if vert:
                    hw, hh = w / 2, h / 2
                    blo_u, bhi_u, blo_v, bhi_v = bL, bR, bB, bA
                    pin_uv, pout_uv = (pin[0], pin[1]), (pout[0], pout[1])
                else:
                    hw, hh = h / 2, w / 2
                    blo_u, bhi_u, blo_v, bhi_v = bB, bA, bL, bR
                    pin_uv, pout_uv = (pin[1], pin[0]), (pout[1], pout[0])
                pitch = 2 * hh + max(blo_v, bhi_v)          # 줄 안 최소 중심 간격
                mb_arr = np.tile([bL, bR, bB, bA], (self.N[g], 1))
                self.geo[g][t] = dict(w=w, h=h, bR=bR, bL=bL, bA=bA, bB=bB, pin=pin, pout=pout,
                                      vert=vert, hw=hw, hh=hh, blo_u=blo_u, bhi_u=bhi_u,
                                      blo_v=blo_v, bhi_v=bhi_v, pin_uv=pin_uv, pout_uv=pout_uv,
                                      pitch=pitch, mb_arr=mb_arr)

        # ---- 정적 장애물 (x0, x1, y0, y1) ----
        cols = [(d["C_X"][o] - d["C_W"][o] / 2, d["C_X"][o] + d["C_W"][o] / 2,
                 d["C_Y"][o] - d["C_H"][o] / 2, d["C_Y"][o] + d["C_H"][o] / 2) for o in d["O"]]
        zones = [(d["Q_X_low_r"][r], d["Q_X_high_r"][r], d["Q_Y_low_r"][r], d["Q_Y_high_r"][r]) for r in d["R"]]
        self.cols = np.array(cols, float).reshape(-1, 4)
        self.zones_by_g = []
        for g, p in enumerate(self.groups):
            zz = list(zones)
            for t in d["T"]:
                if d["Z"][p] >= d["G"][t]:                 # 제한 높이 이상이면 높이 제한 구역도 회피
                    zz.append((d["U_X_low_t"][t], d["U_X_high_t"][t], d["U_Y_low_t"][t], d["U_Y_high_t"][t]))
            self.zones_by_g.append(np.array(zz, float).reshape(-1, 4))

        # ---- 물동량 아크 ----
        self.out_arcs = [[] for _ in range(self.G)]
        self.in_arcs = [[] for _ in range(self.G)]
        self.arcs = []
        for (p, q), f in d["F"].items():
            if f and f > 0:
                a, b = gi[p], gi[q]
                self.arcs.append((a, b, float(f)))
                if a < self.G:
                    self.out_arcs[a].append((b, float(f)))
                if b < self.G:
                    self.in_arcs[b].append((a, float(f)))
        self.flowdeg = [sum(f for _, f in self.out_arcs[g]) + sum(f for _, f in self.in_arcs[g]) for g in range(self.G)]
        self.rel = np.zeros((self.G, self.G))
        for a, b, f in self.arcs:
            if a < self.G and b < self.G:
                self.rel[a, b] += f
                self.rel[b, a] += f
        # [E-622] Numba 커널용 고정 배열 사전 패킹
        self.N_arr = np.array(self.N, dtype=np.int64)
        poff = [0]
        for g in range(self.G):
            poff.append(poff[-1] + self.N[g])
        for _ in range(len(self.docks)):
            poff.append(poff[-1] + 1)
        self.port_off = np.array(poff, dtype=np.int64)
        self.total_mach = int(self.port_off[self.G])
        self.total_ports = int(self.port_off[-1])
        self.dock_xy_flat = np.array([[float(d["D_X"][dk]), float(d["D_Y"][dk])] for dk in self.docks], dtype=np.float64).reshape(-1, 2)
        self.arc_a = np.array([a for a, _, _ in self.arcs], dtype=np.int64)
        self.arc_b = np.array([b for _, b, _ in self.arcs], dtype=np.int64)
        self.arc_f = np.array([f for _, _, f in self.arcs], dtype=np.float64)
        self.out_q = [np.array([q for q, _ in self.out_arcs[g]], dtype=np.int64) for g in range(self.G)]
        self.out_f = [np.array([f for _, f in self.out_arcs[g]], dtype=np.float64) for g in range(self.G)]
        self.in_q = [np.array([q for q, _ in self.in_arcs[g]], dtype=np.int64) for g in range(self.G)]
        self.in_f = [np.array([f for _, f in self.in_arcs[g]], dtype=np.float64) for g in range(self.G)]

    @staticmethod
    def uv(rects, vert):
        """(x0,x1,y0,y1) 배열을 줄 좌표계 (u0,u1,v0,v1) 로."""
        return rects if vert else rects[:, [2, 3, 0, 1]]


# =====================================================================
# 2. 배치 상태
# =====================================================================
class Layout:
    __slots__ = ("I", "t", "c", "pos", "body", "mb", "env", "bb", "pin", "pout",
                 "pin_all", "pout_all", "body_all", "mb_all", "env_all", "bb_all", "placed_arr")

    def __init__(self, inst):
        G = inst.G
        self.I = inst
        self.t = [-1] * G
        self.c = [0.0] * G
        self.pos = [None] * G
        self.body = [None] * G     # (N,4) 본체 x0,x1,y0,y1
        self.mb = [None] * G       # (N,4) 회전 후 버퍼 bL,bR,bB,bA
        self.env = [None] * G      # 그룹 본체 외접 사각형 (끼어들기 판정용)
        self.bb = [None] * G       # 그룹 버퍼 외접 사각형 (면적항용)
        self.pin = [None] * G
        self.pout = [None] * G
        self.pin_all = np.zeros((inst.total_ports, 2), dtype=np.float64)
        self.pout_all = np.zeros((inst.total_ports, 2), dtype=np.float64)
        if inst.total_ports > inst.total_mach:
            self.pin_all[inst.total_mach:] = inst.dock_xy_flat
            self.pout_all[inst.total_mach:] = inst.dock_xy_flat
        self.body_all = np.zeros((inst.total_mach, 4), dtype=np.float64)
        self.mb_all = np.zeros((inst.total_mach, 4), dtype=np.float64)
        self.env_all = np.zeros((G, 4), dtype=np.float64)
        self.bb_all = np.zeros((G, 4), dtype=np.float64)
        self.placed_arr = np.zeros(G, dtype=np.bool_)

    def copy(self):
        n = Layout.__new__(Layout)
        n.I = self.I
        n.t = self.t[:]; n.c = self.c[:]; n.pos = self.pos[:]
        n.body = self.body[:]; n.mb = self.mb[:]; n.env = self.env[:]
        n.bb = self.bb[:]; n.pin = self.pin[:]; n.pout = self.pout[:]
        n.pin_all = self.pin_all.copy()
        n.pout_all = self.pout_all.copy()
        n.body_all = self.body_all.copy()
        n.mb_all = self.mb_all.copy()
        n.env_all = self.env_all.copy()
        n.bb_all = self.bb_all.copy()
        n.placed_arr = self.placed_arr.copy()
        return n

    def placed(self, g):
        return self.t[g] >= 0

    def set(self, g, t, c, pos):
        I = self.I
        e = I.geo[g][t]
        pos = np.asarray(pos, dtype=np.float64)
        n = pos.shape[0]
        cf = float(c)
        w2, h2 = e["w"] * 0.5, e["h"] * 0.5
        body = np.empty((n, 4), dtype=np.float64)
        pin = np.empty((n, 2), dtype=np.float64)
        pout = np.empty((n, 2), dtype=np.float64)
        epin0, epin1 = e["pin"]
        epout0, epout1 = e["pout"]
        pmin = float(pos.min()); pmax = float(pos.max())
        if e["vert"]:
            x0, x1 = cf - w2, cf + w2
            y0, y1 = pmin - h2, pmax + h2
            body[:, 0] = x0; body[:, 1] = x1
            body[:, 2] = pos - h2; body[:, 3] = pos + h2
            pin[:, 0] = cf + epin0; pin[:, 1] = pos + epin1
            pout[:, 0] = cf + epout0; pout[:, 1] = pos + epout1
        else:
            x0, x1 = pmin - w2, pmax + w2
            y0, y1 = cf - h2, cf + h2
            body[:, 0] = pos - w2; body[:, 1] = pos + w2
            body[:, 2] = y0; body[:, 3] = y1
            pin[:, 0] = pos + epin0; pin[:, 1] = cf + epin1
            pout[:, 0] = pos + epout0; pout[:, 1] = cf + epout1
        env = (x0, x1, y0, y1)
        bb = (x0 - e["bL"], x1 + e["bR"], y0 - e["bB"], y1 + e["bA"])
        self.t[g] = t; self.c[g] = cf; self.pos[g] = pos
        self.body[g] = body; self.mb[g] = e["mb_arr"]
        self.env[g] = env; self.bb[g] = bb
        self.pin[g] = pin; self.pout[g] = pout
        p0 = I.port_off[g]; p1 = I.port_off[g + 1]
        self.body_all[p0:p1] = body
        self.mb_all[p0:p1] = e["mb_arr"]
        self.pin_all[p0:p1] = pin
        self.pout_all[p0:p1] = pout
        self.env_all[g, 0] = x0; self.env_all[g, 1] = x1; self.env_all[g, 2] = y0; self.env_all[g, 3] = y1
        self.bb_all[g, 0] = bb[0]; self.bb_all[g, 1] = bb[1]; self.bb_all[g, 2] = bb[2]; self.bb_all[g, 3] = bb[3]
        self.placed_arr[g] = True

    def save_g(self, g):
        return (self.t[g], self.c[g], self.pos[g], self.body[g], self.mb[g],
                self.env[g], self.bb[g], self.pin[g], self.pout[g])

    def restore_g(self, g, sv):
        t, cf, pos, body, mb, env, bb, pin, pout = sv
        self.t[g] = t; self.c[g] = cf; self.pos[g] = pos
        self.body[g] = body; self.mb[g] = mb
        self.env[g] = env; self.bb[g] = bb
        self.pin[g] = pin; self.pout[g] = pout
        p0 = self.I.port_off[g]; p1 = self.I.port_off[g + 1]
        self.body_all[p0:p1] = body
        self.mb_all[p0:p1] = mb
        self.pin_all[p0:p1] = pin
        self.pout_all[p0:p1] = pout
        self.env_all[g, 0] = env[0]; self.env_all[g, 1] = env[1]; self.env_all[g, 2] = env[2]; self.env_all[g, 3] = env[3]
        self.bb_all[g, 0] = bb[0]; self.bb_all[g, 1] = bb[1]; self.bb_all[g, 2] = bb[2]; self.bb_all[g, 3] = bb[3]
        self.placed_arr[g] = True

    def remove(self, g):
        self.t[g] = -1
        self.pos[g] = None
        self.placed_arr[g] = False

    # ---- 목적함수 ----
    def ports(self, q, kind):
        I = self.I
        if q >= I.G:
            return I.dock_xy[q - I.G]
        if self.t[q] < 0:
            return None
        return self.pin[q] if kind == "in" else self.pout[q]

    def objective(self):
        I = self.I
        if HAVE_NUMBA:
            return _objective_nb(I.arc_a, I.arc_b, I.arc_f, I.port_off,
                                 self.pin_all, self.pout_all, self.placed_arr, self.bb_all, I.G, I.alpha)
        flow = 0.0
        for a, b, f in I.arcs:
            po, pi = self.ports(a, "out"), self.ports(b, "in")
            if po is None or pi is None:
                continue
            flow += f * np.abs(po[:, None, :] - pi[None, :, :]).sum() / (len(po) * len(pi))
        bbs = [self.bb[g] for g in range(I.G) if self.t[g] >= 0]
        if not bbs:
            return flow, 0.0
        bbs = np.array(bbs)
        area = I.alpha * ((bbs[:, 1].max() - bbs[:, 0].min()) + (bbs[:, 3].max() - bbs[:, 2].min()))
        return flow, area

    def total(self):
        f, a = self.objective()
        return f + a


# =====================================================================
# 3. 그룹 재삽입 (핵심 연산)
# =====================================================================
def _merge_sorted(a, b):
    """시작점이 이미 정렬된 열린 구간들의 합집합."""
    if len(a) == 0:
        return [], []
    cm = np.maximum.accumulate(b)
    start = np.empty(len(a), bool)
    start[0] = True
    start[1:] = a[1:] >= cm[:-1] - EPS
    idx = np.flatnonzero(start)
    ends = np.empty_like(idx)
    ends[:-1] = idx[1:] - 1
    ends[-1] = len(a) - 1
    return a[idx].tolist(), cm[ends].tolist()


def _decode(A, B, hard, vmin, vmax, n, pitch, hh, s1):
    """줄 방향 밀어 올리기 디코더. 금지 구간(열린 구간)에 걸리면 구간 끝으로 점프."""
    s = s1 if s1 > vmin else vmin
    out = []
    prev = None
    for k in range(n):
        if prev is not None and s < prev + pitch:
            s = prev + pitch
        i = bisect.bisect_left(A, s - EPS) - 1
        if i >= 0 and B[i] > s + EPS:
            s = B[i]
        if s > vmax + EPS:
            return None
        out.append(s)
        prev = s
    if hard:
        lo, hi = out[0] - hh, out[-1] + hh
        for h0, h1 in hard:
            if h0 < hi - EPS and h1 > lo + EPS:
                return None
    return out


def _decode_down(A, B, hard, vmin, vmax, n, pitch, hh, e):
    """위에서 아래로 밀어 내리는 디코더 (금지 구간에 걸리면 구간 시작으로 점프)."""
    s = e if e < vmax else vmax
    out = []
    prev = None
    for k in range(n):
        if prev is not None and s > prev - pitch:
            s = prev - pitch
        i = bisect.bisect_left(A, s - EPS) - 1
        if i >= 0 and B[i] > s + EPS:
            s = A[i]
        if s < vmin - EPS:
            return None
        out.append(s)
        prev = s
    out.reverse()
    if hard:
        lo, hi = out[0] - hh, out[-1] + hh
        for h0, h1 in hard:
            if h0 < hi - EPS and h1 > lo + EPS:
                return None
    return out


# ---- 선택적 Numba JIT 가속 커널 (미설치 환경에서는 순수 Python 자동 폴백) ----
if HAVE_NUMBA:
    @njit(cache=True)
    def _bisect_left_nb(arr, n_arr, x):
        lo, hi = 0, n_arr
        while lo < hi:
            mid = (lo + hi) >> 1
            if arr[mid] < x:
                lo = mid + 1
            else:
                hi = mid
        return lo

    @njit(cache=True)
    def _bisect_right_nb(arr, n_arr, x):
        lo, hi = 0, n_arr
        while lo < hi:
            mid = (lo + hi) >> 1
            if x < arr[mid]:
                hi = mid
            else:
                lo = mid + 1
        return lo

    @njit(cache=True)
    def _filter_merge_buf_nb(CL, CH, AA, BB, c_lo, c_hi, eps, out_a, out_b):
        m = len(CL)
        cnt = 0
        cur_end = -1e300
        for i in range(m):
            if CL[i] < c_lo and CH[i] > c_hi:
                s, e = AA[i], BB[i]
                if cnt == 0:
                    out_a[0], out_b[0], cur_end, cnt = s, e, e, 1
                elif s >= cur_end - eps:
                    out_a[cnt], out_b[cnt], cur_end = s, e, e
                    cnt += 1
                elif e > cur_end:
                    cur_end = e
                    out_b[cnt - 1] = e
        return cnt

    @njit(cache=True)
    def _filter_hard_buf_nb(HL, HH, HA, HB, c_lo, c_hi, out_a, out_b):
        m = len(HL)
        cnt = 0
        for i in range(m):
            if HL[i] < c_lo and HH[i] > c_hi:
                out_a[cnt], out_b[cnt] = HA[i], HB[i]
                cnt += 1
        return cnt

    @njit(cache=True)
    def _violates_hard_nb(lo, hi, ha, hb, eps):
        for i in range(len(ha)):
            if ha[i] < hi - eps and hb[i] > lo + eps:
                return True
        return False

    @njit(cache=True)
    def _decode_up_nb(A, B, ha, hb, vmin, vmax, n, pitch, hh, start_v, eps, buf):
        na = len(A)
        s = start_v if start_v > vmin else vmin
        for k in range(n):
            if k > 0 and s < buf[k - 1] + pitch:
                s = buf[k - 1] + pitch
            idx = _bisect_left_nb(A, na, s - eps) - 1
            if idx >= 0 and B[idx] > s + eps:
                s = B[idx]
            if s > vmax + eps:
                return False
            buf[k] = s
        if len(ha) > 0 and _violates_hard_nb(buf[0] - hh, buf[n - 1] + hh, ha, hb, eps):
            return False
        return True

    @njit(cache=True)
    def _decode_down_nb(A, B, ha, hb, vmin, vmax, n, pitch, hh, end_v, eps, buf):
        na = len(A)
        s = end_v if end_v < vmax else vmax
        for k in range(n):
            if k > 0 and s > buf[n - k] - pitch:
                s = buf[n - k] - pitch
            idx = _bisect_left_nb(A, na, s - eps) - 1
            if idx >= 0 and B[idx] > s + eps:
                s = A[idx]
            if s < vmin - eps:
                return False
            buf[n - 1 - k] = s
        if len(ha) > 0 and _violates_hard_nb(buf[0] - hh, buf[n - 1] + hh, ha, hb, eps):
            return False
        return True

    @njit(cache=True)
    def _eval_row_cost_nb(pos, n, T0, W0, fu_val, has_vb, vb0, vb1, alpha, hh, blo_v, bhi_v):
        flow_v = 0.0
        nt = len(T0)
        for k in range(n):
            pk = pos[k]
            s = 0.0
            for j in range(nt):
                d = pk - T0[j]
                if d < 0.0:
                    d = -d
                s += d * W0[j]
            flow_v += s
        if not has_vb:
            bbv = alpha * (pos[n - 1] - pos[0] + 2.0 * hh + blo_v + bhi_v)
        else:
            hi = pos[n - 1] + hh + bhi_v
            lo = pos[0] - hh - blo_v
            top = vb1 if vb1 > hi else hi
            bot = vb0 if vb0 < lo else lo
            bbv = alpha * (top - bot)
        return fu_val + flow_v + bbv

    @njit(cache=True)
    def _eval_c_rows_buf_nb(
        CL, CH, AA, BB, HL, HH, HA, HB,
        c, fu_val, vmin, vmax, n, pitch, hh, sstar, span,
        win, both, T0, W0, has_vb, vb0, vb1, alpha, blo_v, bhi_v, eps,
        A_buf, B_buf, ha_buf, hb_buf, out_pos, out_val, buf, s_cands, e_cands,
    ):
        c_lo, c_hi = c - eps, c + eps
        na = _filter_merge_buf_nb(CL, CH, AA, BB, c_lo, c_hi, eps, A_buf, B_buf)
        nh = _filter_hard_buf_nb(HL, HH, HA, HB, c_lo, c_hi, ha_buf, hb_buf)
        A = A_buf[:na]; B = B_buf[:na]
        ha = ha_buf[:nh]; hb = hb_buf[:nh]
        if win > na:
            win = na
        rcnt = 0
        lo, hi = vmin, vmax - span
        s0 = min(max(sstar, lo), hi)

        for dir_i in range(2):
            up = (dir_i == 0)
            s = s0
            moved = False
            for _ in range(200):
                moved = False
                for k in range(n):
                    v = s + k * pitch
                    idx = _bisect_left_nb(A, na, v - eps) - 1
                    if idx >= 0 and B[idx] > v + eps:
                        s = (B[idx] - k * pitch) if up else (A[idx] - k * pitch)
                        moved = True
                        break
                if not moved and nh > 0:
                    for i in range(nh):
                        if ha[i] < s + span + hh - eps and hb[i] > s - hh + eps:
                            s = (hb[i] + hh) if up else (ha[i] - span - hh)
                            moved = True
                            break
                if not moved or s > hi + eps or s < lo - eps:
                    break
            if not moved and lo - eps <= s <= hi + eps:
                for k in range(n):
                    out_pos[rcnt, k] = s + k * pitch
                out_val[rcnt] = _eval_row_cost_nb(
                    out_pos[rcnt], n, T0, W0, fu_val, has_vb, vb0, vb1, alpha, hh, blo_v, bhi_v
                )
                rcnt += 1

        if n >= 2 and na > 0:
            scnt = 1
            s_cands[0] = s0
            k0 = _bisect_left_nb(B, na, s0 - span - pitch)
            k_end = k0 + win if k0 + win < na else na
            for k in range(k0, k_end):
                if B[k] <= s0 + pitch:
                    s_cands[scnt] = B[k]
                    scnt += 1
            if both:
                a_lo = _bisect_left_nb(A, na, s0 - span - pitch)
                a_hi = _bisect_right_nb(A, na, s0 + pitch)
                a_lim = a_lo + win if a_lo + win < a_hi else a_hi
                for k in range(a_lo, a_lim):
                    s_cands[scnt] = A[k]
                    scnt += 1
            for i in range(scnt):
                if _decode_up_nb(A, B, ha, hb, vmin, vmax, n, pitch, hh, s_cands[i], eps, buf):
                    dup = False
                    p0 = buf[0]
                    for r in range(rcnt):
                        if abs(out_pos[r, 0] - p0) < 1e-7:
                            dup = True
                            break
                    if not dup:
                        for k in range(n):
                            out_pos[rcnt, k] = buf[k]
                        out_val[rcnt] = _eval_row_cost_nb(
                            out_pos[rcnt], n, T0, W0, fu_val, has_vb, vb0, vb1, alpha, hh, blo_v, bhi_v
                        )
                        rcnt += 1

            ecnt = 1
            e_cands[0] = s0 + span
            k1 = _bisect_right_nb(A, na, s0 + 2.0 * span + pitch)
            k_beg = k1 - win if k1 - win > 0 else 0
            for k in range(k_beg, k1):
                if A[k] >= s0 + span - pitch:
                    e_cands[ecnt] = A[k]
                    ecnt += 1
            if both:
                b_lo = _bisect_left_nb(B, na, s0 + span - pitch)
                b_hi = _bisect_right_nb(B, na, s0 + 2.0 * span + pitch)
                b_beg = b_hi - win if b_hi - win > b_lo else b_lo
                for k in range(b_beg, b_hi):
                    e_cands[ecnt] = B[k]
                    ecnt += 1
            for i in range(ecnt):
                if _decode_down_nb(A, B, ha, hb, vmin, vmax, n, pitch, hh, e_cands[i], eps, buf):
                    dup = False
                    p0 = buf[0]
                    for r in range(rcnt):
                        if abs(out_pos[r, 0] - p0) < 1e-7:
                            dup = True
                            break
                    if not dup:
                        for k in range(n):
                            out_pos[rcnt, k] = buf[k]
                        out_val[rcnt] = _eval_row_cost_nb(
                            out_pos[rcnt], n, T0, W0, fu_val, has_vb, vb0, vb1, alpha, hh, blo_v, bhi_v
                        )
                        rcnt += 1
        elif rcnt == 0:
            if _decode_up_nb(A, B, ha, hb, vmin, vmax, n, pitch, hh, s0, eps, buf):
                for k in range(n):
                    out_pos[rcnt, k] = buf[k]
                out_val[rcnt] = _eval_row_cost_nb(
                    out_pos[rcnt], n, T0, W0, fu_val, has_vb, vb0, vb1, alpha, hh, blo_v, bhi_v
                )
                rcnt += 1
            if _decode_down_nb(A, B, ha, hb, vmin, vmax, n, pitch, hh, s0 + span, eps, buf):
                if not (rcnt > 0 and abs(out_pos[0, 0] - buf[0]) < 1e-7):
                    for k in range(n):
                        out_pos[rcnt, k] = buf[k]
                    out_val[rcnt] = _eval_row_cost_nb(
                        out_pos[rcnt], n, T0, W0, fu_val, has_vb, vb0, vb1, alpha, hh, blo_v, bhi_v
                    )
                    rcnt += 1
        return rcnt

    @njit(cache=True)
    def _eval_c_rows_nb(
        CL, CH, AA, BB, HL, HH, HA, HB,
        c, fu_val, vmin, vmax, n, pitch, hh, sstar, span,
        win, both, T0, W0, has_vb, vb0, vb1, alpha, blo_v, bhi_v, eps,
    ):
        m = len(CL); mh = len(HL)
        wcap = m if win > m else win
        A_buf = np.empty(m, dtype=np.float64); B_buf = np.empty(m, dtype=np.float64)
        ha_buf = np.empty(mh, dtype=np.float64); hb_buf = np.empty(mh, dtype=np.float64)
        max_rows = 4 + (4 * wcap + 4 if (n >= 2 and m > 0) else 2)
        out_pos = np.empty((max_rows, n), dtype=np.float64)
        out_val = np.empty(max_rows, dtype=np.float64)
        buf = np.empty(n, dtype=np.float64)
        s_cands = np.empty(2 * wcap + 2, dtype=np.float64)
        e_cands = np.empty(2 * wcap + 2, dtype=np.float64)
        rcnt = _eval_c_rows_buf_nb(
            CL, CH, AA, BB, HL, HH, HA, HB,
            c, fu_val, vmin, vmax, n, pitch, hh, sstar, span,
            win, both, T0, W0, has_vb, vb0, vb1, alpha, blo_v, bhi_v, eps,
            A_buf, B_buf, ha_buf, hb_buf, out_pos, out_val, buf, s_cands, e_cands,
        )
        return out_val[:rcnt], out_pos[:rcnt]

    @njit(cache=True)
    def _collect_ports_nb(out_q, out_f, in_q, in_f, port_off, pin_all, pout_all, placed_arr, G, N):
        n_in = 0
        for i in range(out_q.shape[0]):
            q = out_q[i]
            if q >= G or placed_arr[q]:
                n_in += port_off[q + 1] - port_off[q]
        n_out = 0
        for i in range(in_q.shape[0]):
            q = in_q[i]
            if q >= G or placed_arr[q]:
                n_out += port_off[q + 1] - port_off[q]
        Pin = np.empty((n_in, 2), dtype=np.float64)
        Pout = np.empty((n_out, 2), dtype=np.float64)
        W0 = np.empty(n_in + n_out, dtype=np.float64)
        off = 0
        for i in range(out_q.shape[0]):
            q = out_q[i]
            if q >= G or placed_arr[q]:
                p0 = port_off[q]; p1 = port_off[q + 1]
                wv = out_f[i] / (N * (p1 - p0))
                for j in range(p0, p1):
                    Pin[off, 0] = pin_all[j, 0]; Pin[off, 1] = pin_all[j, 1]
                    W0[off] = wv; off += 1
        off_o = 0
        for i in range(in_q.shape[0]):
            q = in_q[i]
            if q >= G or placed_arr[q]:
                p0 = port_off[q]; p1 = port_off[q + 1]
                wv = in_f[i] / (N * (p1 - p0))
                for j in range(p0, p1):
                    Pout[off_o, 0] = pout_all[j, 0]; Pout[off_o, 1] = pout_all[j, 1]
                    W0[n_in + off_o] = wv; off_o += 1
        return Pin, Pout, W0


    @njit(cache=True)
    def _objective_nb(arc_a, arc_b, arc_f, port_off, pin_all, pout_all, placed_arr, bb_all, G, alpha):
        flow = 0.0
        na = arc_a.shape[0]
        for idx in range(na):
            a = arc_a[idx]
            b = arc_b[idx]
            if (a < G and not placed_arr[a]) or (b < G and not placed_arr[b]):
                continue
            a0 = port_off[a]; a1 = port_off[a + 1]
            b0 = port_off[b]; b1 = port_off[b + 1]
            s = 0.0
            for i in range(a0, a1):
                ox = pout_all[i, 0]; oy = pout_all[i, 1]
                for j in range(b0, b1):
                    dx = ox - pin_all[j, 0]
                    if dx < 0.0: dx = -dx
                    dy = oy - pin_all[j, 1]
                    if dy < 0.0: dy = -dy
                    s += dx + dy
            flow += arc_f[idx] * s / ((a1 - a0) * (b1 - b0))
        any_p = False
        mnx = 1e300; mxx = -1e300; mny = 1e300; mxy = -1e300
        for g in range(G):
            if placed_arr[g]:
                any_p = True
                x0 = bb_all[g, 0]; x1 = bb_all[g, 1]; y0 = bb_all[g, 2]; y1 = bb_all[g, 3]
                if x0 < mnx: mnx = x0
                if x1 > mxx: mxx = x1
                if y0 < mny: mny = y0
                if y1 > mxy: mxy = y1
        if not any_p:
            return flow, 0.0
        return flow, alpha * ((mxx - mnx) + (mxy - mny))

    @njit(cache=True)
    def _eval_fu_1_nb(c, Tu, W0, N, has_vb, ou0, ou1, alpha, hw, blo_u, bhi_u):
        f = 0.0
        n_tu = Tu.shape[0]
        for i in range(n_tu):
            d = c - Tu[i]
            if d < 0.0:
                d = -d
            f += d * (W0[i] * N)
        if has_vb:
            hi = c + hw + bhi_u
            lo = c - hw - blo_u
            m_hi = ou1 if ou1 > hi else hi
            m_lo = ou0 if ou0 < lo else lo
            return f + alpha * (m_hi - m_lo)
        return f + alpha * (2.0 * hw + blo_u + bhi_u)

    @njit(cache=True)
    def _eval_fk_1_nb(s, Tv, W0, N, n_p, has_vb, vb0, vb1, alpha, span, hh, blo_v, bhi_v):
        f = 0.0
        if n_p > 0:
            for k in range(N):
                base = k * n_p
                for i in range(n_p):
                    d = s - Tv[base + i]
                    if d < 0.0:
                        d = -d
                    f += d * W0[i]
        hi = s + span + hh + bhi_v
        lo = s - hh - blo_v
        if has_vb:
            m_hi = vb1 if vb1 > hi else hi
            m_lo = vb0 if vb0 < lo else lo
            return f + alpha * (m_hi - m_lo)
        return f + alpha * (hi - lo)

    @njit(cache=True)
    def _candidates_nb(
        g_cur, G, ts_mask, geo_valid, geo_vert, geo_hw, geo_hh, geo_pitch,
        geo_blo_u, geo_bhi_u, geo_blo_v, geo_bhi_v,
        geo_pin_u, geo_pin_v, geo_pout_u, geo_pout_v,
        geo_cmin, geo_cmax, geo_vmin, geo_vmax, geo_span,
        stat_off, stat_cl, stat_ch, stat_a, stat_b,
        Pin, Pout, W0,
        body_all, mb_all, env_all, bb_all, placed_arr, port_off, N_arr,
        N, pad, alpha, EPSv, win_val, row_both, keep, maxdec
    ):
        """[E-622] pre 장애물 필터(①) + 방향별 표 만들기(②) + 분기한정 후보 방문 루프(③) 통합 Numba 커널."""
        # 0) 배치된 타 그룹 장애물 + obb 추출 (파이썬 np.concatenate 완전 제거)
        n_body = 0
        n_env = 0
        has_obb = False
        obb0 = 1e300; obb1 = -1e300; obb2 = 1e300; obb3 = -1e300
        for q in range(G):
            if q != g_cur and placed_arr[q]:
                n_body += N_arr[q]
                if N_arr[q] >= 2:
                    n_env += 1
                has_obb = True
                if bb_all[q, 0] < obb0: obb0 = bb_all[q, 0]
                if bb_all[q, 1] > obb1: obb1 = bb_all[q, 1]
                if bb_all[q, 2] < obb2: obb2 = bb_all[q, 2]
                if bb_all[q, 3] > obb3: obb3 = bb_all[q, 3]

        body = np.empty((n_body, 4), dtype=np.float64)
        mb = np.empty((n_body, 4), dtype=np.float64)
        envs = np.empty((n_env, 4), dtype=np.float64)
        bi = 0; ei = 0
        for q in range(G):
            if q != g_cur and placed_arr[q]:
                p0 = port_off[q]; p1 = port_off[q + 1]
                for idx in range(p0, p1):
                    body[bi, 0] = body_all[idx, 0]; body[bi, 1] = body_all[idx, 1]
                    body[bi, 2] = body_all[idx, 2]; body[bi, 3] = body_all[idx, 3]
                    mb[bi, 0] = mb_all[idx, 0]; mb[bi, 1] = mb_all[idx, 1]
                    mb[bi, 2] = mb_all[idx, 2]; mb[bi, 3] = mb_all[idx, 3]
                    bi += 1
                if N_arr[q] >= 2:
                    envs[ei, 0] = env_all[q, 0]; envs[ei, 1] = env_all[q, 1]
                    envs[ei, 2] = env_all[q, 2]; envs[ei, 3] = env_all[q, 3]
                    ei += 1

        n_in = Pin.shape[0]
        n_out = Pout.shape[0]
        n_p = n_in + n_out

        max_stat = 0
        for t in range(4):
            s_len = stat_off[t + 1] - stat_off[t]
            if s_len > max_stat:
                max_stat = s_len
        max_ntot = max_stat + n_body + n_env

        CLc = np.empty(4 * max_ntot, dtype=np.float64)
        CHc = np.empty(4 * max_ntot, dtype=np.float64)
        AAc = np.empty(4 * max_ntot, dtype=np.float64)
        BBc = np.empty(4 * max_ntot, dtype=np.float64)
        HLc = np.empty(4 * n_body, dtype=np.float64)
        HHc = np.empty(4 * n_body, dtype=np.float64)
        HAc = np.empty(4 * n_body, dtype=np.float64)
        HBc = np.empty(4 * n_body, dtype=np.float64)

        max_c_per_t = 3 + 2 * max_ntot
        Cc = np.empty(4 * max_c_per_t, dtype=np.float64)
        Fuc = np.empty(4 * max_c_per_t, dtype=np.float64)
        LB = np.empty(4 * max_c_per_t, dtype=np.float64)
        TT = np.empty(4 * max_c_per_t, dtype=np.int8)
        CI = np.empty(4 * max_c_per_t, dtype=np.int64)

        offA = np.zeros(5, dtype=np.int64)
        offH = np.zeros(5, dtype=np.int64)
        offC = np.zeros(5, dtype=np.int64)
        sstar_a = np.zeros(4, dtype=np.float64)
        vb0_a = np.zeros(4, dtype=np.float64)
        vb1_a = np.zeros(4, dtype=np.float64)
        T0m = np.empty((4, n_p), dtype=np.float64)

        tmp_cl = np.empty(max_ntot, dtype=np.float64)
        tmp_ch = np.empty(max_ntot, dtype=np.float64)
        tmp_aa = np.empty(max_ntot, dtype=np.float64)
        tmp_bb = np.empty(max_ntot, dtype=np.float64)
        Tu = np.empty(n_p, dtype=np.float64)
        Tv = np.empty(N * n_p, dtype=np.float64)
        ev_u_x = np.empty(n_p + 2, dtype=np.float64)
        ev_u_j = np.empty(n_p + 2, dtype=np.float64)
        ev_v_x = np.empty(N * n_p + 2, dtype=np.float64)
        ev_v_j = np.empty(N * n_p + 2, dtype=np.float64)
        c_raw = np.empty(max_c_per_t, dtype=np.float64)

        total_c = 0
        for t in range(4):
            offA[t + 1] = offA[t]
            offH[t + 1] = offH[t]
            offC[t + 1] = offC[t]
            if not ts_mask[t] or not geo_valid[t]:
                continue

            vert = geo_vert[t]
            hw = geo_hw[t]; hh = geo_hh[t]; pitch = geo_pitch[t]
            blo_u = geo_blo_u[t]; bhi_u = geo_bhi_u[t]
            blo_v = geo_blo_v[t]; bhi_v = geo_bhi_v[t]
            pin_u = geo_pin_u[t]; pin_v = geo_pin_v[t]
            pout_u = geo_pout_u[t]; pout_v = geo_pout_v[t]
            cmin = geo_cmin[t]; cmax = geo_cmax[t]
            vmin = geo_vmin[t]; vmax = geo_vmax[t]; span = geo_span[t]

            s0_i = stat_off[t]; s1_i = stat_off[t + 1]; ns = s1_i - s0_i
            for i in range(ns):
                tmp_cl[i] = stat_cl[s0_i + i]; tmp_ch[i] = stat_ch[s0_i + i]
                tmp_aa[i] = stat_a[s0_i + i]; tmp_bb[i] = stat_b[s0_i + i]

            h_off = offH[t]
            if vert:
                for i in range(n_body):
                    b0 = body[i, 0]; b1 = body[i, 1]; b2 = body[i, 2]; b3 = body[i, 3]
                    mlu = mb[i, 0]; mhu = mb[i, 1]; mlv = mb[i, 2]; mhv = mb[i, 3]
                    idx = ns + i
                    tmp_cl[idx] = b0 - hw - (bhi_u if bhi_u > mlu else mlu)
                    tmp_ch[idx] = b1 + hw + (blo_u if blo_u > mhu else mhu)
                    tmp_aa[idx] = b2 - hh - (bhi_v if bhi_v > mlv else mlv) - pad
                    tmp_bb[idx] = b3 + hh + (blo_v if blo_v > mhv else mhv) + pad
                    HLc[h_off + i] = b0 - hw; HHc[h_off + i] = b1 + hw
                    HAc[h_off + i] = b2; HBc[h_off + i] = b3
                for i in range(n_env):
                    idx = ns + n_body + i
                    tmp_cl[idx] = envs[i, 0] - hw; tmp_ch[idx] = envs[i, 1] + hw
                    tmp_aa[idx] = envs[i, 2] - hh - pad; tmp_bb[idx] = envs[i, 3] + hh + pad
            else:
                for i in range(n_body):
                    b0 = body[i, 2]; b1 = body[i, 3]; b2 = body[i, 0]; b3 = body[i, 1]
                    mlu = mb[i, 2]; mhu = mb[i, 3]; mlv = mb[i, 0]; mhv = mb[i, 1]
                    idx = ns + i
                    tmp_cl[idx] = b0 - hw - (bhi_u if bhi_u > mlu else mlu)
                    tmp_ch[idx] = b1 + hw + (blo_u if blo_u > mhu else mhu)
                    tmp_aa[idx] = b2 - hh - (bhi_v if bhi_v > mlv else mlv) - pad
                    tmp_bb[idx] = b3 + hh + (blo_v if blo_v > mhv else mhv) + pad
                    HLc[h_off + i] = b0 - hw; HHc[h_off + i] = b1 + hw
                    HAc[h_off + i] = b2; HBc[h_off + i] = b3
                for i in range(n_env):
                    idx = ns + n_body + i
                    tmp_cl[idx] = envs[i, 2] - hw; tmp_ch[idx] = envs[i, 3] + hw
                    tmp_aa[idx] = envs[i, 0] - hh - pad; tmp_bb[idx] = envs[i, 1] + hh + pad

            ntot = ns + n_body + n_env
            so = np.argsort(tmp_aa[:ntot], kind="mergesort")
            a_off = offA[t]
            for i in range(ntot):
                si = so[i]
                CLc[a_off + i] = tmp_cl[si]; CHc[a_off + i] = tmp_ch[si]
                AAc[a_off + i] = tmp_aa[si]; BBc[a_off + i] = tmp_bb[si]
            offA[t + 1] = a_off + ntot
            offH[t + 1] = h_off + n_body

            ui = 0 if vert else 1
            vi = 1 if vert else 0
            for i in range(n_in):
                Tu[i] = Pin[i, ui] - pout_u
                T0m[t, i] = Pin[i, vi] - pout_v
            for i in range(n_out):
                Tu[n_in + i] = Pout[i, ui] - pin_u
                T0m[t, n_in + i] = Pout[i, vi] - pin_v
            for k in range(N):
                kp = k * pitch; base = k * n_p
                for i in range(n_p):
                    Tv[base + i] = T0m[t, i] - kp

            if has_obb:
                if vert:
                    ou0 = obb0; ou1 = obb1; vb0 = obb2; vb1 = obb3
                else:
                    ou0 = obb2; ou1 = obb3; vb0 = obb0; vb1 = obb1
                vb0_a[t] = vb0; vb1_a[t] = vb1
            else:
                ou0 = 0.0; ou1 = 0.0; vb0 = 0.0; vb1 = 0.0

            tot_wu = 0.0
            for i in range(n_p):
                wi = W0[i] * N
                tot_wu += wi
                ev_u_x[i] = Tu[i]; ev_u_j[i] = 2.0 * wi
            n_evu = n_p
            if has_obb:
                ev_u_x[n_evu] = ou1 - hw - bhi_u; ev_u_j[n_evu] = alpha; n_evu += 1
                ev_u_x[n_evu] = ou0 + hw + blo_u; ev_u_j[n_evu] = alpha; n_evu += 1
            if n_evu > 0:
                eu_o = np.argsort(ev_u_x[:n_evu], kind="mergesort")
                sl_u = -tot_wu - (alpha if has_obb else 0.0)
                c_lo_o = cmax; c_hi_o = cmax; got_lo = False
                for i in range(n_evu):
                    ei = eu_o[i]
                    sl_u += ev_u_j[ei]
                    if not got_lo and sl_u >= -1e-12:
                        c_lo_o = ev_u_x[ei]; got_lo = True
                    if sl_u > 1e-12:
                        c_hi_o = ev_u_x[ei]; break
                if c_lo_o < cmin: c_lo_o = cmin
                elif c_lo_o > cmax: c_lo_o = cmax
                if c_hi_o < cmin: c_hi_o = cmin
                elif c_hi_o > cmax: c_hi_o = cmax
                if c_hi_o <= c_lo_o + 1e-11:
                    cstar = c_lo_o
                else:
                    cstar = c_lo_o
                    found_c = False
                    for i in range(n_p):
                        v = Tu[i]
                        if v < cmin: v = cmin
                        elif v > cmax: v = cmax
                        if c_lo_o - 1e-11 <= v <= c_hi_o + 1e-11:
                            cstar = v; found_c = True; break
                    if not found_c:
                        if c_lo_o - 1e-11 <= cmin <= c_hi_o + 1e-11:
                            cstar = cmin
                        elif c_lo_o - 1e-11 <= cmax <= c_hi_o + 1e-11:
                            cstar = cmax
                        elif has_obb:
                            v1 = ou1 - hw - bhi_u
                            if v1 < cmin: v1 = cmin
                            elif v1 > cmax: v1 = cmax
                            v2 = ou0 + hw + blo_u
                            if v2 < cmin: v2 = cmin
                            elif v2 > cmax: v2 = cmax
                            if c_lo_o - 1e-11 <= v1 <= c_hi_o + 1e-11:
                                cstar = v1
                            elif c_lo_o - 1e-11 <= v2 <= c_hi_o + 1e-11:
                                cstar = v2
            else:
                cstar = cmin

            n_cr = 0
            c_lo_lim = cmin - EPSv; c_hi_lim = cmax + EPSv
            if cstar >= c_lo_lim and cstar <= c_hi_lim:
                c_raw[n_cr] = round(cstar, 7); n_cr += 1
            if cmin >= c_lo_lim and cmin <= c_hi_lim:
                c_raw[n_cr] = round(cmin, 7); n_cr += 1
            if cmax >= c_lo_lim and cmax <= c_hi_lim:
                c_raw[n_cr] = round(cmax, 7); n_cr += 1
            for i in range(ntot):
                v = CLc[a_off + i] - pad
                if v >= c_lo_lim and v <= c_hi_lim:
                    c_raw[n_cr] = round(v, 7); n_cr += 1
            for i in range(ntot):
                v = CHc[a_off + i] + pad
                if v >= c_lo_lim and v <= c_hi_lim:
                    c_raw[n_cr] = round(v, 7); n_cr += 1

            c_slice = c_raw[:n_cr]
            c_slice.sort()
            c_off = offC[t]; nc = 0
            for i in range(n_cr):
                v = c_slice[i]
                if nc == 0 or v != Cc[c_off + nc - 1]:
                    Cc[c_off + nc] = v
                    Fuc[c_off + nc] = _eval_fu_1_nb(v, Tu, W0, N, has_obb, ou0, ou1, alpha, hw, blo_u, bhi_u)
                    nc += 1
            offC[t + 1] = c_off + nc

            lo_s = vmin; hi_s = vmax - span
            n_tv = N * n_p
            tot_wv = 0.0
            for k in range(N):
                base = k * n_p
                for i in range(n_p):
                    ev_v_x[base + i] = Tv[base + i]
                    wi = W0[i]
                    ev_v_j[base + i] = 2.0 * wi
                    tot_wv += wi
            n_evv = n_tv
            if has_obb:
                ev_v_x[n_evv] = vb1 - span - hh - bhi_v; ev_v_j[n_evv] = alpha; n_evv += 1
                ev_v_x[n_evv] = vb0 + hh + blo_v; ev_v_j[n_evv] = alpha; n_evv += 1
            if n_evv > 0:
                ev_o = np.argsort(ev_v_x[:n_evv], kind="mergesort")
                sl_v = -tot_wv - (alpha if has_obb else 0.0)
                s_lo_o = hi_s; s_hi_o = hi_s; got_lo = False
                for i in range(n_evv):
                    ei = ev_o[i]
                    sl_v += ev_v_j[ei]
                    if not got_lo and sl_v >= -1e-12:
                        s_lo_o = ev_v_x[ei]; got_lo = True
                    if sl_v > 1e-12:
                        s_hi_o = ev_v_x[ei]; break
                if s_lo_o < lo_s: s_lo_o = lo_s
                elif s_lo_o > hi_s: s_lo_o = hi_s
                if s_hi_o < lo_s: s_hi_o = lo_s
                elif s_hi_o > hi_s: s_hi_o = hi_s
                if s_hi_o <= s_lo_o + 1e-11:
                    sstar = s_lo_o
                else:
                    sstar = s_lo_o
                    found_s = False
                    for i in range(n_tv):
                        v = Tv[i]
                        if v < lo_s: v = lo_s
                        elif v > hi_s: v = hi_s
                        if s_lo_o - 1e-11 <= v <= s_hi_o + 1e-11:
                            sstar = v; found_s = True; break
                    if not found_s:
                        if s_lo_o - 1e-11 <= lo_s <= s_hi_o + 1e-11:
                            sstar = lo_s
                        elif s_lo_o - 1e-11 <= hi_s <= s_hi_o + 1e-11:
                            sstar = hi_s
                        elif has_obb:
                            v1 = vb1 - span - hh - bhi_v
                            if v1 < lo_s: v1 = lo_s
                            elif v1 > hi_s: v1 = hi_s
                            v2 = vb0 + hh + blo_v
                            if v2 < lo_s: v2 = lo_s
                            elif v2 > hi_s: v2 = hi_s
                            if s_lo_o - 1e-11 <= v1 <= s_hi_o + 1e-11:
                                sstar = v1
                            elif s_lo_o - 1e-11 <= v2 <= s_hi_o + 1e-11:
                                sstar = v2
            else:
                sstar = lo_s
            fvmin = _eval_fk_1_nb(sstar, Tv, W0, N, n_p, has_obb, vb0, vb1, alpha, span, hh, blo_v, bhi_v)
            sstar_a[t] = sstar

            for i in range(nc):
                LB[total_c] = Fuc[c_off + i] + fvmin
                TT[total_c] = t; CI[total_c] = i
                total_c += 1

        cap = 32
        fv = np.empty(cap, dtype=np.float64)
        ft = np.empty(cap, dtype=np.int64)
        fc = np.empty(cap, dtype=np.float64)
        fk = np.empty(cap, dtype=np.float64)
        fp = np.empty((cap, N), dtype=np.float64)
        if total_c == 0:
            return 0, 0, fv, ft, fc, fp

        order = np.argsort(LB[:total_c], kind="mergesort")
        A_buf = np.empty(max_ntot, dtype=np.float64)
        B_buf = np.empty(max_ntot, dtype=np.float64)
        ha_buf = np.empty(n_body, dtype=np.float64)
        hb_buf = np.empty(n_body, dtype=np.float64)
        wcap = max_ntot if win_val > max_ntot else win_val
        max_rows = 4 + (4 * wcap + 4 if (N >= 2 and max_ntot > 0) else 2)
        row_pos = np.empty((max_rows, N), dtype=np.float64)
        row_val = np.empty(max_rows, dtype=np.float64)
        dec_buf = np.empty(N, dtype=np.float64)
        s_cands = np.empty(2 * wcap + 2, dtype=np.float64)
        e_cands = np.empty(2 * wcap + 2, dtype=np.float64)
        nf = 0
        kept = np.empty(keep, dtype=np.float64)
        nk = 0
        visits = 0
        for jj in range(total_c):
            j = order[jj]
            if nk >= keep:
                mx = kept[0]
                for q in range(1, nk):
                    if kept[q] > mx:
                        mx = kept[q]
                if LB[j] >= mx - 1e-9:
                    break
            if maxdec >= 0 and visits >= maxdec and nf > 0:
                break
            visits += 1
            t = np.int64(TT[j])
            ci = CI[j]
            c = Cc[offC[t] + ci]
            fu_val = Fuc[offC[t] + ci]
            a0 = offA[t]; a1 = offA[t + 1]; h0 = offH[t]; h1 = offH[t + 1]
            rcnt = _eval_c_rows_buf_nb(
                CLc[a0:a1], CHc[a0:a1], AAc[a0:a1], BBc[a0:a1], HLc[h0:h1], HHc[h0:h1], HAc[h0:h1], HBc[h0:h1],
                c, fu_val, geo_vmin[t], geo_vmax[t], N, geo_pitch[t], geo_hh[t], sstar_a[t], geo_span[t],
                win_val, row_both, T0m[t], W0, has_obb, vb0_a[t], vb1_a[t], alpha, geo_blo_v[t], geo_bhi_v[t], EPSv,
                A_buf, B_buf, ha_buf, hb_buf, row_pos, row_val, dec_buf, s_cands, e_cands,
            )
            nf_c0 = nf
            for r in range(rcnt):
                key = round(row_pos[r, 0], 6)
                dup = False
                for i in range(nf_c0, nf):
                    if fk[i] == key:
                        dup = True
                        break
                if dup:
                    continue
                if nf == cap:
                    cap2 = cap * 2
                    fv2 = np.empty(cap2, dtype=np.float64); ft2 = np.empty(cap2, dtype=np.int64)
                    fc2 = np.empty(cap2, dtype=np.float64); fk2 = np.empty(cap2, dtype=np.float64)
                    fp2 = np.empty((cap2, N), dtype=np.float64)
                    fv2[:nf] = fv[:nf]; ft2[:nf] = ft[:nf]; fc2[:nf] = fc[:nf]; fk2[:nf] = fk[:nf]; fp2[:nf] = fp[:nf]
                    fv = fv2; ft = ft2; fc = fc2; fk = fk2; fp = fp2
                    cap = cap2
                val = row_val[r]
                fv[nf] = val; ft[nf] = t; fc[nf] = c; fk[nf] = key
                for k in range(N):
                    fp[nf, k] = row_pos[r, k]
                nf += 1
                if nk < keep:
                    kept[nk] = val
                    nk += 1
                else:
                    im = 0
                    for q in range(1, nk):
                        if kept[q] > kept[im]:
                            im = q
                    if val < kept[im]:
                        kept[im] = val
        if nf > 1 and keep == 1:
            bi = 0
            bv = fv[0]
            for i in range(1, nf):
                if fv[i] < bv:
                    bv = fv[i]; bi = i
            if bi != 0:
                fv[0] = fv[bi]; ft[0] = ft[bi]; fc[0] = fc[bi]
                for k in range(N):
                    fp[0, k] = fp[bi, k]
            nf = 1
        return nf, visits, fv, ft, fc, fp

    # [E-622] 워밍업 (통합 커널 + objective 커널 각 1회)
    _b4 = np.array([True, False, False, False], dtype=np.bool_)
    _a4 = np.zeros(4, dtype=np.float64)
    _cmax4 = np.array([10.0, 10.0, 10.0, 10.0], dtype=np.float64)
    _o5 = np.zeros(5, dtype=np.int64)
    _z0 = np.zeros(0, dtype=np.float64)
    _i0 = np.zeros(0, dtype=np.int64)
    _p0 = np.zeros((0, 2), dtype=np.float64)
    _r0 = np.zeros((0, 4), dtype=np.float64)
    _pl1 = np.zeros(1, dtype=np.bool_)
    _po2 = np.array([0, 1], dtype=np.int64)
    _n1 = np.array([1], dtype=np.int64)
    _r1 = np.zeros((1, 4), dtype=np.float64)
    _p1 = np.zeros((1, 2), dtype=np.float64)
    _objective_nb(_i0, _i0, _z0, _po2, _p1, _p1, _pl1, _r1, 1, 1.0)
    _collect_ports_nb(_i0, _z0, _i0, _z0, _po2, _p1, _p1, _pl1, 1, 1)
    _candidates_nb(
        0, 1, _b4, _b4, _b4, _a4, _a4, np.ones(4, dtype=np.float64),
        _a4, _a4, _a4, _a4, _a4, _a4, _a4, _a4,
        _a4, _cmax4, _a4, _cmax4, _a4,
        _o5, _z0, _z0, _z0, _z0,
        _p0, _p0, _z0,
        _r1, _r1, _r1, _r1, _pl1, _po2, _n1,
        1, 0.0, 1.0, 1e-7, 3, True, 1, -1,
    )
    del _b4, _a4, _cmax4, _o5, _z0, _i0, _p0, _r0, _pl1, _po2, _n1, _r1, _p1



class Inserter:
    """다른 그룹이 고정된 상태에서 그룹 g 의 최선 (방향, 위치) 후보들을 찾는다 (분기한정)."""

    def __init__(self, inst, pad=PAD, row_win=3, row_both=False):
        self.I = inst
        self.pad = pad            # [12/01] 경계 여유 (원본 PAD=1e-5). 0 이면 장애물에 딱 맞닿는 자리도 후보
        self.row_win = row_win    # [12/01] 줄 시작점으로 시험할 근처 장애물 끝 개수 (원본 3). None = 범위 안 전부
        self.row_both = row_both  # [12/01] 장애물을 건너뛰는 줄(첫 설비가 구간 아래 끝에 맞닿음 등)도 시험 (원본 False)
        self.ndec = 0
        self.stat = {}
        self.stat_nb = [None] * inst.G
        self.geo_nb = [None] * inst.G
        self._ts_all = np.ones(4, dtype=np.bool_)
        self._empty_p = np.zeros((0, 2), dtype=np.float64)
        self._empty_w = np.zeros(0, dtype=np.float64)
        for g in range(inst.G):
            N = inst.N[g]
            s_cl, s_ch, s_a, s_b = [], [], [], []
            s_off = [0]
            gv = np.zeros(4, dtype=np.bool_); gvert = np.zeros(4, dtype=np.bool_)
            ghw = np.zeros(4); ghh = np.zeros(4); gpitch = np.zeros(4)
            gblou = np.zeros(4); gbhiu = np.zeros(4); gblov = np.zeros(4); gbhiv = np.zeros(4)
            gpinu = np.zeros(4); gpinv = np.zeros(4); gpoutu = np.zeros(4); gpoutv = np.zeros(4)
            gcmin = np.zeros(4); gcmax = np.zeros(4); gvmin = np.zeros(4); gvmax = np.zeros(4); gspan = np.zeros(4)
            for t in range(4):
                cl, ch, a, b = self._static(g, t)
                self.stat[g, t] = (cl, ch, a, b)
                s_cl.append(cl); s_ch.append(ch); s_a.append(a); s_b.append(b)
                s_off.append(s_off[-1] + len(cl))
                e = inst.geo[g][t]
                vert, hw, hh, pitch = e["vert"], e["hw"], e["hh"], e["pitch"]
                Ulen, Vlen = (inst.X, inst.Y) if vert else (inst.Y, inst.X)
                cmin, cmax = hw + e["blo_u"], Ulen - hw - e["bhi_u"]
                vmin, vmax = hh + e["blo_v"], Vlen - hh - e["bhi_v"]
                span = (N - 1) * pitch
                gvert[t] = vert; ghw[t] = hw; ghh[t] = hh; gpitch[t] = pitch
                gblou[t] = e["blo_u"]; gbhiu[t] = e["bhi_u"]; gblov[t] = e["blo_v"]; gbhiv[t] = e["bhi_v"]
                gpinu[t], gpinv[t] = e["pin_uv"]; gpoutu[t], gpoutv[t] = e["pout_uv"]
                gcmin[t] = cmin; gcmax[t] = cmax; gvmin[t] = vmin; gvmax[t] = vmax; gspan[t] = span
                gv[t] = not (cmin > cmax + EPS or vmin + span > vmax + EPS)
            self.stat_nb[g] = (
                np.array(s_off, dtype=np.int64),
                np.ascontiguousarray(np.concatenate(s_cl)),
                np.ascontiguousarray(np.concatenate(s_ch)),
                np.ascontiguousarray(np.concatenate(s_a)),
                np.ascontiguousarray(np.concatenate(s_b)),
            )
            self.geo_nb[g] = (
                gv, gvert, ghw, ghh, gpitch,
                gblou, gbhiu, gblov, gbhiv,
                gpinu, gpinv, gpoutu, gpoutv,
                gcmin, gcmax, gvmin, gvmax, gspan,
            )

    def _static(self, g, t):
        """기둥(본체만)·금지/높이 구역(버퍼 포함): c 가 (cl, ch) 안이면 줄 방향 (a, b) 가 금지."""
        I = self.I
        e = I.geo[g][t]
        vert, hw, hh = e["vert"], e["hw"], e["hh"]
        cu = I.uv(I.cols, vert)
        zu = I.uv(I.zones_by_g[g], vert)
        cl = np.concatenate([cu[:, 0] - hw, zu[:, 0] - hw - e["bhi_u"]])
        ch = np.concatenate([cu[:, 1] + hw, zu[:, 1] + hw + e["blo_u"]])
        a = np.concatenate([cu[:, 2] - hh - self.pad, zu[:, 2] - hh - e["bhi_v"] - self.pad])
        b = np.concatenate([cu[:, 3] + hh + self.pad, zu[:, 3] + hh + e["blo_v"] + self.pad])
        return cl, ch, a, b

    def candidates(self, lay, g, ghosts=None, ts=None, keep=1, maxdec=None, attract=None):
        I = self.I
        if HAVE_NUMBA and getattr(self, "nb_loop", True):
            N = I.N[g]
            G = I.G
            if not ghosts and not attract:
                Pin, Pout, W0 = _collect_ports_nb(
                    I.out_q[g], I.out_f[g], I.in_q[g], I.in_f[g],
                    I.port_off, lay.pin_all, lay.pout_all, lay.placed_arr, G, N,
                )
            else:
                # 상대 포트만 경량 수집 (장애물·obb 는 Numba 커널 내부에서 직접 필터링)
                in_list = []; in_w = []; n_in = 0
                for q, f in I.out_arcs[g]:
                    if q >= G:
                        p = I.dock_xy[q - G]
                    elif lay.t[q] >= 0:
                        p = lay.pin[q]
                    elif ghosts is not None and q in ghosts:
                        p = ghosts[q][0]
                    else:
                        continue
                    lp = p.shape[0]
                    in_list.append(p); in_w.append((lp, f / (N * lp))); n_in += lp
                if attract:
                    for ax_, ay_, aw_ in attract:
                        in_list.append((ax_, ay_)); in_w.append((1, aw_ / N)); n_in += 1
                out_list = []; out_w = []; n_out = 0
                for q, f in I.in_arcs[g]:
                    if q >= G:
                        p = I.dock_xy[q - G]
                    elif lay.t[q] >= 0:
                        p = lay.pout[q]
                    elif ghosts is not None and q in ghosts:
                        p = ghosts[q][1]
                    else:
                        continue
                    lp = p.shape[0]
                    out_list.append(p); out_w.append((lp, f / (N * lp))); n_out += lp
                if n_in > 0:
                    Pin = np.empty((n_in, 2), dtype=np.float64)
                    off = 0
                    for item in in_list:
                        if isinstance(item, tuple):
                            Pin[off, 0] = item[0]; Pin[off, 1] = item[1]; off += 1
                        else:
                            lp = item.shape[0]; Pin[off:off + lp] = item; off += lp
                else:
                    Pin = self._empty_p
                if n_out > 0:
                    Pout = np.empty((n_out, 2), dtype=np.float64)
                    off = 0
                    for item in out_list:
                        lp = item.shape[0]; Pout[off:off + lp] = item; off += lp
                else:
                    Pout = self._empty_p
                n_tot_p = n_in + n_out
                if n_tot_p > 0:
                    W0 = np.empty(n_tot_p, dtype=np.float64)
                    off = 0
                    for lp, wv in in_w:
                        W0[off:off + lp] = wv; off += lp
                    for lp, wv in out_w:
                        W0[off:off + lp] = wv; off += lp
                else:
                    W0 = self._empty_w
            if ts is None:
                ts_mask = self._ts_all
            else:
                ts_mask = np.zeros(4, dtype=np.bool_)
                for _t in ts:
                    ts_mask[_t] = True
            win_val = 1000000 if self.row_win is None else int(self.row_win)
            nf, visits, fv, ft, fc, fp = _candidates_nb(
                g, G, ts_mask, *self.geo_nb[g], *self.stat_nb[g],
                Pin, Pout, W0,
                lay.body_all, lay.mb_all, lay.env_all, lay.bb_all, lay.placed_arr, I.port_off, I.N_arr,
                N, float(self.pad), float(I.alpha), float(EPS),
                win_val, bool(self.row_both), int(keep), -1 if maxdec is None else int(maxdec),
            )
            self.ndec += visits
            if nf == 0:
                return []
            if nf == 1:
                return [(float(fv[0]), int(ft[0]), float(fc[0]), fp[0].tolist())]
            idx = np.argsort(fv[:nf], kind="stable")[:keep]
            return [(float(fv[i]), int(ft[i]), float(fc[i]), fp[i].tolist()) for i in idx]
        others = [q for q in range(I.G) if q != g and lay.t[q] >= 0]
        N = I.N[g]
        # ---- 상대 포트: 배치된 그룹 / 유령(파괴 직전 위치) / 도크 ----
        Pin, Win, Pout, Wout = [], [], [], []
        for q, f in I.out_arcs[g]:
            p = lay.ports(q, "in")
            if p is None and ghosts is not None and q in ghosts:
                p = ghosts[q][0]
            if p is not None:
                Pin.append(p); Win.append(np.full(len(p), f / (N * len(p))))
        for q, f in I.in_arcs[g]:
            p = lay.ports(q, "out")
            if p is None and ghosts is not None and q in ghosts:
                p = ghosts[q][1]
            if p is not None:
                Pout.append(p); Wout.append(np.full(len(p), f / (N * len(p))))
        if attract:                               # 교환 이동용 가상 상대: 목표 지점으로 끌어당김
            for ax_, ay_, aw_ in attract:
                Pin.append(np.array([[ax_, ay_]])); Win.append(np.array([aw_ / N]))
        Pin = np.concatenate(Pin) if Pin else np.zeros((0, 2)); Win = np.concatenate(Win) if Win else np.zeros(0)
        Pout = np.concatenate(Pout) if Pout else np.zeros((0, 2)); Wout = np.concatenate(Wout) if Wout else np.zeros(0)
        if others:
            body = np.concatenate([lay.body[q] for q in others])
            mb = np.concatenate([lay.mb[q] for q in others])
            envs = np.array([lay.env[q] for q in others if I.N[q] >= 2]).reshape(-1, 4)
            bbs = np.array([lay.bb[q] for q in others])
            obb = (bbs[:, 0].min(), bbs[:, 1].max(), bbs[:, 2].min(), bbs[:, 3].max())
        else:
            body = np.zeros((0, 4)); mb = np.zeros((0, 4)); envs = np.zeros((0, 4)); obb = None
        alpha = I.alpha
        W0 = np.ascontiguousarray(np.concatenate([Win, Wout]))
        ts = range(4) if ts is None else ts
        LBs, TT, CI = [], [], []
        per_t = {}
        for t in ts:
            e = I.geo[g][t]
            vert, hw, hh, pitch = e["vert"], e["hw"], e["hh"], e["pitch"]
            ui, vi = (0, 1) if vert else (1, 0)
            Ulen, Vlen = (I.X, I.Y) if vert else (I.Y, I.X)
            cmin, cmax = hw + e["blo_u"], Ulen - hw - e["bhi_u"]
            vmin, vmax = hh + e["blo_v"], Vlen - hh - e["bhi_v"]
            span = (N - 1) * pitch
            if cmin > cmax + EPS or vmin + span > vmax + EPS:
                continue
            # ---- 장애물 표: c 가 (CL, CH) 안이면 줄 방향 (AA, BB) 금지 ----
            scl, sch, sa, sb = self.stat[g, t]
            bu = I.uv(body, vert)
            if vert:
                mblo_u, mbhi_u, mblo_v, mbhi_v = mb[:, 0], mb[:, 1], mb[:, 2], mb[:, 3]
            else:
                mblo_u, mbhi_u, mblo_v, mbhi_v = mb[:, 2], mb[:, 3], mb[:, 0], mb[:, 1]
            eu = I.uv(envs, vert)
            CL = np.concatenate([scl, bu[:, 0] - hw - np.maximum(e["bhi_u"], mblo_u), eu[:, 0] - hw])
            CH = np.concatenate([sch, bu[:, 1] + hw + np.maximum(e["blo_u"], mbhi_u), eu[:, 1] + hw])
            AA = np.concatenate([sa, bu[:, 2] - hh - np.maximum(e["bhi_v"], mblo_v) - self.pad, eu[:, 2] - hh - self.pad])
            BB = np.concatenate([sb, bu[:, 3] + hh + np.maximum(e["blo_v"], mbhi_v) + self.pad, eu[:, 3] + hh + self.pad])
            so = np.argsort(AA, kind="stable")
            CL, CH, AA, BB = CL[so], CH[so], AA[so], BB[so]
            HL, HH, HA, HB = bu[:, 0] - hw, bu[:, 1] + hw, bu[:, 2], bu[:, 3]   # 끼어들기: 건너뛸 수 없는 본체
            # ---- 분리 가능한 1차원 비용 ----
            pin_u, pin_v = e["pin_uv"]; pout_u, pout_v = e["pout_uv"]
            Tu = np.concatenate([Pin[:, ui] - pout_u, Pout[:, ui] - pin_u])
            T0 = np.concatenate([Pin[:, vi] - pout_v, Pout[:, vi] - pin_v])
            ks = np.arange(N) * pitch
            Tv = (T0[None, :] - ks[:, None]).ravel()
            Wv = np.tile(W0, N)
            # c 후보: 장애물 경계에 맞닿는 점들 + Fu 의 전역 최소점 c* 하나
            #  (두 경계 사이 칸에서는 금지 구간이 같고 Fu 가 볼록 → 칸 안 최선은 c* 이거나 칸 끝점)
            if obb is not None:
                ou0, ou1, ov0, ov1 = (obb[0], obb[1], obb[2], obb[3]) if vert else (obb[2], obb[3], obb[0], obb[1])
                vb = (ov0, ov1)
            else:
                vb = None
            def fu(cs):
                f = (np.abs(cs[:, None] - Tu[None, :]) @ (W0 * N)) if len(Tu) else np.zeros(len(cs))
                if vb is not None:
                    return f + alpha * (np.maximum(ou1, cs + hw + e["bhi_u"]) - np.minimum(ou0, cs - hw - e["blo_u"]))
                return f + alpha * (2 * hw + e["blo_u"] + e["bhi_u"])
            ck = [Tu, [cmin, cmax]]
            if vb is not None:
                ck.append([ou1 - hw - e["bhi_u"], ou0 + hw + e["blo_u"]])
            ck = np.clip(np.concatenate(ck), cmin, cmax)
            cstar = float(ck[int(np.argmin(fu(ck)))])
            C = np.concatenate([[cstar, cmin, cmax], CL - self.pad, CH + self.pad])
            C = C[(C >= cmin - EPS) & (C <= cmax + EPS)]
            C = np.unique(np.round(C, 7))
            Fu = fu(C)
            lo_s, hi_s = vmin, vmax - span
            kk = [Tv, [lo_s, hi_s]]
            if vb:
                kk.append([vb[1] - span - hh - e["bhi_v"], vb[0] + hh + e["blo_v"]])
            kinks = np.clip(np.concatenate(kk), lo_s, hi_s)
            fk = (np.abs(kinks[:, None] - Tv[None, :]) @ Wv) if len(Tv) else np.zeros(len(kinks))
            fk = fk + self._bbv(kinks, kinks + span, vb, e)
            jm = int(np.argmin(fk))
            sstar, fvmin = float(kinks[jm]), float(fk[jm])
            per_t[t] = (
                e, C, Fu,
                np.ascontiguousarray(CL), np.ascontiguousarray(CH),
                np.ascontiguousarray(AA), np.ascontiguousarray(BB),
                np.ascontiguousarray(HL), np.ascontiguousarray(HH),
                np.ascontiguousarray(HA), np.ascontiguousarray(HB),
                vmin, vmax, span, sstar, np.ascontiguousarray(T0), vb,
            )
            LBs.append(Fu + fvmin)
            TT.append(np.full(len(C), t, np.int8))
            CI.append(np.arange(len(C)))
        if not LBs:
            return []
        LB = np.concatenate(LBs); TT = np.concatenate(TT); CI = np.concatenate(CI)
        order = np.argsort(LB, kind="stable")
        found = []
        heap = []                       # keep 개의 최선 값 (최대 힙)
        seen = set()
        visits = 0
        for j in order.tolist():
            if len(heap) >= keep and LB[j] >= -heap[0] - 1e-9:
                break                   # 하한이 현재 keep 번째 값 이상 → 남은 후보 모두 가지치기
            if maxdec is not None and visits >= maxdec and found:
                break
            visits += 1
            t = int(TT[j])
            e, C, Fu, CL, CH, AA, BB, HL, HH, HA, HB, vmin, vmax, span, sstar, T0, vb = per_t[t]
            ci = CI[j]
            c = float(C[ci])
            if HAVE_NUMBA:
                has_vb = vb is not None
                vb0 = float(vb[0]) if has_vb else 0.0
                vb1 = float(vb[1]) if has_vb else 0.0
                win_val = 1000000 if self.row_win is None else int(self.row_win)
                vals_arr, pos_arr = _eval_c_rows_nb(
                    CL, CH, AA, BB, HL, HH, HA, HB,
                    c, float(Fu[ci]), vmin, vmax, N, e["pitch"], e["hh"], sstar, span,
                    win_val, bool(self.row_both), T0, W0, has_vb, vb0, vb1, alpha, e["blo_v"], e["bhi_v"], EPS,
                )
                for r_i in range(len(vals_arr)):
                    k2 = (t, c, round(float(pos_arr[r_i, 0]), 6))
                    if k2 in seen:
                        continue
                    seen.add(k2)
                    val = float(vals_arr[r_i])
                    found.append((val, t, c, pos_arr[r_i].tolist()))
                    if len(heap) < keep:
                        heapq.heappush(heap, -val)
                    elif val < -heap[0]:
                        heapq.heapreplace(heap, -val)
            else:
                m = (CL < c - EPS) & (CH > c + EPS)
                A, B = _merge_sorted(AA[m], BB[m])
                hm = (HL < c - EPS) & (HH > c + EPS)
                hard = list(zip(HA[hm].tolist(), HB[hm].tolist())) if hm.any() else []
                for pos in self._rows(A, B, hard, vmin, vmax, N, e["pitch"], e["hh"], sstar, span, self.row_win, self.row_both):
                    k2 = (t, c, round(pos[0], 6))
                    if k2 in seen:
                        continue
                    seen.add(k2)
                    pa = np.asarray(pos)
                    val = float(Fu[ci]) + (float((np.abs(pa[:, None] - T0[None, :]) @ W0).sum()) if len(T0) else 0.0) \
                        + self._bbv1(pos[0], pos[-1], vb, e)
                    found.append((val, t, c, pos))
                    if len(heap) < keep:
                        heapq.heappush(heap, -val)
                    elif val < -heap[0]:
                        heapq.heapreplace(heap, -val)
        self.ndec += visits
        found.sort(key=lambda z: z[0])
        return found[:keep]

    def _bbv(self, s_first, s_last, vb, e):
        hh = e["hh"]
        if vb is None:
            return self.I.alpha * (s_last - s_first + 2 * hh + e["blo_v"] + e["bhi_v"])
        return self.I.alpha * (np.maximum(vb[1], s_last + hh + e["bhi_v"]) - np.minimum(vb[0], s_first - hh - e["blo_v"]))

    def _bbv1(self, s0, s1, vb, e):
        hh = e["hh"]
        if vb is None:
            return self.I.alpha * (s1 - s0 + 2 * hh + e["blo_v"] + e["bhi_v"])
        hi = s1 + hh + e["bhi_v"]; lo = s0 - hh - e["blo_v"]
        return self.I.alpha * ((vb[1] if vb[1] > hi else hi) - (vb[0] if vb[0] < lo else lo))

    @staticmethod
    def _rows(A, B, hard, vmin, vmax, n, pitch, hh, sstar, span, win=3, both=False):
        """한 (t, c) 에서 시험할 줄: 균일 간격 줄 중 s* 에 가장 가까운 실행가능 시작점(위/아래),
        s* 에서 밀어 올린 줄/밀어 내린 줄, 근처 장애물에 맞붙인 줄(기둥 때문에 간격이 벌어진 줄).
        [12/01] win = 시작점(끝점)으로 시험할 근처 장애물 끝 개수 (원본 3). None 이면 창 안의 전부."""
        W = 10 ** 9 if win is None else win
        rows = []
        lo, hi = vmin, vmax - span
        s0 = min(max(sstar, lo), hi)
        for up in (True, False):                     # 균일 간격 줄: s* 에서 위/아래로 가장 가까운 실행가능 시작점
            s = s0
            for _ in range(200):
                moved = False
                for k in range(n):
                    v = s + k * pitch
                    i = bisect.bisect_left(A, v - EPS) - 1
                    if i >= 0 and B[i] > v + EPS:
                        s = (B[i] - k * pitch) if up else (A[i] - k * pitch)
                        moved = True
                        break
                if not moved and hard:
                    for h0, h1 in hard:
                        if h0 < s + span + hh - EPS and h1 > s - hh + EPS:
                            s = (h1 + hh) if up else (h0 - span - hh)
                            moved = True
                            break
                if not moved or s > hi + EPS or s < lo - EPS:
                    break
            if not moved and lo - EPS <= s <= hi + EPS:
                rows.append([s + k * pitch for k in range(n)])
        if n >= 2 and A:
            starts = {s0}
            k0 = bisect.bisect_left(B, s0 - span - pitch)
            for k in range(k0, min(len(B), k0 + W)):
                if B[k] <= s0 + pitch:
                    starts.add(B[k])
            if both:   # [12/01] 첫 설비가 금지 구간 아래 끝(A)에 맞닿고 나머지가 구간을 건너뛰는 줄
                for a in A[bisect.bisect_left(A, s0 - span - pitch):bisect.bisect_right(A, s0 + pitch)][:W]:
                    starts.add(a)
            for s in starts:
                r = _decode(A, B, hard, vmin, vmax, n, pitch, hh, s)
                if r is not None:
                    rows.append(r)
            ends = {s0 + span}
            k1 = bisect.bisect_right(A, s0 + 2 * span + pitch)
            for k in range(max(0, k1 - W), k1):
                if A[k] >= s0 + span - pitch:
                    ends.add(A[k])
            if both:   # [12/01] 마지막 설비가 금지 구간 위 끝(B)에 맞닿고 나머지가 구간 아래로 건너뛰는 줄
                for b in B[bisect.bisect_left(B, s0 + span - pitch):bisect.bisect_right(B, s0 + 2 * span + pitch)][-W:]:
                    ends.add(b)
            for s in ends:
                r = _decode_down(A, B, hard, vmin, vmax, n, pitch, hh, s)
                if r is not None:
                    rows.append(r)
        elif not rows:
            r = _decode(A, B, hard, vmin, vmax, n, pitch, hh, s0)
            if r is not None:
                rows.append(r)
            r = _decode_down(A, B, hard, vmin, vmax, n, pitch, hh, s0 + span)
            if r is not None:
                rows.append(r)
        return rows


# =====================================================================
# 4. 메타휴리스틱
# =====================================================================
# [12/12 비례 기준] 물동량·공장 크기에 묶인 고정값을 데이터에 비례시키기 위한 기준점 = 교수님 15그룹 데이터의 값.
#   이 데이터에서는 비율이 정확히 1 이라 동작이 이전과 같고, 물동량·공장 크기가 다른 데이터에서만 같이 늘고 준다.
#   (특정 데이터의 배치를 외우는 것이 아니라 단위를 맞추는 기준값이다)
REF_FLOW_TOTAL = 703.0           # 총 물동량
REF_FLOWDEG_MEAN = 1178.0 / 15   # 그룹당 물동량(flowdeg) 평균
REF_SHORT_SIDE = 140.0           # 공장 짧은 변 min(X, Y)

DEFAULT_CFG = dict(kmax=None, reset=350, T0=0.01, ghost=1.0, segment=True, descent_p=0.7, lp=True,
                   cons_frac=0.05, tau=True, swap=True, chains=2, kick=0.35, blink=0.02,   # [E-623/E-624 K3] 두 체인 kick 0.35·blink 0.02·reset 350 (5배 속도판에 맞춘 스케일)
                   pad=0.0, row_win=3, row_both=True,   # [E159 기준값] kick·blink·pad·row_win·row_both
                   workers=1,                           # 교수님 피드백 반영: 병렬 없이 순수 단일 프로세스 실행
                   ensemble=True, diff_order=False, hs_init=None,
                   beam=1, beam_m=3, beam_p=1.0, beam_kmax=99, beam_score="exact",   # [빔 복구] beam=1 이면 원본과 같음
                   dq=False, dq_r=25.0,                                               # [Dirty-Queue 국소탐색] False 면 원본과 같음
                   )


def _harmonic_spectral_targets(inst, flip_orth=False, orth_scale=0.22, alpha_adapt=False):
    """Tutte Harmonic 2D Embedding + PCA 직교 Fiedler 2층 분산 + 물리 반경 Soft Repulsion (< 2ms).
    어떤 도크 배치(LR, L자, U자, 다중 도크)와 규모에서도 하드코딩 없이 100% 일반화 동작한다.
    """
    G = inst.G
    if G <= 1:
        return [(inst.X * 0.5, inst.Y * 0.5)] * G
    D = len(inst.docks)
    dock_xy = np.array([[float(inst.dock_xy[k][0, 0]), float(inst.dock_xy[k][0, 1])] for k in range(D)], float)
    center = np.array([inst.X * 0.5, inst.Y * 0.5], float)

    W_gg = inst.rel.copy()
    W_gd = np.zeros((G, D), float)
    for a, b, f in inst.arcs:
        if a < G and b >= G:
            W_gd[a, b - G] += f
        elif b < G and a >= G:
            W_gd[b, a - G] += f

    compress = 1.0
    eps = 1e-3
    if alpha_adapt:
        avg_deg = float(np.mean(inst.flowdeg)) if G > 0 else 1.0
        alpha_ratio = inst.alpha / max(1.0, avg_deg)
        compress = 1.0 / (1.0 + 3.5 * max(0.0, alpha_ratio - 0.06))
        if alpha_ratio > 0.1:
            eps += 0.08 * inst.alpha

    deg_tot = W_gg.sum(axis=1) + W_gd.sum(axis=1)
    L_gg = np.diag(deg_tot + eps) - W_gg
    rhs = (W_gd @ dock_xy if D > 0 else np.zeros((G, 2))) + eps * center[None, :]
    xy = np.linalg.solve(L_gg, rhs)

    xy_c = xy - xy.mean(axis=0, keepdims=True)
    if np.linalg.norm(xy_c) > 1e-6:
        _, _, vt = np.linalg.svd(xy_c, full_matrices=False)
        u1 = vt[0]
        u2 = np.array([-u1[1], u1[0]])
    else:
        u1, u2 = np.array([1.0, 0.0]), np.array([0.0, 1.0])

    deg_g = W_gg.sum(axis=1)
    inv_sqrt = np.where(deg_g > 1e-9, 1.0 / np.sqrt(np.maximum(deg_g, 1e-9)), 0.0)
    L_norm = np.eye(G) - (inv_sqrt[:, None] * W_gg * inv_sqrt[None, :])
    _, eigvecs = np.linalg.eigh(L_norm)
    fiedler = eigvecs[:, 1] if G >= 2 else np.zeros(G)
    if flip_orth:
        fiedler = -fiedler
    f_rank = 2.0 * (np.argsort(np.argsort(fiedler)) / float(G - 1)) - 1.0
    span = min(inst.X, inst.Y) * orth_scale * compress
    xy = xy + (f_rank * span)[:, None] * u2[None, :]

    radii = np.array([
        math.sqrt(inst.N[g] * inst.geo[g][0]["w"] * inst.geo[g][0]["h"]) * (0.85 * compress + 0.15 * 0.5)
        for g in range(G)
    ], float)
    pad_gap = 4.0 * compress
    margin_x = min(15.0, inst.X * 0.1)
    margin_y = min(15.0, inst.Y * 0.1)
    for _ in range(25):
        disp = np.zeros_like(xy)
        for i in range(G):
            for j in range(i + 1, G):
                diff = xy[i] - xy[j]
                dist = math.hypot(diff[0], diff[1])
                min_d = radii[i] + radii[j] + pad_gap
                if dist < min_d:
                    if dist < 1e-6:
                        angle = (i * 2.39996 + j) % (2 * math.pi)
                        ux, uy = math.cos(angle), math.sin(angle)
                    else:
                        ux, uy = diff[0] / dist, diff[1] / dist
                    push = 0.35 * (min_d - dist)
                    disp[i, 0] += ux * push; disp[i, 1] += uy * push
                    disp[j, 0] -= ux * push; disp[j, 1] -= uy * push
        xy = xy + disp
        xy[:, 0] = np.clip(xy[:, 0], margin_x, inst.X - margin_x)
        xy[:, 1] = np.clip(xy[:, 1], margin_y, inst.Y - margin_y)
    return [(float(xy[g, 0]), float(xy[g, 1])) for g in range(G)]


class Solver:
    def __init__(self, inst, deadline, seed=0, log=True, cfg=None):
        self.cfg = dict(DEFAULT_CFG)
        if cfg:
            self.cfg.update(cfg)
        self.I = inst
        self.deadline = deadline
        self.rng = random.Random(seed)
        np.random.seed(seed % (2 ** 32))
        self.ins = Inserter(inst, pad=self.cfg["pad"], row_win=self.cfg["row_win"], row_both=self.cfg["row_both"])
        self.log = log
        G = inst.G
        self.tau = np.ones((G, 4))            # 페로몬: 그룹 g 를 방향 t 로 두는 것의 학습된 매력도
        self.flow_scale = sum(f for _, _, f in inst.arcs) / REF_FLOW_TOTAL        # [12/12] 물동량 비율 (15그룹 = 1)
        self.flowdeg_scale = (sum(inst.flowdeg[:G]) / G) / REF_FLOWDEG_MEAN
        self.diff_score = [
            inst.N[g] * inst.geo[g][0]["w"] * inst.geo[g][0]["h"] * (1.0 + 0.4 * len(inst.zones_by_g[g]))
            for g in range(G)
        ]
        self.best = None
        self.best_val = math.inf
        self.hist = []                        # (누적 LNS 반복, 경과 초, 현재 목적값, 위반량 0, 지금까지 최선) — 실험 수렴 기록
        self.t_start = time.perf_counter()
        self.it_total = 0
        self.gbest = math.inf                 # 끝난 체인까지 포함한 최선 (기록용)
        self.n_beam = 0                       # [빔 복구] 사용 횟수 (기록용)

    def _rec(self, cur_val):
        self.hist.append((self.it_total, time.perf_counter() - self.t_start, cur_val, 0.0,
                          min(self.gbest, self.best_val)))

    def time_left(self):
        return self.deadline - time.perf_counter()

    def say(self, *a):
        if self.log:
            print(f"[{time.perf_counter() - T0:6.2f}s]", *a, flush=True)

    # ---- 그룹 하나를 최선(또는 확률적) 위치로 넣기 ----
    def place(self, lay, g, ghosts=None, greedy=True, temp_rank=0.0, use_tau=False, attract=None, blink=0.0):
        cands = self.ins.candidates(lay, g, ghosts, keep=6 if not greedy else (2 if blink > 0 else 1),
                                    maxdec=600 if lay_count(lay) > 0 else 200, attract=attract)
        if not cands:
            cands = self.ins.candidates(lay, g, ghosts, keep=1, maxdec=6000)
            if not cands:
                return False
        if greedy and blink > 0 and len(cands) > 1 and self.rng.random() < blink:
            v, t, c, pos = cands[1]                      # blink: 최선 위치를 건너뛰고 차선
        elif greedy or len(cands) == 1:
            v, t, c, pos = cands[0]
        else:
            vals = np.array([z[0] for z in cands])
            eta = np.exp(-(vals - vals.min()) / max(1e-9, temp_rank))   # 휴리스틱 매력도
            if use_tau:
                eta = eta * np.array([self.tau[g, z[1]] for z in cands])  # 페로몬 가중
            pr = eta / eta.sum()
            k = int(np.searchsorted(np.cumsum(pr), self.rng.random()))
            v, t, c, pos = cands[min(k, len(cands) - 1)]
        lay.set(g, t, c, pos)
        return True

    def construct(self, order, greedy=True, temp_rank=0.0, use_tau=False):
        lay = Layout(self.I)
        for g in order:
            if not self.place(lay, g, None, greedy, temp_rank, use_tau):
                return None
        return lay

    # ---- 국소탐색: 그룹을 하나씩 빼서 최선 위치로 다시 넣기 ----
    def descent(self, lay, groups=None, max_pass=50):
        if self.cfg.get("dq"):
            return self.descent_dq(lay, groups, max_pass)
        I = self.I
        cur = lay.total()
        for _ in range(max_pass):
            improved = False
            order = list(range(I.G)) if groups is None else list(groups)
            self.rng.shuffle(order)
            for g in order:
                if self.time_left() < 0.3:
                    return lay, cur
                saved = lay.save_g(g)
                lay.remove(g)
                cands = self.ins.candidates(lay, g, keep=1)
                if cands:
                    _, ct, cc, cpos = cands[0]
                    if not (ct == saved[0] and abs(cc - saved[1]) < 1e-12
                            and all(abs(a - b) < 1e-12 for a, b in zip(cpos, saved[2]))):
                        lay.set(g, ct, cc, cpos)
                        new = lay.total()
                        if new < cur - 1e-9:
                            cur = new
                            improved = True
                            continue
                lay.restore_g(g, saved)
            if not improved:
                break
        return lay, cur

    # ---- [Dirty-Queue 국소탐색] 바뀐 그룹의 이웃만 다시 검사 (Gemini 제안 검증용) ----
    def descent_dq(self, lay, groups=None, max_pass=50):
        """원본 descent 는 개선이 없는 바퀴를 한 번 더 전수 검사해야 멈춘다.
        여기서는 큐에 든 그룹만 재삽입하고, 그룹이 실제로 옮겨지면 그 그룹의
        물동량 이웃과 공간 이웃(버퍼 외접 사각형 L1 간격 <= dq_r * 공장 크기 비례)만 큐에 다시 넣는다.
        재삽입 횟수 상한 = max_pass * 처음 큐 길이 (원본의 바퀴 수 상한과 같은 규모)."""
        I = self.I
        cur = lay.total()
        init = list(range(I.G)) if groups is None else list(groups)
        self.rng.shuffle(init)
        queue = list(init)
        inq = set(queue)
        cap = max_pass * max(1, len(init))
        R = self.cfg.get("dq_r", 25.0) * min(I.X, I.Y) / REF_SHORT_SIDE
        pops = 0
        while queue and pops < cap:
            if self.time_left() < 0.3:
                break
            g = queue.pop(0)
            inq.discard(g)
            pops += 1
            saved = lay.save_g(g)
            lay.remove(g)
            cands = self.ins.candidates(lay, g, keep=1)
            moved = False
            if cands:
                _, ct, cc, cpos = cands[0]
                if not (ct == saved[0] and abs(cc - saved[1]) < 1e-12
                        and all(abs(a - b) < 1e-12 for a, b in zip(cpos, saved[2]))):
                    lay.set(g, ct, cc, cpos)
                    new = lay.total()
                    if new < cur - 1e-9:
                        cur = new
                        moved = True
            if not moved:
                lay.restore_g(g, saved)
                continue
            bg = lay.bb[g]
            for q in range(I.G):
                if q == g or q in inq:
                    continue
                bq = lay.bb[q]
                gap = max(0.0, bq[0] - bg[1], bg[0] - bq[1]) + max(0.0, bq[2] - bg[3], bg[2] - bq[3])
                if I.rel[g, q] > 0 or gap <= R:
                    queue.append(q)
                    inq.add(q)
        return lay, cur

    # ---- 파괴 연산자 ----
    def destroy_set(self, lay, k, op):
        I, rng = self.I, self.rng
        G = I.G
        if op == 0:                                   # 무작위
            return rng.sample(range(G), k)
        seed = rng.randrange(G)
        if op == 1:                                   # 물동량으로 연결된 그룹
            w = I.rel[seed].copy() + 1e-3
            w[seed] = 0
            S = [seed]
            while len(S) < k:
                ww = w.copy(); ww[S] = 0
                for s in S[1:]:
                    ww += 0.5 * I.rel[s]
                ww[S] = 0
                if ww.sum() <= 0:
                    break
                S.append(int(np.searchsorted(np.cumsum(ww / ww.sum()), rng.random())))
            return S
        if op == 2:                                   # 공간적으로 가까운 그룹
            cen = np.array([[(lay.bb[g][0] + lay.bb[g][1]) / 2, (lay.bb[g][2] + lay.bb[g][3]) / 2] for g in range(G)])
            dd = np.abs(cen - cen[seed]).sum(1)
            return [int(x) for x in np.argsort(dd)[:k]]
        if op == 4:                                   # 공간 창(window) 안의 그룹 전부
            cen = np.array([[(lay.bb[g][0] + lay.bb[g][1]) / 2, (lay.bb[g][2] + lay.bb[g][3]) / 2] for g in range(G)])
            ax = rng.randrange(2)
            o = np.argsort(cen[:, ax])
            st = rng.randrange(0, max(1, G - k + 1))
            return [int(x) for x in o[st:st + k]]
        # op == 3: 비용 기여가 큰 그룹 (무작위성 포함)
        contrib = np.zeros(G)
        for a, b, f in I.arcs:
            po, pi = lay.ports(a, "out"), lay.ports(b, "in")
            v = f * np.abs(po[:, None, :] - pi[None, :, :]).sum() / (len(po) * len(pi))
            if a < G: contrib[a] += v
            if b < G: contrib[b] += v
        w = contrib ** 2 + 1e-9
        S = []
        while len(S) < k:
            ww = w.copy(); ww[S] = 0
            S.append(int(np.searchsorted(np.cumsum(ww / ww.sum()), rng.random())))
        return S

    def run(self):
        """시간을 독립 체인 여러 개로 나눠 돌리고 가장 좋은 해를 LP 로 마무리한다.
        단일 프로세스(workers=1)에서도 체인별로 E-501 전략(Harmonic-Spectral 2D, diff_order, kick/blink)을
        순차 포트폴리오로 분담해 다중 골짜기 탐색과 일반화 성능을 확보한다."""
        I, cfg = self.I, self.cfg
        R = max(1, int(cfg["chains"]))
        final = self.deadline
        best, best_val = None, math.inf
        base_cfg = dict(cfg)
        single_port = bool(base_cfg.get("ensemble", True)) and int(base_cfg.get("workers", 1)) == 1
        chain_bests = []
        for r in range(R):
            self._chain_idx = r
            if single_port:
                c = dict(base_cfg)
                if r == 0:
                    c["hs_init"] = {"flip": False, "scale": 0.22, "strength": 0.35, "alpha_adapt": False, "mix_greedy": True}
                    c["diff_order"] = True
                else:
                    c["hs_init"] = {"flip": True, "scale": 0.28, "strength": 0.55, "alpha_adapt": (r >= 2), "mix_greedy": False}
                    c["diff_order"] = True
                    c["kick"] = base_cfg["kick"] if base_cfg["kick"] > 0 else 0.22     # [E-623 K3] 체인 1 도 기본값(0.35) 을 따름
                    c["blink"] = base_cfg["blink"] if base_cfg["blink"] > 0 else 0.02
                self.cfg = c
            self.deadline = time.perf_counter() + (final - time.perf_counter()) / (R - r)
            self._reserve = 1.0 if r == R - 1 else 0.05
            self.best, self.best_val = None, math.inf
            self.tau = np.ones((I.G, 4))
            try:
                b, v = self._chain()
            except Exception:
                if self.best is None:
                    continue
                b, v = self.best, self.best_val
            self.say(f"체인 {r + 1}/{R}: {v:.2f}")
            chain_bests.append((v, b))
            if v < best_val:
                best, best_val = b, v
            self.gbest = min(self.gbest, v)
        self.cfg = base_cfg
        self.deadline = final
        self.best, self.best_val = best, best_val
        # ---------- 3단계: 양쪽 체인 엘리트 LP 마무리 + 독립 검증 선택 (scipy 가 있을 때) ----------
        if cfg["lp"] and HAVE_SCIPY and chain_bests:
            chain_bests.sort(key=lambda z: z[0])
            for idx, (_, cand) in enumerate(chain_bests):
                rem = self.deadline + 0.5 - time.perf_counter()
                if idx > 0 and rem < 0.25:
                    break
                try:
                    pol = lp_polish(I, cand, lambda: self.deadline + 0.5 - time.perf_counter())
                    pv = pol.total()
                    if pv < self.best_val - 1e-9 and not check_rows(I, layout_rows(I, pol, digits=4)):   # [12/12] 4자리로 저장한 뒤에도 위반 0 인 LP 결과만 채택
                        self.say(f"LP 마무리(체인후보 {idx + 1}) {self.best_val:.2f} → {pv:.2f}")
                        self.best, self.best_val = pol, pv
                except Exception:
                    pass
        return self.best, self.best_val

    def _chain(self):
        I, rng = self.I, self.rng
        cfg = self.cfg
        G = I.G
        # ---------- 1단계: 다중 시작 탐욕 구성 (또는 Harmonic-Spectral 2D 거시 위상) ----------
        base = sorted(range(G), key=lambda g: -I.flowdeg[g])
        hs_cfg = cfg.get("hs_init")
        hs_targets = None
        if hs_cfg and G >= 4:
            hs_targets = _harmonic_spectral_targets(
                I,
                flip_orth=bool(hs_cfg.get("flip", False)),
                orth_scale=float(hs_cfg.get("scale", 0.22)),
                alpha_adapt=bool(hs_cfg.get("alpha_adapt", False)),
            )
            hs_strength = float(hs_cfg.get("strength", 0.35))
        budget_construct = time.perf_counter() + max(1.0, cfg["cons_frac"] * self.time_left())
        tries = 0
        while (tries < 2 or time.perf_counter() < budget_construct) and self.time_left() > 1.0:
            if tries == 0:
                order = base
            else:
                order = base[:]
                for i in range(G):                      # 흐름 큰 순서를 약하게 흔들기
                    j = min(G - 1, max(0, i + int(rng.gauss(0, 2))))
                    order[i], order[j] = order[j], order[i]
            use_hs = hs_targets is not None and tries < 4 and not (hs_cfg.get("mix_greedy") and tries == 0)
            if use_hs:
                lay = Layout(I)
                ok_hs = True
                for g in order:
                    tx, ty = hs_targets[g]
                    w = hs_strength * (I.flowdeg[g] + 5.0 * self.flowdeg_scale)   # [12/12] +5 도 물동량 비례
                    if not self.place(lay, g, None, greedy=(tries <= 1), attract=[(tx, ty, w)]):
                        ok_hs = False
                        break
                lay = lay if ok_hs else None
            else:
                lay = self.construct(order, greedy=(tries == 0), temp_rank=10.0 * self.flow_scale)   # [12/12] 비용 단위 고정값 10 → 물동량 비례
            tries += 1
            if lay is None:
                continue
            lay, v = self.descent(lay, max_pass=3)
            self.say(f"구성 {tries}: {v:.2f}")
            if v < self.best_val:
                self.best_val, self.best = v, lay.copy()
        if self.best is None:
            raise RuntimeError("실행가능한 초기해를 찾지 못했습니다")
        cur, cur_val = self.best.copy(), self.best_val
        cur, cur_val = self.descent(cur)
        if cur_val < self.best_val:
            self.best_val, self.best = cur_val, cur.copy()
        self.say(f"국소탐색 후 {self.best_val:.2f}")

        # ---------- 2단계: LNS + 담금질 + 페로몬 ----------

        nops = (5 if cfg["segment"] else 4) + (1 if cfg["swap"] else 0)
        w_op = np.ones(nops)
        score = np.zeros(nops); used = np.zeros(nops)
        T_start = cfg["T0"] * cur_val
        t_begin = time.perf_counter()
        t_total = max(1e-3, self.deadline - self._reserve - t_begin)
        it = 0
        last_imp = 0
        while self.time_left() > self._reserve:
            now = time.perf_counter()
            it += 1
            self.it_total += 1
            if it % 25 == 0:
                self._rec(cur_val)
            frac = min(1.0, (now - t_begin) / t_total)
            T = T_start * (1 - frac) ** 2 + 1e-6
            op = int(np.searchsorted(np.cumsum(w_op / w_op.sum()), rng.random()))
            op = min(op, nops - 1)
            kmax = cfg["kmax"] or min(10, max(3, round(2 * G / 3)))     # 파괴 크기 상한: 그룹 수의 약 2/3
            kmax = min(kmax, max(2, G - 1))
            k = min(rng.randint(1, kmax), rng.randint(1, kmax)) if rng.random() < 0.5 else rng.randint(1, kmax)
            k = min(k, G)
            if op == nops - 1 and cfg["swap"]:            # 교환 이동: 두 그룹의 자리를 맞바꾸기
                used[op] += 1
                new, S = self.swap_move(cur)
                if new is None:
                    continue
                nv = new.total()
                new, nv = self.descent(new, groups=set(S) | set(self._neighbors(S)), max_pass=2)
                if nv < self.best_val - 1e-9:
                    self.best_val, self.best = nv, new.copy()
                    score[op] += 3
                    last_imp = it
                    self.say(f"it {it}: 최선 {nv:.2f} (교환)")
                    self._reinforce(new)
                if nv < cur_val - 1e-9 or rng.random() < math.exp(-(nv - cur_val) / T):
                    if nv < cur_val - 1e-9:
                        score[op] += 1
                    cur, cur_val = new, nv
                continue
            S = self.destroy_set(cur, k, op)
            new = cur.copy()
            ghosts = {g: (new.pin[g], new.pout[g]) for g in S} if rng.random() < cfg["ghost"] else {}
            for g in S:
                new.remove(g)
            order = S[:]
            if cfg.get("diff_order"):
                r_ord = rng.random()
                if r_ord < 0.34:
                    order.sort(key=lambda g: -I.flowdeg[g])
                elif r_ord < 0.67:
                    order.sort(key=lambda g: -self.diff_score[g])
                else:
                    rng.shuffle(order)
            else:
                if rng.random() < 0.5:
                    order.sort(key=lambda g: -I.flowdeg[g])
                else:
                    rng.shuffle(order)
            ok = True
            use_prob = rng.random() < 0.5
            # [빔 복구] 탐욕 복구 차례에서, 파괴 그룹이 2개 이상이면 확률 beam_p 로 '조합' 복구를 쓴다
            use_beam = (cfg["beam"] > 1 and not use_prob and len(order) >= 2
                        and len(order) <= cfg["beam_kmax"] and rng.random() < cfg["beam_p"])
            if use_beam:
                self.n_beam += 1
                res = self.beam_repair(new, order, ghosts)
                if res is None:
                    ok = False
                else:
                    new = res
            else:
                for g in order:
                    if not self.place(new, g, ghosts, greedy=not use_prob, temp_rank=max(1.0, 0.002 * cur_val), use_tau=cfg["tau"],
                                      blink=cfg["blink"]):
                        ok = False
                        break
                    ghosts.pop(g, None)
            used[op] += 1
            if not ok:
                continue
            nv = new.total()
            if nv < cur_val - 1e-9 and rng.random() < cfg["descent_p"]:
                new, nv = self.descent(new, groups=set(S) | set(self._neighbors(S)), max_pass=2)
            if nv < self.best_val - 1e-9:
                self.best_val, self.best = nv, new.copy()
                score[op] += 3
                last_imp = it
                self.say(f"it {it}: 최선 {nv:.2f} (op {op}, k {k})")
                self._reinforce(new)
            if nv < cur_val - 1e-9 or rng.random() < math.exp(-(nv - cur_val) / T):
                if nv < cur_val - 1e-9:
                    score[op] += 1
                cur, cur_val = new, nv
            if it % 30 == 0:                          # 적응 가중치 + 페로몬 증발
                w_op = 0.7 * w_op + 0.3 * (score / np.maximum(used, 1) + 0.05)
                score[:] = 0; used[:] = 0
                self.tau = 0.9 * self.tau + 0.1          # 증발 (하한 유지)
            if it - last_imp > cfg["reset"]:                   # 정체 → 최선해에서 재출발
                cur, cur_val = self.best.copy(), self.best_val
                if cfg["kick"] > 0:                            # [12/01 실험] 최선해를 크게 흔든 뒤 출발 (같은 골짜기 반복 방지)
                    kk = max(2, min(G - 1, math.ceil(cfg["kick"] * G)))
                    kick = self.best.copy()
                    S = self.destroy_set(kick, kk, rng.randrange(5 if cfg["segment"] else 4))
                    for g in S:
                        kick.remove(g)
                    rng.shuffle(S)
                    if all(self.place(kick, g, None, greedy=False, temp_rank=max(1.0, 0.002 * cur_val), use_tau=cfg["tau"])
                           for g in S):
                        cur, cur_val = kick, kick.total()
                        if cur_val < self.best_val - 1e-9:
                            self.best_val, self.best = cur_val, cur.copy()
                last_imp = it
        self.say(f"LNS {it}회, 디코딩 {self.ins.ndec}회, 최선 {self.best_val:.2f}")
        return self.best, self.best_val

    # ---- [빔 복구] 파괴된 그룹들을 한 개씩 최선 위치에 고정하지 않고, 상위 조합 K 개를 유지하며 넣기 ----
    def beam_repair(self, lay, order, ghosts):
        """order 순서로 그룹을 넣되, 단계마다 부분 배치 상위 K 개(beam)를 남긴다.
        각 부분 배치에서 그룹 g 의 상위 M 개 후보(beam_m)로 자식을 만들고, 점수로 K 개를 고른다.
          점수 'exact' : 지금까지 놓인 그룹만의 정확한 목적값 (마지막 단계에서는 전체 목적값과 같음)
          점수 'ghost' : 부모의 물동량항 + 후보값(아직 안 놓인 그룹은 유령 포트로 근사, 면적항 포함)
        결과: 최선 완성 배치(Layout) 또는 None (어느 가지도 실행가능 자리를 못 찾음)."""
        cfg = self.cfg
        K, M = int(cfg["beam"]), int(cfg["beam_m"])
        score_mode = cfg["beam_score"]
        beam = [(0.0, lay)]
        for i, g in enumerate(order):
            gh = {h: ghosts[h] for h in order[i:] if h in ghosts}
            children = []
            for _, b in beam:
                cands = self.ins.candidates(b, g, gh or None, keep=M, maxdec=600)
                if not cands:
                    cands = self.ins.candidates(b, g, gh or None, keep=1, maxdec=6000)
                if not cands:
                    continue
                pflow = b.objective()[0] if score_mode == "ghost" else 0.0
                for v, t, c, pos in cands:
                    if score_mode == "ghost":
                        sc = pflow + v
                    else:
                        b.set(g, t, c, pos)       # 잠깐 놓고 정확한 부분 목적값을 잰 뒤 되돌린다
                        sc = b.total()
                        b.remove(g)
                    children.append((sc, b, t, c, pos))
            if not children:
                return None
            children.sort(key=lambda z: z[0])
            nxt, seen = [], set()
            for sc, b, t, c, pos in children:  # 같은 자리 중복 제거 후 상위 K 개만 복사
                key = (id(b), t, round(c, 6), round(pos[0], 6))
                key2 = (round(sc, 6), t, round(c, 6), round(pos[0], 6))
                if key in seen or key2 in seen:
                    continue
                seen.add(key); seen.add(key2)
                nb = b.copy()
                nb.set(g, t, c, pos)
                nxt.append((sc, nb))
                if len(nxt) >= K:
                    break
            beam = nxt
        best = min(beam, key=lambda z: z[1].total())
        return best[1]

    def swap_move(self, cur):
        I, rng = self.I, self.rng
        G = I.G
        if G < 2:                                   # 그룹이 하나면 교환할 상대가 없음
            return None, None
        cen = np.array([[(cur.bb[g][0] + cur.bb[g][1]) / 2, (cur.bb[g][2] + cur.bb[g][3]) / 2] for g in range(G)])
        g1 = rng.randrange(G)
        if rng.random() < 0.7:                      # 가까운 그룹과 교환
            near = [int(q) for q in np.argsort(np.abs(cen - cen[g1]).sum(1))[1:7]]
            g2 = rng.choice(near)
        else:
            g2 = rng.choice([q for q in range(G) if q != g1])
        new = cur.copy()
        ghosts = {g: (new.pin[g], new.pout[g]) for g in (g1, g2)}
        new.remove(g1); new.remove(g2)
        for g, tgt in ((g1, cen[g2]), (g2, cen[g1])):
            w = 2.0 * I.flowdeg[g] + 1.0
            if not self.place(new, g, ghosts, greedy=True, attract=[(float(tgt[0]), float(tgt[1]), w)]):
                return None, None
            ghosts.pop(g, None)
        return new, [g1, g2]

    def _neighbors(self, S):
        nb = set()
        for g in S:
            nb |= {int(q) for q in np.nonzero(self.I.rel[g])[0]}
        return nb

    def _reinforce(self, lay):
        for g in range(self.I.G):
            self.tau[g, lay.t[g]] += 1.0


def lay_count(lay):
    return sum(1 for t in lay.t if t >= 0)



# =====================================================================
# 4-2. 위상 고정 LP 마무리: 방향과 모든 쌍의 분리 방향(좌/우/위/아래)을 현재 해에서 고정하면
#      남는 문제(줄 간격 포함 모든 좌표)는 선형계획 → 신뢰 영역을 두고 반복해서 푼다
# =====================================================================
try:
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix
    HAVE_SCIPY = True
except Exception:
    HAVE_SCIPY = False

PADL = 2e-4  # 소수 4자리 반올림(최대 5e-5) 후에도 경계/기둥/버퍼 위반이 절대 생기지 않는 안전 여유


def _pm(slack):
    """[12/12 간격별 여유] 지금 간격(slack)이 PADL 보다 넓으면 PADL, 좁으면 지금 간격까지만 요구한다.
    탐색은 pad 0 으로 딱 맞닿게 놓으므로 모든 곳에 PADL 을 요구하면 LP 가 풀 수 없게 된다(측정 19/20).
    맞닿은 곳은 맞닿은 채로 두고(좌표가 데이터 값이라 4자리 반올림에도 그대로), 여유가 있는 곳만 PADL 을 남긴다."""
    return min(PADL, max(0.0, slack))


def lp_step(inst, lay, delta=6.0):
    """신뢰 영역 |Δ| <= delta 안에서 현재 위상(분리 방향)을 유지하며 좌표 재최적화. 새 Layout 또는 None."""
    G = inst.G
    sz = min(inst.X, inst.Y) / REF_SHORT_SIDE      # [12/12] 아래 +1.0 m 여유도 공장 크기 비례
    # ---------- 변수: 그룹 g 의 c_g, s_{g,k} ----------
    vid = {}
    nv = 0
    cur = []
    mach = []                     # (g, k, xvar, yvar, w, h, bL, bR, bB, bA, pin, pout)
    for g in range(G):
        t = lay.t[g]
        e = inst.geo[g][t]
        order = np.argsort(lay.pos[g])
        pos = lay.pos[g][order]
        vid[g, "c"] = nv; cur.append(lay.c[g]); nv += 1
        for k in range(len(pos)):
            vid[g, k] = nv; cur.append(float(pos[k])); nv += 1
        for k in range(len(pos)):
            cv, sv = vid[g, "c"], vid[g, k]
            xv, yv = (cv, sv) if e["vert"] else (sv, cv)
            mach.append((g, k, xv, yv, e["w"], e["h"], e["bL"], e["bR"], e["bB"], e["bA"], e["pin"], e["pout"]))
    nbase = nv
    cur = np.array(cur)
    # 둘러싸는 직사각형 a, e, g, k
    va, ve, vg, vk = nv, nv + 1, nv + 2, nv + 3
    nv += 4
    rows, cols, vals, rhs = [], [], [], []
    r = [0]

    def add(coefs, b):            # sum coef*var <= b
        for j, a in coefs:
            rows.append(r[0]); cols.append(j); vals.append(a)
        rhs.append(b)
        r[0] += 1

    # ---------- 줄 순서와 최소 간격 ----------
    for g in range(G):
        e = inst.geo[g][lay.t[g]]
        for k in range(inst.N[g] - 1):
            add([(vid[g, k], 1.0), (vid[g, k + 1], -1.0)], -e["pitch"])
    # ---------- 공장 경계 + 둘러싸는 직사각형 ----------
    for m in mach:
        g, k, xv, yv, w, h, bL, bR, bB, bA = m[:10]
        add([(xv, -1.0)], -(w / 2 + bL)); add([(xv, 1.0)], inst.X - w / 2 - bR)
        add([(yv, -1.0)], -(h / 2 + bB)); add([(yv, 1.0)], inst.Y - h / 2 - bA)
        add([(va, 1.0), (xv, -1.0)], -(w / 2 + bL)); add([(xv, 1.0), (ve, -1.0)], -(w / 2 + bR))
        add([(vg, 1.0), (yv, -1.0)], -(h / 2 + bB)); add([(yv, 1.0), (vk, -1.0)], -(h / 2 + bA))

    def side_rect(m, rect, buf, slack_lim):
        """설비 m(본체 또는 버퍼 포함)이 고정 사각형 rect 를 현재 피하는 방향 중 여유가 가장 큰 쪽을 고정."""
        g, k, xv, yv, w, h, bL, bR, bB, bA = m[:10]
        x, y = cur[xv], cur[yv]
        l, rr, b, a = (bL, bR, bB, bA) if buf else (0, 0, 0, 0)
        x0, x1, y0, y1 = rect
        sl = [(x0 - (x + w / 2 + rr), [(xv, 1.0)], x0 - w / 2 - rr - PADL),
              ((x - w / 2 - l) - x1, [(xv, -1.0)], -(x1 + w / 2 + l + PADL)),
              (y0 - (y + h / 2 + a), [(yv, 1.0)], y0 - h / 2 - a - PADL),
              ((y - h / 2 - b) - y1, [(yv, -1.0)], -(y1 + h / 2 + b + PADL))]
        best = max(sl, key=lambda z: z[0])
        if best[0] < slack_lim:
            add(best[1], best[2] + PADL - _pm(best[0]))

    for m in mach:
        for rect in inst.cols:
            side_rect(m, rect, False, delta + 1.0 * sz)
        for rect in inst.zones_by_g[m[0]]:
            side_rect(m, rect, True, delta + 1.0 * sz)
    # ---------- 다른 그룹 설비 쌍: 현재 분리 방향 고정 ----------
    for i in range(len(mach)):
        mi = mach[i]
        for j in range(i + 1, len(mach)):
            mj = mach[j]
            if mi[0] == mj[0]:
                continue
            xi, yi, xj, yj = cur[mi[2]], cur[mi[3]], cur[mj[2]], cur[mj[3]]
            wi, hi, wj, hj = mi[4], mi[5], mj[4], mj[5]
            opts = [((xj - wj / 2) - (xi + wi / 2) - max(mi[7], mj[6]), [(mi[2], 1.0), (mj[2], -1.0)], -(wi / 2 + wj / 2 + max(mi[7], mj[6])) - PADL),
                    ((xi - wi / 2) - (xj + wj / 2) - max(mj[7], mi[6]), [(mj[2], 1.0), (mi[2], -1.0)], -(wi / 2 + wj / 2 + max(mj[7], mi[6])) - PADL),
                    ((yj - hj / 2) - (yi + hi / 2) - max(mi[9], mj[8]), [(mi[3], 1.0), (mj[3], -1.0)], -(hi / 2 + hj / 2 + max(mi[9], mj[8])) - PADL),
                    ((yi - hi / 2) - (yj + hj / 2) - max(mj[9], mi[8]), [(mj[3], 1.0), (mi[3], -1.0)], -(hi / 2 + hj / 2 + max(mj[9], mi[8])) - PADL)]
            best = max(opts, key=lambda z: z[0])
            if best[0] < 2 * delta + 1.0 * sz:
                add(best[1], best[2] + PADL - _pm(best[0]))
    # ---------- 끼어들기: 다른 설비 본체 vs 그룹 본체 외접 사각형 ----------
    for g in range(G):
        n = inst.N[g]
        if n < 2:
            continue
        e = inst.geo[g][lay.t[g]]
        cvar, s1, sN = vid[g, "c"], vid[g, 0], vid[g, n - 1]
        w2, h2 = e["w"] / 2, e["h"] / 2
        if e["vert"]:
            Lv, Lo, Rv, Ro, Bv, Bo, Av, Ao = cvar, -w2, cvar, w2, s1, -h2, sN, h2
        else:
            Lv, Lo, Rv, Ro, Bv, Bo, Av, Ao = s1, -w2, sN, w2, cvar, -h2, cvar, h2
        el, er, eb, ea = cur[Lv] + Lo, cur[Rv] + Ro, cur[Bv] + Bo, cur[Av] + Ao
        for mj in mach:
            if mj[0] == g:
                continue
            xj, yj, wj, hj = cur[mj[2]], cur[mj[3]], mj[4], mj[5]
            opts = [(el - (xj + wj / 2), [(mj[2], 1.0), (Lv, -1.0)], Lo - wj / 2 - PADL),
                    ((xj - wj / 2) - er, [(Rv, 1.0), (mj[2], -1.0)], -Ro - wj / 2 - PADL),
                    (eb - (yj + hj / 2), [(mj[3], 1.0), (Bv, -1.0)], Bo - hj / 2 - PADL),
                    ((yj - hj / 2) - ea, [(Av, 1.0), (mj[3], -1.0)], -Ao - hj / 2 - PADL)]
            best = max(opts, key=lambda z: z[0])
            if best[0] < 2 * delta + 1.0 * sz:
                add(best[1], best[2] + PADL - _pm(best[0]))
    # ---------- 목적함수: 포트 쌍 거리 (u, v 보조변수) ----------
    obj = {va: -inst.alpha, ve: inst.alpha, vg: -inst.alpha, vk: inst.alpha}
    ports = {}
    for g in range(G):
        ms = [m for m in mach if m[0] == g]
        ports[g] = ([(m[2], m[10][0], m[3], m[10][1]) for m in ms], [(m[2], m[11][0], m[3], m[11][1]) for m in ms])
    for k2, dk in enumerate(inst.docks):
        xy = inst.dock_xy[k2][0]
        ports[inst.G + k2] = ([(None, xy[0], None, xy[1])], [(None, xy[0], None, xy[1])])
    for a_, b_, f in inst.arcs:
        outs, ins = ports[a_][1], ports[b_][0]
        wgt = f / (len(outs) * len(ins))
        for (ox, oxo, oy, oyo) in outs:
            for (ix, ixo, iy, iyo) in ins:
                for (pv, po, qv, qo) in ((ox, oxo, ix, ixo), (oy, oyo, iy, iyo)):
                    # d >= (pv+po) - (qv+qo),  d >= (qv+qo) - (pv+po)
                    dv = nv; nv += 1
                    obj[dv] = obj.get(dv, 0.0) + wgt
                    c1 = [(dv, -1.0)] + ([(pv, 1.0)] if pv is not None else []) + ([(qv, -1.0)] if qv is not None else [])
                    add(c1, qo - po)
                    c2 = [(dv, -1.0)] + ([(pv, -1.0)] if pv is not None else []) + ([(qv, 1.0)] if qv is not None else [])
                    add(c2, po - qo)
    cvec = np.zeros(nv)
    for j, a in obj.items():
        cvec[j] += a
    bounds = [(cur[j] - delta, cur[j] + delta) for j in range(nbase)] + [(None, None)] * (nv - nbase)
    A = coo_matrix((vals, (rows, cols)), shape=(r[0], nv)).tocsr()
    res = linprog(cvec, A_ub=A, b_ub=np.array(rhs), bounds=bounds, method="highs")
    if res.status != 0:
        return None
    xsol = res.x
    new = lay.copy()
    for g in range(G):
        pos = np.array([xsol[vid[g, k]] for k in range(inst.N[g])])
        new.set(g, lay.t[g], float(xsol[vid[g, "c"]]), pos)
    return new


def lp_polish(inst, lay, time_left, deltas=None):
    """신뢰 영역 순차 LP. 개선되고 독립 검사 위반 0 인 해만 채택.
    [12/12] 이동 폭(m)은 공장 짧은 변에 비례 (15그룹 공장에서 8, 20, 4, 1)."""
    if deltas is None:
        sz = min(inst.X, inst.Y) / REF_SHORT_SIDE
        deltas = tuple(d * sz for d in (8.0, 20.0, 4.0, 1.0))
    if not HAVE_SCIPY:
        return lay
    best, bv = lay, lay.total()
    for d in deltas:
        for _ in range(4):
            if time_left() < 0.3:
                return best
            new = lp_step(inst, best, d)
            if new is None:
                break
            nvv = new.total()
            if nvv < bv - 1e-6 and not check_rows(inst, layout_rows(inst, new, digits=4)):
                best, bv = new, nvv
            else:
                break
    return best


# =====================================================================
# 5. 독립 검사 (탐색과 무관하게 CSV 행만 보고 모든 조건을 다시 확인)
# =====================================================================
def layout_rows(inst, lay, digits=4):     # 기본 4자리 = 제출 CSV 형식
    rows = []
    for g, p in enumerate(inst.groups):
        e = inst.geo[g][lay.t[g]]
        for k, s in enumerate(np.sort(lay.pos[g])):
            x, y = (lay.c[g], s) if e["vert"] else (s, lay.c[g])
            rows.append((inst.names[g][k], p, round(float(x), digits), round(float(y), digits), 90 * lay.t[g]))
    return rows


def check_rows(inst, rows, tol=1e-6):
    """위반 목록을 돌려준다 (빈 리스트면 모든 조건 만족)."""
    bad = []
    names = sorted(r[0] for r in rows)
    if names != sorted(n for ns in inst.names for n in ns):
        bad.append(("완전성", None))
    ov = lambda a0, a1, b0, b1: a0 < b1 - tol and b0 < a1 - tol
    M = []
    for name, p, x, y, th in rows:
        g = inst.gi[p]
        e = inst.geo[g][th // 90]
        w, h = e["w"], e["h"]
        M.append((name, g, x, y, th, (x - w / 2, x + w / 2, y - h / 2, y + h / 2),
                  (x - w / 2 - e["bL"], x + w / 2 + e["bR"], y - h / 2 - e["bB"], y + h / 2 + e["bA"]),
                  (e["bR"], e["bL"], e["bA"], e["bB"])))
    for name, g, x, y, th, bo, bu, b in M:
        if bu[0] < -tol or bu[1] > inst.X + tol or bu[2] < -tol or bu[3] > inst.Y + tol:
            bad.append(("공장경계", name))
        for z in inst.zones_by_g[g]:
            if ov(bu[0], bu[1], z[0], z[1]) and ov(bu[2], bu[3], z[2], z[3]):
                bad.append(("구역", name))
        for c in inst.cols:
            if ov(bo[0], bo[1], c[0], c[1]) and ov(bo[2], bo[3], c[2], c[3]):
                bad.append(("기둥", name))
    for i in range(len(M)):
        A = M[i]
        for j in range(i + 1, len(M)):
            B = M[j]
            (al, ar, ab, aa), (bl, br, bb, ba) = A[5], B[5]
            okx = (bl - ar >= max(A[7][0], B[7][1]) - tol) or (al - br >= max(B[7][0], A[7][1]) - tol)
            oky = (bb - aa >= max(A[7][2], B[7][3]) - tol) or (ab - ba >= max(B[7][2], A[7][3]) - tol)
            if not (okx or oky):
                bad.append(("간격", (A[0], B[0])))
    for g in range(inst.G):
        ms = [m for m in M if m[1] == g]
        if len({m[4] for m in ms}) != 1:
            bad.append(("정렬", g)); continue
        th = ms[0][4]
        key = 2 if th in (0, 180) else 3
        if max(m[key] for m in ms) - min(m[key] for m in ms) > tol:
            bad.append(("정렬", g))
        if len(ms) >= 2:
            el = min(m[5][0] for m in ms); er = max(m[5][1] for m in ms)
            eb = min(m[5][2] for m in ms); ea = max(m[5][3] for m in ms)
            for m in M:
                if m[1] != g and ov(m[5][0], m[5][1], el, er) and ov(m[5][2], m[5][3], eb, ea):
                    bad.append(("끼어들기", (g, m[0])))
    return bad


# =====================================================================
# 6. 출력
# =====================================================================
def write_csv(inst, rows, path, digits=4):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["equipment", "group", "x", "y", "theta"])     # [12/12] 교수님 예시 파일(Project2_result_example.csv) 형식: 첫 열 equipment, 소수 4자리
        for name, p, x, y, th in rows:
            w.writerow([name, p, f"{x:.{digits}f}", f"{y:.{digits}f}", th])


def read_rows(path):
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rows.append((r.get("facility") or r.get("equipment"), r["group"], float(r["x"]), float(r["y"]),
                         int(round(float(r["theta"])))))
    return rows


def main(data_path="Project2_data.txt", out_path="result.csv", time_limit=55.0, seed=0, log=True, cfg=None):
    """txt 를 읽어 풀고 result.csv 를 쓴 뒤, 저장한 파일을 다시 읽어 검사한다 (단일 프로세스)."""
    global T0
    T0 = time.perf_counter()                 # 시간 측정 시작 = main 호출 시점 (데이터 읽기 포함)
    inst = Instance(load_data(data_path))
    best, val = Solver(inst, max(T0 + time_limit, time.perf_counter() + 2.0), seed=seed, log=log, cfg=cfg).run()
    # 저장한 파일을 다시 읽어 독립 검사 (반올림 포함). 평소엔 4자리.
    # [12/12 안전망] 설비 크기가 소수 4자리 이상인 데이터는 4자리 반올림만으로 간격이 깨질 수 있다 →
    # 위반이 나오면 6자리, 8자리로 다시 써서 위반 0 인 가장 짧은 자릿수를 남긴다.
    for digits in (4, 6, 8):
        write_csv(inst, layout_rows(inst, best, digits=digits), out_path, digits=digits)
        back = read_rows(out_path)
        bad = check_rows(inst, back)
        if not bad:
            break
        if digits < 8:
            print(f"소수 {digits}자리 저장에서 위반 {len(bad)}건 → 자릿수를 늘려 다시 저장")
    lay = Layout(inst)
    for g, p in enumerate(inst.groups):
        ms = [r for r in back if r[1] == p]
        t = ms[0][4] // 90
        e = inst.geo[g][t]
        lay.set(g, t, ms[0][2] if e["vert"] else ms[0][3], sorted(r[3] if e["vert"] else r[2] for r in ms))
    f, a = lay.objective()
    print(f"목적값 {f + a:.4f} (물동량 {f:.4f} + 면적항 {a:.4f}) | 위반 {len(bad)} | "
          f"총 {time.perf_counter() - T0:.2f}초 | {out_path}")
    if bad:
        print("위반 내역:", bad[:10])
    return lay, f + a




def solve(d, time_limit, seed=0, cfg=None):
    """실험용 진입점. 데이터 사전 d 로 풀어 (rows, 목적값, solver) 를 돌려준다. 시간은 호출 시점부터 time_limit 초."""
    t_call = time.perf_counter()
    inst = Instance(d)
    merged_cfg = dict(DEFAULT_CFG)
    if cfg:
        merged_cfg.update(cfg)
    s = Solver(inst, max(t_call + time_limit, time.perf_counter() + 2.5), seed=seed, log=False, cfg=merged_cfg)
    best, val = s.run()
    return layout_rows(inst, best), val, s


# =====================================================================
# 7. 터미널 실행 (12/12): python hs_alns_final.py <data.txt> [--out result.csv] [--time 55] [--seed 0] [--quiet]
# =====================================================================
if __name__ == "__main__":
    import argparse
    _ap = argparse.ArgumentParser(description="HS-ALNS (K3) 설비 배치 풀이: txt 를 읽어 result.csv 를 쓴다 (단일 프로세스)")
    _ap.add_argument("data", help="입력 txt 경로 (예: Project2_data_15groups.txt)")
    _ap.add_argument("--out", default="result.csv", help="출력 CSV 경로 (기본 result.csv)")
    _ap.add_argument("--time", type=float, default=55.0, help="시간 예산 초, main 호출 시점부터 (기본 55)")
    _ap.add_argument("--seed", type=int, default=0, help="난수 시드 (기본 0)")
    _ap.add_argument("--quiet", action="store_true", help="진행 기록을 출력하지 않음")
    _a = _ap.parse_args()
    main(_a.data, _a.out, time_limit=_a.time, seed=_a.seed, log=not _a.quiet)
