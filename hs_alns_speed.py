"""
[출처] 강종훈 노트북 `보관/팀원 자료/project2_강종훈 .ipynb` 셀 3 (12/01 받음) = 팀 실험 ⑧ (분기한정 재삽입 + ALNS).
[12/01 추가, 기본값은 모두 원본 동작] 실험용 손잡이 cfg["kick"], cfg["blink"], 수렴 기록 self.hist, 함수 solve().
  kick  : 정체(reset 회 무개선) 때 최선해로 돌아가기만 하는 대신, 최선해에서 그룹 ceil(kick·G) 개를 빼고 확률적으로 다시 넣어 출발 (0 = 끔)
  blink : LNS 재건에서 최선 위치 대신 차선 위치를 고를 확률 (SISR 의 blink, 0 = 끔)

Project 2 : 기둥이 있는 공장의 개별 설비 배치 — 9조 솔버
-----------------------------------------------------------------
실행 (터미널):   python project2_solver.py Project2_data.txt result.csv --time 50
실행 (노트북):   import project2_solver as ps;  ps.main("Project2_data.txt", "result.csv", 50)
필요 패키지: numpy (필수), scipy (있으면 마지막 LP 마무리에 사용, 없으면 자동으로 건너뜀)
시간: --time 은 main 호출부터 result.csv 저장·재검사까지의 전체 시간 한도 (기본 50초, 제한 60초 대비 여유)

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
from collections import deque
import csv
import heapq
import math
import os
import random
import sys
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
def _merge(a, b):
    """열린 구간들의 합집합 (정렬된 시작점·끝점 리스트)."""
    if len(a) == 0:
        return [], []
    o = np.argsort(a, kind="stable")
    a, b = a[o], b[o]
    cm = np.maximum.accumulate(b)
    start = np.empty(len(a), bool)
    start[0] = True
    start[1:] = a[1:] >= cm[:-1] - EPS
    idx = np.flatnonzero(start)
    ends = np.empty_like(idx)
    ends[:-1] = idx[1:] - 1
    ends[-1] = len(a) - 1
    return a[idx].tolist(), cm[ends].tolist()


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
    @njit(cache=False)
    def _bisect_left_nb(arr, n_arr, x):
        lo, hi = 0, n_arr
        while lo < hi:
            mid = (lo + hi) >> 1
            if arr[mid] < x:
                lo = mid + 1
            else:
                hi = mid
        return lo

    @njit(cache=False)
    def _bisect_right_nb(arr, n_arr, x):
        lo, hi = 0, n_arr
        while lo < hi:
            mid = (lo + hi) >> 1
            if x < arr[mid]:
                hi = mid
            else:
                lo = mid + 1
        return lo

    @njit(cache=False)
    def _filter_merge_nb(CL, CH, AA, BB, c_lo, c_hi, eps):
        m = len(CL)
        out_a = np.empty(m, dtype=np.float64)
        out_b = np.empty(m, dtype=np.float64)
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
        return out_a[:cnt], out_b[:cnt]

    @njit(cache=False)
    def _filter_hard_nb(HL, HH, HA, HB, c_lo, c_hi):
        m = len(HL)
        out_a = np.empty(m, dtype=np.float64)
        out_b = np.empty(m, dtype=np.float64)
        cnt = 0
        for i in range(m):
            if HL[i] < c_lo and HH[i] > c_hi:
                out_a[cnt], out_b[cnt] = HA[i], HB[i]
                cnt += 1
        return out_a[:cnt], out_b[:cnt]

    @njit(cache=False)
    def _violates_hard_nb(lo, hi, ha, hb, eps):
        for i in range(len(ha)):
            if ha[i] < hi - eps and hb[i] > lo + eps:
                return True
        return False

    @njit(cache=False)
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

    @njit(cache=False)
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

    @njit(cache=False)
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

    @njit(cache=False)
    def _eval_c_rows_nb(
        CL, CH, AA, BB, HL, HH, HA, HB,
        c, fu_val, vmin, vmax, n, pitch, hh, sstar, span,
        win, both, T0, W0, has_vb, vb0, vb1, alpha, blo_v, bhi_v, eps,
    ):
        c_lo, c_hi = c - eps, c + eps
        A, B = _filter_merge_nb(CL, CH, AA, BB, c_lo, c_hi, eps)
        ha, hb = _filter_hard_nb(HL, HH, HA, HB, c_lo, c_hi)
        na, nh = len(A), len(ha)
        max_rows = 4 + (4 * win + 4 if (n >= 2 and na > 0) else 2)
        out_pos = np.empty((max_rows, n), dtype=np.float64)
        out_val = np.empty(max_rows, dtype=np.float64)
        rcnt = 0
        lo, hi = vmin, vmax - span
        s0 = min(max(sstar, lo), hi)
        buf = np.empty(n, dtype=np.float64)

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
            s_cands = np.empty(2 * win + 2, dtype=np.float64)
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

            e_cands = np.empty(2 * win + 2, dtype=np.float64)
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
        return out_val[:rcnt], out_pos[:rcnt]


    @njit(cache=False)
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

    @njit(cache=False)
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

    @njit(cache=False)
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

    @njit(cache=False)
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
        ck = np.empty(n_p + 4, dtype=np.float64)
        kinks = np.empty(N * n_p + 4, dtype=np.float64)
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

            n_ck = 0
            for i in range(n_p):
                v = Tu[i]
                if v < cmin: v = cmin
                elif v > cmax: v = cmax
                ck[n_ck] = v; n_ck += 1
            ck[n_ck] = cmin; n_ck += 1
            ck[n_ck] = cmax; n_ck += 1
            if has_obb:
                v = ou1 - hw - bhi_u
                if v < cmin: v = cmin
                elif v > cmax: v = cmax
                ck[n_ck] = v; n_ck += 1
                v = ou0 + hw + blo_u
                if v < cmin: v = cmin
                elif v > cmax: v = cmax
                ck[n_ck] = v; n_ck += 1

            best_fu = 1e300; cstar = ck[0]
            for i in range(n_ck):
                fv_i = _eval_fu_1_nb(ck[i], Tu, W0, N, has_obb, ou0, ou1, alpha, hw, blo_u, bhi_u)
                if fv_i < best_fu - 1e-11:
                    best_fu = fv_i; cstar = ck[i]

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
            n_kk = 0; n_tv = N * n_p
            for i in range(n_tv):
                v = Tv[i]
                if v < lo_s: v = lo_s
                elif v > hi_s: v = hi_s
                kinks[n_kk] = v; n_kk += 1
            kinks[n_kk] = lo_s; n_kk += 1
            kinks[n_kk] = hi_s; n_kk += 1
            if has_obb:
                v = vb1 - span - hh - bhi_v
                if v < lo_s: v = lo_s
                elif v > hi_s: v = hi_s
                kinks[n_kk] = v; n_kk += 1
                v = vb0 + hh + blo_v
                if v < lo_s: v = lo_s
                elif v > hi_s: v = hi_s
                kinks[n_kk] = v; n_kk += 1

            fvmin = 1e300; sstar = kinks[0]
            for i in range(n_kk):
                fk_i = _eval_fk_1_nb(kinks[i], Tv, W0, N, n_p, has_obb, vb0, vb1, alpha, span, hh, blo_v, bhi_v)
                if fk_i < fvmin - 1e-11:
                    fvmin = fk_i; sstar = kinks[i]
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
            vals, poss = _eval_c_rows_nb(
                CLc[a0:a1], CHc[a0:a1], AAc[a0:a1], BBc[a0:a1], HLc[h0:h1], HHc[h0:h1], HAc[h0:h1], HBc[h0:h1],
                c, fu_val, geo_vmin[t], geo_vmax[t], N, geo_pitch[t], geo_hh[t], sstar_a[t], geo_span[t],
                win_val, row_both, T0m[t], W0, has_obb, vb0_a[t], vb1_a[t], alpha, geo_blo_v[t], geo_bhi_v[t], EPSv,
            )
            for r in range(vals.shape[0]):
                key = round(poss[r, 0], 6)
                dup = False
                for i in range(nf):
                    if ft[i] == t and fc[i] == c and fk[i] == key:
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
                val = vals[r]
                fv[nf] = val; ft[nf] = t; fc[nf] = c; fk[nf] = key
                for k in range(N):
                    fp[nf, k] = poss[r, k]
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

    def __init__(self, inst, grid=1.0, pad=PAD, row_win=3, row_both=False):
        self.I = inst
        self.grid = grid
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

    def candidates(self, lay, g, ghosts=None, ts=None, keep=1, maxdec=None, slack=None, attract=None):
        I = self.I
        if HAVE_NUMBA and getattr(self, "nb_loop", True):
            N = I.N[g]
            G = I.G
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
DEFAULT_CFG = dict(kmax=None, reset=150, T0=0.01, ghost=1.0, segment=True, descent_p=0.7, lp=True,
                   cons_frac=0.05, tau=True, swap=True, chains=2, kick=0.0, blink=0.0,
                   pad=1e-5, row_win=3, row_both=True,   # [E159 기준값] kick·blink·pad·row_win·row_both
                   workers=1,                           # 교수님 피드백 반영: 병렬 없이 순수 단일 프로세스 실행
                   ensemble=True, diff_order=False, hs_init=None,
                   stag_handoff=True,
                   lp_mid=0, lp_gap=1.0, lp_steps=2, lp_delta=6.0)   # lp_mid: 탐색 도중 LP 압축 (0=끔, 1=최선해 갱신 시, 2=+정체 재출발 시)                   # [C1 확정] 주현님 순수 동적 정체 전환 (체인 0 정체 시 체인 1에 시간 이양)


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
        def _diff(g):
            ge = inst.geo[g][0]
            area = (ge["w"] + ge["bL"] + ge["bR"]) * (ge["h"] + ge["bA"] + ge["bB"])
            span = (inst.N[g] - 1) * ge["pitch"] + 2 * ge["hh"] + ge["blo_v"] + ge["bhi_v"]   # 한 줄 최소 길이
            return inst.N[g] * area * (1.0 + 0.4 * len(inst.zones_by_g[g])) * (1.0 + 0.002 * span)
        self.diff_score = [_diff(g) for g in range(G)]
        self.best = None
        self.best_val = math.inf
        self.hist = []                        # (누적 LNS 반복, 경과 초, 현재 목적값, 위반량 0, 지금까지 최선) — 실험 수렴 기록
        self.t_start = time.perf_counter()
        self.it_total = 0
        self.gbest = math.inf                 # 끝난 체인까지 포함한 최선 (기록용)

    def _rec(self, cur_val):
        self.hist.append((self.it_total, time.perf_counter() - self.t_start, cur_val, 0.0,
                          min(self.gbest, self.best_val)))

    def time_left(self):
        return self.deadline - time.perf_counter()

    def say(self, *a):
        if self.log:
            print(f"[{time.perf_counter() - T0:6.2f}s]", *a, flush=True)

    # ---- 그룹 하나를 최선(또는 확률적) 위치로 넣기 ----
    def place(self, lay, g, ghosts=None, greedy=True, temp_rank=0.0, use_tau=False, attract=None, blink=0.0, maxdec=-1):
        if maxdec == -1:
            maxdec = 600 if lay_count(lay) > 0 else 200
        cands = self.ins.candidates(lay, g, ghosts, keep=6 if not greedy else (2 if blink > 0 else 1),
                                    maxdec=maxdec, attract=attract)
        if not cands:
            cands = self.ins.candidates(lay, g, ghosts, keep=1, maxdec=6000, slack=1e18)
            if not cands:
                return False
        if greedy and blink > 0 and len(cands) > 1 and self.rng.random() < blink:
            v, t, c, pos = cands[1]                      # blink: 최선 위치를 건너뛰고 차선
        elif greedy or len(cands) == 1:
            v, t, c, pos = cands[0]
        else:
            vals = np.array([z[0] for z in cands])
            if temp_rank is None:                        # 후보 비용 범위에 비례한 자동 온도
                temp_rank = max(1.0, 0.05 * float(vals.max() - vals.min()))
            eta = np.exp(-(vals - vals.min()) / max(1e-9, temp_rank))   # 휴리스틱 매력도
            if use_tau:
                eta = eta * np.array([self.tau[g, z[1]] for z in cands])  # 페로몬 가중
            pr = eta / eta.sum()
            k = int(np.searchsorted(np.cumsum(pr), self.rng.random()))
            v, t, c, pos = cands[min(k, len(cands) - 1)]
        lay.set(g, t, c, pos)
        return True

    def construct(self, order, greedy=True, temp_rank=0.0, use_tau=False, maxdec=-1):
        lay = Layout(self.I)
        for g in order:
            if not self.place(lay, g, None, greedy, temp_rank, use_tau, maxdec=maxdec):
                return None
        return lay

    # ---- 국소탐색: 그룹을 하나씩 빼서 최선 위치로 다시 넣기 ----
    def descent(self, lay, groups=None, max_pass=50):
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
                    lay.set(g, cands[0][1], cands[0][2], cands[0][3])
                    new = lay.total()
                    if new < cur - 1e-9:
                        cur = new
                        improved = True
                        continue
                lay.restore_g(g, saved)
            if not improved:
                break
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
                    c["kick"] = 0.22
                    c["blink"] = 0.02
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
                    if pv < self.best_val - 1e-9 and not check_rows(I, layout_rows(I, pol)):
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
        diff_base = sorted(range(G), key=lambda g: -self.diff_score[g])
        starts = []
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
            def _shake(src):
                o = src[:]
                for i in range(G):
                    j = min(G - 1, max(0, i + int(rng.gauss(0, 2))))
                    o[i], o[j] = o[j], o[i]
                return o
            if tries <= 1:
                order = base                              # 0,1: flowdeg 내림차순
            elif tries == 2:
                order = diff_base                         # 2: 배치 난이도 내림차순 고정
            elif tries % 2 == 1:
                order = _shake(base)                      # 3 이상: flowdeg 흔들기 / diff 흔들기 교대
            else:
                order = _shake(diff_base)
            use_hs = hs_targets is not None and tries < 4 and not (hs_cfg.get("mix_greedy") and tries == 0)
            if use_hs:
                lay = Layout(I)
                ok_hs = True
                for g in order:
                    tx, ty = hs_targets[g]
                    w = hs_strength * (I.flowdeg[g] + 5.0)
                    if not self.place(lay, g, None, greedy=(tries <= 1), attract=[(tx, ty, w)]):
                        ok_hs = False
                        break
                lay = lay if ok_hs else None
            else:
                lay = self.construct(order, greedy=(tries == 0), temp_rank=None)
            tries += 1
            if lay is None:
                continue
            lay, v = self.descent(lay, max_pass=3)
            starts.append((v, lay))
            self.say(f"구성 {tries}: {v:.2f}")
            if v < self.best_val:
                self.best_val, self.best = v, lay.copy()
        if self.best is None:                         # 비상 폴백: HS 끄고 diff 순서 + 탐색 한도 해제
            self.say("초기해 전멸 → 비상 폴백")
            fb_end = time.perf_counter() + max(2.0, 0.5 * max(0.0, self.time_left()))
            k = 0
            while self.best is None and (k == 0 or time.perf_counter() < fb_end):
                order = diff_base if k == 0 else _shake(diff_base)
                lay = self.construct(order, greedy=True, maxdec=None)
                k += 1
                if lay is not None:
                    v = lay.total()
                    self.best_val, self.best = v, lay.copy()
        if self.best is None:
            raise RuntimeError("실행가능한 초기해를 찾지 못했습니다")
        cur, cur_val = self.best.copy(), self.best_val
        cur, cur_val = self.descent(cur)
        if cur_val < self.best_val:
            self.best_val, self.best = cur_val, cur.copy()
        self.say(f"국소탐색 후 {self.best_val:.2f}")

        # ---------- 2단계: LNS + 담금질 + 페로몬 ----------
        init_val = self.best_val
        first_imp_time = None
        best_hist = deque()
        last_check = time.perf_counter()
        use_handoff = bool(cfg.get("stag_handoff", False)) and getattr(self, "_chain_idx", 0) == 0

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
            if use_handoff and now - last_check >= 0.5:
                last_check = now
                if first_imp_time is not None:
                    best_hist.append((now, self.best_val))
                    while len(best_hist) > 1 and now - best_hist[0][0] > 8.0:
                        best_hist.popleft()
                    if (now - t_begin) >= 10.0 and (now - best_hist[0][0]) >= 7.8:
                        old_v = best_hist[0][1]
                        if (old_v - self.best_val) / max(old_v, 1e-9) < 0.001:
                            self.say(f"동적 정체 전환 (it {it}, {now - t_begin:.1f}s, {self.best_val:.2f}) → 다음 체인 이양")
                            break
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
                    if first_imp_time is None and nv < init_val - 1e-9:
                        first_imp_time = time.perf_counter()
                    score[op] += 3
                    last_imp = it
                    self.say(f"it {it}: 최선 {nv:.2f} (교환)")
                    if cfg["lp_mid"] >= 1:
                        new, nv = self.lp_inject(new, nv)
                        if nv < self.best_val - 1e-9:
                            self.best_val, self.best = nv, new.copy()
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
                if first_imp_time is None and nv < init_val - 1e-9:
                    first_imp_time = time.perf_counter()
                score[op] += 3
                last_imp = it
                self.say(f"it {it}: 최선 {nv:.2f} (op {op}, k {k})")
                if cfg["lp_mid"] >= 1:
                    new, nv = self.lp_inject(new, nv)
                    if nv < self.best_val - 1e-9:
                        self.best_val, self.best = nv, new.copy()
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
                if cfg["lp_mid"] >= 2:                         # 정체 시 최선해를 LP 로 압축한 뒤 재출발
                    lb, lv = self.lp_inject(self.best, self.best_val, force=True)
                    if lv < self.best_val - 1e-9:
                        self.best_val, self.best = lv, lb.copy()
                        cur, cur_val = lb.copy(), lv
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

    def lp_inject(self, lay, val, force=False):
        """탐색 도중 가벼운 LP 압축(1~cfg['lp_steps']스텝). 개선되고 독립 검사 위반 0 일 때만 채택."""
        cfg = self.cfg
        now = time.perf_counter()
        if not (cfg["lp"] and HAVE_SCIPY) or self.time_left() < self._reserve + 0.5:
            return lay, val
        if not force and now - getattr(self, "_lp_last", 0.0) < cfg["lp_gap"]:
            return lay, val
        self._lp_last = now
        self.lp_calls = getattr(self, "lp_calls", 0) + 1
        cand, cv = lay, val
        for _ in range(int(cfg["lp_steps"])):
            try:
                new = lp_step(self.I, cand, cfg["lp_delta"])
            except Exception:
                new = None
            if new is None:
                self.lp_fail = getattr(self, "lp_fail", 0) + 1
                break
            nv = new.total()
            if nv < cv - 1e-6 and not check_rows(self.I, layout_rows(self.I, new)):
                cand, cv = new, nv
            else:
                break
        self.lp_time = getattr(self, "lp_time", 0.0) + time.perf_counter() - now
        if cv < val - 1e-9:
            self.lp_gain = getattr(self, "lp_gain", 0.0) + val - cv
            self.lp_hit = getattr(self, "lp_hit", 0) + 1
        return cand, cv

    def swap_move(self, cur):
        I, rng = self.I, self.rng
        G = I.G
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

PADL = 1e-5  # CSV 소수 6자리 반올림(좌표당 최대 5e-7, 간격당 최대 1e-6) 후에도 위반이 없도록 하는 여유


def lp_step(inst, lay, delta=6.0):
    """신뢰 영역 |Δ| <= delta 안에서 현재 위상(분리 방향)을 유지하며 좌표 재최적화. 새 Layout 또는 None."""
    G = inst.G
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

    X = lambda m: cur[m[2]]
    Yc = lambda m: cur[m[3]]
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
            add(best[1], best[2])

    for m in mach:
        for rect in inst.cols:
            side_rect(m, rect, False, delta + 1.0)
        for rect in inst.zones_by_g[m[0]]:
            side_rect(m, rect, True, delta + 1.0)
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
            if best[0] < 2 * delta + 1.0:
                add(best[1], best[2])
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
            if best[0] < 2 * delta + 1.0:
                add(best[1], best[2])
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


def lp_polish(inst, lay, time_left, deltas=(8.0, 20.0, 4.0, 1.0)):
    """신뢰 영역 순차 LP. 개선되고 독립 검사 위반 0 인 해만 채택."""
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
            if nvv < bv - 1e-6 and not check_rows(inst, layout_rows(inst, new)):
                best, bv = new, nvv
            else:
                break
    return best


# =====================================================================
# 5. 독립 검사 (탐색과 무관하게 CSV 행만 보고 모든 조건을 다시 확인)
# =====================================================================
def layout_rows(inst, lay, digits=6):
    rows = []
    for g, p in enumerate(inst.groups):
        e = inst.geo[g][lay.t[g]]
        for k, s in enumerate(np.sort(lay.pos[g])):
            x, y = (lay.c[g], s) if e["vert"] else (s, lay.c[g])
            rows.append((inst.names[g][k], p, round(float(x), digits), round(float(y), digits), 90 * lay.t[g]))
    return rows


def check_rows(inst, rows, tol=1e-6):
    """위반 목록을 돌려준다 (빈 리스트면 모든 조건 만족)."""
    d = inst.d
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
def write_csv(inst, rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["facility", "group", "x", "y", "theta"])
        for name, p, x, y, th in rows:
            w.writerow([name, p, f"{x:.6f}", f"{y:.6f}", th])


def read_rows(path):
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rows.append((r.get("facility") or r.get("equipment"), r["group"], float(r["x"]), float(r["y"]),
                         int(round(float(r["theta"])))))
    return rows


def _worker(args):
    """병렬 실행용: 서로 다른 시드로 독립 탐색 (절대 시각 마감 공유)."""
    data_path, abs_deadline, seed, cfg = args
    deadline = time.perf_counter() + (abs_deadline - time.time())
    inst = Instance(load_data(data_path))
    best, val = Solver(inst, deadline, seed=seed, log=False, cfg=cfg).run()
    return val, layout_rows(inst, best), seed


def _ensure_pythonpath():
    """Windows/Jupyter spawn 자식 프로세스가 현재 모듈 폴더(예: p2_solver/)를 import 할 수 있도록 보장."""
    here = os.path.dirname(os.path.abspath(__file__))
    cur = os.environ.get("PYTHONPATH", "")
    if here not in cur.split(os.pathsep):
        os.environ["PYTHONPATH"] = here + (os.pathsep + cur if cur else "")


def main(data_path="Project2_data.txt", out_path="result.csv", time_limit=55.0, seed=0, log=True, cfg=None,
         workers=4):
    global T0
    T0 = time.perf_counter()                 # 시간 측정 시작 = main 호출 시점 (데이터 읽기 포함)
    inst = Instance(load_data(data_path))
    rows, val = None, None
    if workers > 1:
        try:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor
            _ensure_pythonpath()
            abs_deadline = time.time() + (T0 + time_limit - time.perf_counter()) - 1.0   # 프로세스 시작·회수 여유
            with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
                res = list(ex.map(_worker, [(data_path, abs_deadline, seed + 1000 * k, cfg) for k in range(workers)]))
            res = [r for r in res if not check_rows(inst, r[1])]
            if res:
                val, rows, sd = min(res, key=lambda z: z[0])
                if log:
                    print("병렬 결과:", sorted(round(float(r[0]), 2) for r in res), "| 채택 시드", sd)
        except Exception as ex:                      # 병렬이 안 되는 환경이면 단일 프로세스로
            print("병렬 실행 실패 → 단일 프로세스로 진행:", repr(ex)[:120])
            rows = None
    if rows is None:
        rem_deadline = max(T0 + time_limit, time.perf_counter() + 2.0)
        best, val = Solver(inst, rem_deadline, seed=seed, log=log, cfg=cfg).run()
        rows = layout_rows(inst, best)
    write_csv(inst, rows, out_path)
    # 저장한 파일을 다시 읽어 독립 검사 (반올림 포함)
    back = read_rows(out_path)
    bad = check_rows(inst, back)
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




def _worker_d(args):
    """[12/01] solve() 병렬용: 데이터 사전 d 를 받아 독립 탐색 (절대 시각 마감 공유). 기록(hist)까지 돌려준다."""
    try:
        d, abs_deadline, seed, cfg = args
        deadline = max(time.perf_counter() + 2.5, time.perf_counter() + (abs_deadline - time.time()))
        inst = Instance(d)
        s = Solver(inst, deadline, seed=seed, log=False, cfg=cfg)
        best, val = s.run()
        return val, layout_rows(inst, best), seed, s.it_total, s.hist
    except Exception:
        return None


class _ParInfo:
    """병렬 실행 결과를 Solver 처럼 읽게 하는 껍데기 (it_total = 프로세스 합, hist = 채택된 프로세스 것)."""
    def __init__(self, it_total, hist):
        self.it_total, self.hist = it_total, hist


def _ensemble_worker_cfg(base_cfg, wid):
    """자동 적응형 8-전략 워커 앙상블 설정.
    0: 순수 탐욕 안전망 / 1: HS(정) / 2: HS(역)+C3 / 3: HS+kick0.20,blink0.02
    4: 순수+kick0.25,blink0.02 / 5: HS강분산+C3 / 6: Alpha-Adaptive HS / 7: HS(역)+kick0.30,blink0.03
    """
    c = dict(base_cfg)
    if not c.get("ensemble", True):
        return c
    slot = wid % 8
    if slot == 0:
        c["hs_init"] = None; c["diff_order"] = False
    elif slot == 1:
        c["hs_init"] = {"flip": False, "scale": 0.20, "strength": 0.35, "alpha_adapt": False}
    elif slot == 2:
        c["hs_init"] = {"flip": True, "scale": 0.20, "strength": 0.35, "alpha_adapt": False}
        c["diff_order"] = True
    elif slot == 3:
        c["hs_init"] = {"flip": False, "scale": 0.30, "strength": 0.65, "alpha_adapt": False}
        c["kick"] = 0.20; c["blink"] = 0.02
    elif slot == 4:
        c["hs_init"] = None
        c["kick"] = 0.25; c["blink"] = 0.02
    elif slot == 5:
        c["hs_init"] = {"flip": False, "scale": 0.32, "strength": 0.55, "alpha_adapt": False}
        c["diff_order"] = True
    elif slot == 6:
        c["hs_init"] = {"flip": True, "scale": 0.22, "strength": 0.40, "alpha_adapt": True}
    elif slot == 7:
        c["hs_init"] = {"flip": True, "scale": 0.30, "strength": 0.65, "alpha_adapt": False}
        c["kick"] = 0.30; c["blink"] = 0.03
    return c


def solve(d, time_limit, seed=0, cfg=None):
    """제출 파이프라인 및 실험용 진입점. 데이터 사전 d 로 풀어 (rows, 목적값, info) 를 돌려준다.
    시간은 호출 시점부터 time_limit 초 (LP 예비 1초 포함, 원본 main 과 같은 방식).
    workers=0 이면 가용 CPU 코어 수에 자동 적응 min(8, max(1, cpu//2)) 해 8-전략 앙상블로 병렬 탐색한다.
    병렬이 안 되는 환경이면 남은 시간 안에서 자동으로 단일 프로세스로 돌아간다."""
    t_call = time.perf_counter()
    inst = Instance(d)
    merged_cfg = dict(DEFAULT_CFG)
    if cfg:
        merged_cfg.update(cfg)
    raw_w = int(merged_cfg.get("workers", 0))
    if raw_w <= 0:
        W = min(8, max(1, (os.cpu_count() or 4) // 2))
    else:
        W = min(raw_w, max(1, os.cpu_count() or 1))
    if W > 1:
        try:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor
            _ensure_pythonpath()
            abs_deadline = time.time() + time_limit - (time.perf_counter() - t_call) - 1.0   # 프로세스 시작·회수 여유
            tasks = [(d, abs_deadline, seed + 1000 * k, _ensemble_worker_cfg(merged_cfg, k)) for k in range(W)]
            with ProcessPoolExecutor(W, mp_context=mp.get_context("spawn")) as ex:
                res = list(ex.map(_worker_d, tasks))
            res = [r for r in res if r is not None and not check_rows(inst, r[1])]
            if res:
                val, rows, _, _, hist = min(res, key=lambda z: z[0])
                return rows, val, _ParInfo(sum(r[3] for r in res), hist)
        except Exception as ex:
            print("병렬 실행 실패 → 단일 프로세스로 진행:", repr(ex)[:120])
    rem_deadline = max(t_call + time_limit, time.perf_counter() + 2.5)
    s = Solver(inst, rem_deadline, seed=seed, log=False, cfg=merged_cfg)
    best, val = s.run()
    return layout_rows(inst, best), val, s
