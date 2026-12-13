"""물동량 보존 변형 생성기: 15그룹 데이터의 기하(공장·기둥·구역·설비)는 그대로 두고,
흐름만 'IN → 그룹 몇 개 → OUT' 경로(제품 라우팅) 합으로 새로 만든다.
경로 합이므로 그룹마다 들어오는 양 = 나가는 양, IN 유출 = OUT 유입이 자동으로 성립한다.
원본과 비슷하게: 경로 7개, 경로 길이 2~6 그룹, 경로당 물동량 6~34, 모든 그룹이 1번 이상 등장.
사용: python data_var/make_route_variant.py SEED OUT_PATH"""
import random, re, sys

seed, out = int(sys.argv[1]), sys.argv[2]
src = open("data15.txt", encoding="utf-8").read()
groups = [f"P{i}" for i in range(1, 16)]
rng = random.Random(seed)
while True:
    routes = [rng.sample(groups, rng.randint(2, 6)) for _ in range(7)]
    if set(g for r in routes for g in r) == set(groups):
        break
F = {}
for r in routes:
    q = rng.randint(6, 34)
    path = ["IN"] + r + ["OUT"]
    for a, b in zip(path, path[1:]):
        F[(a, b)] = F.get((a, b), 0) + q
lines = "".join(f'F["{a}", "{b}"] = {v}\n' for (a, b), v in F.items())
head = 'F = {(p, q): 0 for p in P_prime for q in P_prime if p != q}\n'
i = src.index(head) + len(head)
j = src.index("\nalpha = 2")
res = src[:i] + lines + src[j:]
res += f"\n# [변형] 흐름을 경로 7개로 새로 생성 (seed {seed}), 경로: {routes}\n"
open(out, "w", encoding="utf-8").write(res)
print(out, "아크", len(F), "총량", sum(F.values()))
