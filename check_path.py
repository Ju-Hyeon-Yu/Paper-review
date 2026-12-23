# NEB 경로에서 에너지가 튀는 구간과 그때 움직인 원자·결합을 보여주는 진단 스크립트
import sys

import numpy as np
from ase.io import read

from Constraint import EV_TO_KCAL, get_bonds

path = read(sys.argv[1] if len(sys.argv) > 1 else "neb_path.xyz", ":")
energies = np.array([f.get_potential_energy() for f in path])
rel = (energies - energies[0]) * EV_TO_KCAL
changed = sorted(get_bonds(path[0]) ^ get_bonds(path[-1]))      # 반응에서 바뀌는 결합
reactive = {i for pair in changed for i in pair}


def name(i):
    return f"{path[0][i].symbol}{i + 1}"


print("반응 결합:", ", ".join(f"{name(a)}-{name(b)}" for a, b in changed))
print(" 구간   에너지   변화 | 반응 원자  나머지 원자 (최대 이동, Å)  | 반응 결합 길이 (Å)")
for k, frame in enumerate(path):
    lengths = "  ".join(f"{frame.get_distance(a, b, mic=True):.2f}" for a, b in changed)
    if k == 0:
        print(f"  {k:3d}  {rel[0]:7.2f}        |{'':46s} | {lengths}")
        continue
    move = np.linalg.norm(frame.positions - path[k - 1].positions, axis=1)
    rest = [i for i in range(len(move)) if i not in reactive]
    r = max(reactive, key=lambda i: move[i])
    o = max(rest, key=lambda i: move[i])
    others = sorted((get_bonds(frame) ^ get_bonds(path[k - 1])) - set(changed))
    print(f"  {k:3d}  {rel[k]:7.2f} {rel[k] - rel[k - 1]:+7.2f} |  {name(r):>5s} {move[r]:5.2f}   {name(o):>5s} {move[o]:5.2f}"
          f"{'':20s} | {lengths}" + (f"   다른 결합 변화: {', '.join(name(a) + '-' + name(b) for a, b in others)}" if others else ""))

# 옮겨 적기 쉽도록 가장 크게 튄 구간만 한 줄로 요약합니다.
k = int(np.abs(np.diff(rel)).argmax()) + 1
move = np.linalg.norm(path[k].positions - path[k - 1].positions, axis=1)
r = max(reactive, key=lambda i: move[i])
o = max((i for i in range(len(move)) if i not in reactive), key=lambda i: move[i])
if (get_bonds(path[k]) ^ get_bonds(path[k - 1])) - set(changed):
    verdict = "C (다른 결합도 바뀜)"
elif move[o] > move[r]:
    verdict = "B (반응과 무관한 원자가 더 많이 움직임)"
else:
    verdict = "A (반응 원자가 이동)"
print(f"\n요약: {k - 1}->{k}  {rel[k] - rel[k - 1]:+.1f} kcal/mol  {name(r)} {move[r]:.2f} Å  {name(o)} {move[o]:.2f} Å  판정 {verdict}")
