# 짝이 맞는 반응물·생성물과 역방향 스캔 경로로 CI-NEB를 수행하는 스크립트
import copy

import numpy as np
from ase.data import covalent_radii
from ase.io import read, write
from ase.mep import NEB
from ase.optimize import FIRE, LBFGS

from Constraint import EV_TO_KCAL, get_bonds, print_bond_change, snapshot

# ---------------- 입력 ----------------
N_IMAGES = 17                       # 양 끝점 포함
SPRING = 0.1                        # eV/Å^2
FMAX_PRE, FMAX_CLIMB = 0.20, 0.05   # eV/Å
MAX_STEPS = 1000
REPORT_EVERY = 10                   # 이 스텝마다 진행 상황 출력과 경로 저장
MAX_JUMP = 0.15                     # Å, 프레임 사이가 이보다 크게 튀면 IDPP로 채움
MAX_PEAK = 150                      # kcal/mol, 최고점이 이보다 높으면 발산으로 보고 중단
# --------------------------------------


def fill_jumps(path):
    """원자가 MAX_JUMP보다 크게 튄 프레임 사이를 IDPP로 채웁니다 (직선으로 이으면 결합이 눌립니다)."""
    filled = [path[0]]
    for before, after in zip(path[:-1], path[1:]):
        jump = np.linalg.norm(after.positions - before.positions, axis=1).max()
        n_new = int(jump / MAX_JUMP)
        if n_new:
            segment = [before.copy() for _ in range(n_new + 1)] + [after.copy()]
            NEB(segment, method="improvedtangent").interpolate("idpp")
            filled += segment[1:-1]
        filled.append(after)
    return filled


def initial_images(reactant, reverse_traj, n_images):
    """역방향 스캔 경로를 반응물 -> 생성물 순서로 뒤집어 같은 간격으로 나눕니다."""
    path = fill_jumps([reactant] + reverse_traj[::-1])      # reverse_traj[0]이 생성물입니다.
    pos = np.array([f.get_positions() for f in path])
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pos, axis=0), axis=(1, 2)))]
    images = []
    for s in np.linspace(0, length[-1], n_images):
        k = min(int(np.searchsorted(length, s, side="right")) - 1, len(path) - 2)
        w = (s - length[k]) / (length[k + 1] - length[k])
        image = reactant.copy()
        image.set_positions((1 - w) * pos[k] + w * pos[k + 1])
        images.append(image)
    return images


def broken_images(images):
    """양 끝점에 모두 있는 공유 결합이 끊어지거나 눌린 이미지 번호를 돌려줍니다."""
    def ratio(atoms, a, b):
        radii = covalent_radii[atoms.numbers]
        return atoms.get_distance(a, b, mic=True) / (radii[a] + radii[b])

    first, last = images[0], images[-1]
    common = [p for p in get_bonds(first) & get_bonds(last)
              if max(ratio(first, *p), ratio(last, *p)) < 1.1]      # 약한 배위 결합은 제외
    return [k for k, im in enumerate(images)
            if any(not 0.8 < ratio(im, *p) < 1.35 for p in common)]


def report(neb, images, step):
    """진행 상황을 출력하고 경로를 저장합니다. 최고점이 MAX_PEAK를 넘으면 중단합니다."""
    peak = (max(neb.energies) - neb.energies[0]) * EV_TO_KCAL
    if peak > MAX_PEAK:
        write("neb_broken.xyz", [snapshot(i) for i in images])
        raise SystemExit(f"중단: {step}스텝에서 최고점이 {peak:.0f} kcal/mol로 튀었습니다. "
                         f"구조 이상 이미지 {broken_images(images)}, neb_broken.xyz를 확인하세요.")
    if step % REPORT_EVERY == 0:
        broken = broken_images(images)
        print(f"  {step:5d}  fmax {neb.get_residual():6.3f}  최고점 {peak:7.2f} kcal/mol"
              + (f"  구조 이상 이미지 {broken}" if broken else ""), flush=True)
        write("neb_running.xyz", [snapshot(i) for i in images])


def main(calc):
    reactant, product = read("reactant_matched.xyz"), read("product.xyz")
    print("[1] 끝점 사이의 결합 변화")
    print_bond_change(reactant, product)

    images = initial_images(reactant, read("reverse_path.xyz", ":"), N_IMAGES)
    # 모델은 공유하고 결과만 이미지별로 보관해 같은 구조를 다시 계산하지 않게 합니다.
    for image in images:
        image.calc = copy.copy(calc)
        image.calc.results, image.calc.atoms = {}, None
    write("neb_initial.xyz", [snapshot(i) for i in images])
    broken = broken_images(images)
    if broken:
        raise SystemExit(f"초기 경로의 이미지 {broken}에서 구조가 깨졌습니다. neb_initial.xyz를 확인하세요.")

    # climbing 단계에서 FIRE는 최고점 주변을 진동할 수 있어 LBFGS를 씁니다.
    for title, climb, fmax, optimizer in (("[2] NEB", False, FMAX_PRE, FIRE),
                                          ("[3] CI-NEB", True, FMAX_CLIMB, LBFGS)):
        neb = NEB(images, k=SPRING, climb=climb, method="improvedtangent")
        opt = optimizer(neb, logfile=None)
        opt.attach(lambda: report(neb, images, opt.nsteps))
        print(f"{title} 시작 (목표 fmax={fmax})", flush=True)
        converged = opt.run(fmax=fmax, steps=MAX_STEPS)
        print(f"{title}: {'수렴' if converged else '미수렴'} ({opt.nsteps}스텝)", flush=True)

    frames = [snapshot(i) for i in images]
    write("neb_path.xyz", frames)
    rel = np.array([f.get_potential_energy() for f in frames])
    rel = (rel - rel[0]) * EV_TO_KCAL
    top = int(rel.argmax())

    print("[4] 에너지 (kcal/mol)")
    for k, e in enumerate(rel):
        mark = ""
        if k == top:
            mark = "  <- 최고점"
        elif (0 < k < len(rel) - 1 and rel[k] < min(rel[k - 1], rel[k + 1])
              and rel[k] + 1.0 < min(rel[:k].max(), rel[k + 1:].max())):   # 1 kcal/mol 이상 패인 곳만
            mark = "  <- 중간체 가능성: 여기서 경로를 나눠 다시 계산"
        print(f"  {k:3d}  {e:8.2f}{mark}")

    if not converged:
        print("  경고: CI-NEB가 수렴하지 않았습니다. 위 값을 장벽으로 쓰면 안 됩니다.")
    elif top in (0, len(rel) - 1):
        print("  경고: 최고점이 끝점입니다. 이 경로에서는 TS를 찾지 못했습니다.")
    else:
        write("ts_neb.xyz", frames[top])
        print(f"  장벽 {rel[top]:.2f}, 반응 에너지 {rel[-1]:.2f}")


if __name__ == "__main__":
    from fairchem.core import FAIRChemCalculator
    from fairchem.core.units.mlip_unit import load_predict_unit

    CHECKPOINT = "uma-s-1p2p1.pt"      # 실제 경로로 수정하세요.
    predictor = load_predict_unit(path=CHECKPOINT, device="cuda", inference_settings="multigpu")
    main(FAIRChemCalculator(predictor, task_name="omol"))
