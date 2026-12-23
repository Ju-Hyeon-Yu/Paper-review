# 짝이 맞는 반응물·생성물과 역방향 스캔 경로로 CI-NEB를 수행하는 스크립트
import numpy as np
from ase.io import read, write
from ase.mep import NEB
from ase.optimize import FIRE, LBFGS

from Constraint import EV_TO_KCAL, print_bond_change, snapshot

# ---------------- 입력 ----------------
N_IMAGES = 11                       # 양 끝점 포함
SPRING = 0.1                        # eV/Å^2
FMAX_PRE, FMAX_CLIMB = 0.20, 0.05   # eV/Å
MAX_STEPS = 1000
# --------------------------------------


def initial_images(reactant, reverse_traj, n_images):
    """역방향 스캔 경로를 반응물 -> 생성물 순서로 뒤집어 같은 간격으로 나눕니다."""
    path = [reactant] + reverse_traj[::-1]      # reverse_traj[0]이 생성물입니다.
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


def main(calc):
    reactant, product = read("reactant_matched.xyz"), read("product.xyz")
    print("[1] 끝점 사이의 결합 변화")
    print_bond_change(reactant, product)

    images = initial_images(reactant, read("reverse_path.xyz", ":"), N_IMAGES)
    for image in images:
        image.calc = calc
    write("neb_initial.xyz", [snapshot(i) for i in images])

    # climbing 단계에서 FIRE는 최고점 주변을 진동할 수 있어 LBFGS를 씁니다.
    for title, climb, fmax, optimizer in (("[2] NEB", False, FMAX_PRE, FIRE),
                                          ("[3] CI-NEB", True, FMAX_CLIMB, LBFGS)):
        neb = NEB(images, k=SPRING, climb=climb, method="improvedtangent",
                  allow_shared_calculator=True,
                  remove_rotation_and_translation=not reactant.pbc.any())
        converged = optimizer(neb, logfile=None).run(fmax=fmax, steps=MAX_STEPS)
        print(f"{title}: {'수렴' if converged else '미수렴'} (fmax={fmax})")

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
    predictor = load_predict_unit(path=CHECKPOINT, device="cuda", inference_settings="batch")
    main(FAIRChemCalculator(predictor, task_name="omol"))
