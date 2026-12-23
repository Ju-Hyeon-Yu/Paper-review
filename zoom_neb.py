# neb_path.xyz의 최고점 주변만 잘라 이미지를 촘촘히 놓고 CI-NEB를 다시 수행하는 스크립트
import copy
from importlib import import_module

import numpy as np
from ase.io import read, write
from ase.mep import NEB
from ase.optimize import LBFGS

from Constraint import EV_TO_KCAL, snapshot

ci_neb = import_module("CI-NEB")

# ---------------- 입력 ----------------
WIDTH = 2               # 최고점 양쪽으로 남길 이미지 수
N_IMAGES = 13           # 확대 구간의 이미지 수 (양 끝점 포함)
FMAX = 0.05             # eV/Å
MAX_STEPS = 500
# --------------------------------------


def main(calc):
    path = read("neb_path.xyz", ":")
    energies = np.array([f.get_potential_energy() for f in path])
    top = int(energies.argmax())
    first, last = max(top - WIDTH, 0), min(top + WIDTH, len(path) - 1)
    print(f"[1] 이미지 {first}~{last} 구간을 {N_IMAGES}개로 확대 (최고점 {top})")

    # initial_images는 역방향 경로를 받으므로 순서를 뒤집어 넘깁니다.
    images = ci_neb.initial_images(path[first], path[first + 1:last + 1][::-1], N_IMAGES)
    for image in images:
        image.calc = copy.copy(calc)
        image.calc.results, image.calc.atoms = {}, None

    neb = NEB(images, k=ci_neb.SPRING, climb=True, method="improvedtangent")
    opt = LBFGS(neb, logfile=None)
    opt.attach(lambda: ci_neb.report(neb, images, opt.nsteps))
    converged = opt.run(fmax=FMAX, steps=MAX_STEPS)

    frames = [snapshot(i) for i in images]
    write("zoom_path.xyz", frames)
    # 원래 경로의 반응물을 기준으로 출력합니다.
    rel = (np.array([f.get_potential_energy() for f in frames]) - energies[0]) * EV_TO_KCAL
    new_top = int(rel.argmax())
    print(f"[2] {'수렴' if converged else '미수렴'} ({opt.nsteps}스텝), 에너지 (kcal/mol)")
    for k, e in enumerate(rel):
        print(f"  {k:3d}  {e:8.2f}" + ("  <- 최고점" if k == new_top else ""))
    if converged and 0 < new_top < len(rel) - 1:
        write("ts_zoom.xyz", frames[new_top])
        print(f"  장벽 {rel[new_top]:.2f} (확대 전 {(energies[top] - energies[0]) * EV_TO_KCAL:.2f})")
    else:
        print("  경고: 미수렴이거나 최고점이 구간 끝에 있습니다. 장벽으로 쓰지 마세요.")


if __name__ == "__main__":
    from fairchem.core import FAIRChemCalculator
    from fairchem.core.units.mlip_unit import load_predict_unit

    CHECKPOINT = "uma-s-1p2p1.pt"      # 실제 경로로 수정하세요.
    predictor = load_predict_unit(path=CHECKPOINT, device="cuda", inference_settings="multigpu")
    main(FAIRChemCalculator(predictor, task_name="omol"))
