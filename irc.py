# ts_opt.xyz에서 양쪽으로 내려가 반응물 -> TS -> 생성물 경로를 복원하는 IRC 스크립트
import numpy as np
from ase.io import read, write
from sella import IRC

from Constraint import EV_TO_KCAL, bond_change, print_bond_change, snapshot

# ---------------- 입력 ----------------
STEP = 0.1              # IRC 한 스텝의 크기 (Å·amu^0.5)
FMAX = 0.10             # eV/Å
MAX_STEPS = 200         # 한쪽 방향의 최대 스텝
ETA = 0.02              # Å, Sella가 곡률을 잴 때의 변위
# --------------------------------------


def main(calc):
    reactant, product = read("reactant.xyz"), read("product.xyz")
    halves, sides = [], []
    for direction in ("forward", "reverse"):
        atoms = read("ts_opt.xyz")
        atoms.calc = calc
        frames = []
        print(f"[{direction}] 시작", flush=True)
        irc = IRC(atoms, logfile="-", dx=STEP, eta=ETA)
        irc.attach(lambda: frames.append(snapshot(atoms)))
        converged = irc.run(fmax=FMAX, steps=MAX_STEPS, direction=direction)
        side = ("반응물" if not any(bond_change(reactant, atoms)) else
                "생성물" if not any(bond_change(product, atoms)) else "다른 구조")
        print(f"[{direction}] {'수렴' if converged else '미수렴'}, {len(frames)}점, 끝: {side}", flush=True)
        if side == "다른 구조":
            print("  반응물과 비교한 결합 변화")
            print_bond_change(reactant, atoms)
        halves.append(frames)
        sides.append(side)

    # 반응물 쪽이 앞에 오도록 이어 붙입니다. 두 방향의 첫 프레임은 모두 TS입니다.
    if sides[0] == "생성물" or sides[1] == "반응물":
        halves.reverse()
        sides.reverse()
    path = halves[0][::-1] + halves[1][1:]
    top = len(halves[0]) - 1
    write("irc_path.xyz", path)

    rel = np.array([f.get_potential_energy() for f in path])
    rel = (rel - rel[0]) * EV_TO_KCAL
    np.savetxt("irc_energy.csv", np.column_stack([np.arange(len(rel)), rel]),
               fmt=["%d", "%.3f"], delimiter=",", header="frame,kcal_per_mol", comments="")
    jump = np.abs(np.diff(rel)).max()
    good = sides == ["반응물", "생성물"] and int(rel.argmax()) == top
    print(f"\n요약: {sides[0]} 0.0 -> TS {rel[top]:.1f} -> {sides[1]} {rel[-1]:.1f} kcal/mol  "
          f"최대 한 칸 변화 {jump:.1f}  판정 {'정상' if good else '확인 필요'}")


if __name__ == "__main__":
    from fairchem.core import FAIRChemCalculator
    from fairchem.core.units.mlip_unit import load_predict_unit

    CHECKPOINT = "uma-s-1p2p1.pt"      # 실제 경로로 수정하세요.
    predictor = load_predict_unit(path=CHECKPOINT, device="cuda", inference_settings="multigpu")
    main(FAIRChemCalculator(predictor, task_name="omol"))
