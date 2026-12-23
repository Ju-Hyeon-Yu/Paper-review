# 스캔 최고점에서 Sella로 바로 TS를 찾고, 진동수와 양쪽 극소점으로 검증하는 스크립트 (NEB 불필요)
import numpy as np
from ase import units
from ase.io import read, write
from ase.optimize import BFGS
from sella import Sella

from Constraint import EV_TO_KCAL, bond_change, print_bond_change, snapshot

# ---------------- 입력 ----------------
FMAX = 0.03             # eV/Å
MAX_STEPS = 300
DELTA = 0.01            # Å, 수치 Hessian의 변위
ETA = 0.02              # Å, Sella가 곡률을 잴 때의 변위
MAX_NOISE = 3e-3        # eV/Å, 힘의 수치 오차가 이보다 크면 경고
# --------------------------------------


def get_hessian(atoms):
    """힘의 중앙 차분으로 Hessian(eV/Å^2)을 구합니다. 힘 계산이 6N번 필요합니다."""
    work = atoms.copy()
    work.calc = atoms.calc
    x0 = atoms.get_positions().ravel()
    hessian = np.zeros((x0.size, x0.size))
    for i in range(x0.size):
        for sign in (1, -1):
            x = x0.copy()
            x[i] += sign * DELTA
            work.set_positions(x.reshape(-1, 3))
            hessian[i] -= sign * work.get_forces().ravel().astype(float) / (2 * DELTA)
    return (hessian + hessian.T) / 2


def get_frequencies(atoms):
    """진동수(cm^-1, 허수는 음수)와 가장 낮은 모드의 변위를 구합니다."""
    weight = np.repeat(atoms.get_masses(), 3) ** -0.5
    w, v = np.linalg.eigh(get_hessian(atoms) * weight[:, None] * weight)
    to_cm = units._hbar * 1e10 / np.sqrt(units._e * units._amu) / units.invcm
    return np.sign(w) * np.sqrt(np.abs(w)) * to_cm, (v[:, 0] * weight).reshape(-1, 3)


def main(calc):
    scan = read("scan_path.xyz", ":")
    top = int(np.argmax([f.get_potential_energy() for f in scan]))
    if top in (0, len(scan) - 1):
        raise SystemExit("스캔 최고점이 끝에 있어 TS 추정 구조가 없습니다. Constraint.py를 먼저 확인하세요.")

    ts = scan[top].copy()
    ts.calc = calc
    # 분자를 통째로 옮겨도 힘은 같아야 하므로, 그 차이가 계산기의 수치 오차입니다.
    moved = ts.copy()
    moved.calc = calc
    forces = ts.get_forces().copy()
    moved.translate([0.137, 0.251, 0.389])
    noise = np.abs(moved.get_forces() - forces).max()
    print(f"[0] 힘의 수치 오차 {noise:.1e} eV/Å" + 
          ("  경고: 커서 TS 탐색이 불안정할 수 있습니다." if noise > MAX_NOISE else ""))

    print(f"[1] TS 최적화 (스캔 {top}번 프레임에서 시작)", flush=True)
    # eta 기본값(1e-4 Å)은 단정밀도 힘의 오차를 크게 증폭하므로 키웁니다.
    opt = Sella(ts, order=1, internal=True, eta=ETA, hessian_function=get_hessian, logfile="-")
    converged = opt.run(fmax=FMAX, steps=MAX_STEPS)
    write("ts_opt.xyz", snapshot(ts))
    if not converged:
        raise SystemExit("미수렴: ts_opt.xyz를 TS로 쓰지 마세요.")

    print("[2] 진동수", flush=True)
    freq, mode = get_frequencies(ts)
    print("  가장 낮은 진동수 (cm^-1, 음수 = 허수):", ", ".join(f"{f:.0f}" for f in freq[:4]))

    print("[3] 허수 모드 양쪽으로 내려가 연결 확인", flush=True)
    reactant, product = read("reactant.xyz"), read("product.xyz")
    mode *= 0.15 / np.linalg.norm(mode, axis=1).max()
    found = []
    for tag, sign in (("a", 1), ("b", -1)):
        end = ts.copy()
        end.calc = calc
        end.set_positions(ts.get_positions() + sign * mode)
        if not BFGS(end, logfile=None, maxstep=0.05).run(fmax=0.05, steps=1000):
            print(f"  경고: {tag}쪽 최적화가 미수렴입니다.")
        write(f"ts_side_{tag}.xyz", snapshot(end))
        side = ("반응물" if not any(bond_change(reactant, end)) else
                "생성물" if not any(bond_change(product, end)) else "다른 구조")
        found.append(side)
        drop = (ts.get_potential_energy() - end.get_potential_energy()) * EV_TO_KCAL
        print(f"  {tag}쪽: {side} (TS보다 {drop:.2f} kcal/mol 낮음)")
        if side == "다른 구조":
            print("  반응물과 비교한 결합 변화")
            print_bond_change(reactant, end)

    barrier = (ts.get_potential_energy() - reactant.get_potential_energy()) * EV_TO_KCAL
    good = sorted(found) == ["반응물", "생성물"] and freq[0] < -100
    print(f"\n요약: 장벽 {barrier:.1f} kcal/mol  허수 {freq[0]:.0f} cm^-1  "
          f"연결 {found[0]}-{found[1]}  판정 {'정상' if good else '확인 필요'}")


if __name__ == "__main__":
    from fairchem.core import FAIRChemCalculator
    from fairchem.core.units.mlip_unit import load_predict_unit

    CHECKPOINT = "uma-s-1p2p1.pt"      # 실제 경로로 수정하세요.
    predictor = load_predict_unit(path=CHECKPOINT, device="cuda", inference_settings="multigpu")
    main(FAIRChemCalculator(predictor, task_name="omol"))
