# 지정한 원자쌍을 단계적으로 움직이는 relaxed scan으로 생성물과 TS 추정 구조를 만드는 스크립트
import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixBondLengths
from ase.io import read, write
from ase.neighborlist import natural_cutoffs, neighbor_list
from ase.optimize import BFGS

EV_TO_KCAL = 23.0605

# ---------------- 입력 ----------------
INPUT = "initial.xyz"
CHARGE, SPIN = 0, 1                 # spin은 다중도 (singlet = 1)
PAIRS = [(1, 20), (21, 5)]          # 1부터 세는 번호. 예: (금속, 물 O), (물 H, 이탈기 O)
TARGET_DISTS = [2.05, 0.98]         # 각 쌍의 최종 거리 (Å)
N_STEPS = 30
FMAX_SCAN, FMAX_END = 0.05, 0.02    # eV/Å
# --------------------------------------


def get_bonds(atoms, scale=1.2):
    """공유 반지름 합의 scale배보다 가까운 원자쌍을 결합으로 봅니다."""
    i, j = neighbor_list("ij", atoms, natural_cutoffs(atoms, mult=scale))
    return {(int(a), int(b)) for a, b in zip(i, j) if a < b}


def bond_change(before, after):
    """(생긴 결합, 끊어진 결합)을 0부터 세는 번호로 돌려줍니다."""
    b0, b1 = get_bonds(before), get_bonds(after)
    return sorted(b1 - b0), sorted(b0 - b1)


def print_bond_change(before, after):
    formed, broken = bond_change(before, after)
    for title, pairs in (("생성", formed), ("해리", broken)):
        for a, b in pairs:
            print(f"  {title} {before[a].symbol}{a+1}-{before[b].symbol}{b+1}: "
                  f"{before.get_distance(a, b, mic=True):.2f} -> {after.get_distance(a, b, mic=True):.2f} Å")
    if not formed and not broken:
        print("  결합 변화 없음")


def snapshot(atoms):
    """에너지와 힘을 담고 구속은 뺀 복사본을 만듭니다."""
    energy, forces = atoms.get_potential_energy(), atoms.get_forces(apply_constraint=False)
    frame = atoms.copy()
    frame.set_constraint()
    frame.calc = SinglePointCalculator(frame, energy=energy, forces=forces)
    return frame


def relax(atoms, calc, fmax, max_steps=1000):
    """구속 없이 최적화합니다."""
    atoms = atoms.copy()
    atoms.set_constraint()
    atoms.calc = calc
    if not BFGS(atoms, logfile=None).run(fmax=fmax, steps=max_steps):
        print(f"  경고: {max_steps}스텝 안에 fmax={fmax}로 수렴하지 않았습니다.")
    return snapshot(atoms)


def run_relaxed_scan(atoms, calc, pairs, target_dists, n_steps=30, fmax=0.05, max_steps=300):
    """pairs(1부터 세는 번호)를 target_dists까지 선형으로 움직이며 나머지를 최적화합니다."""
    atoms = atoms.copy()
    atoms.set_constraint()
    atoms.calc = calc
    zero_pairs = [(a - 1, b - 1) for a, b in pairs]
    start_dists = [atoms.get_distance(a, b, mic=True) for a, b in zero_pairs]
    for (a, b), d0, d1 in zip(zero_pairs, start_dists, target_dists):
        print(f"  {atoms[a].symbol}{a+1}-{atoms[b].symbol}{b+1}: {d0:.2f} -> {d1:.2f} Å")

    scan_traj = [snapshot(atoms)]
    for step in range(1, n_steps + 1):
        frac = step / n_steps
        dists = [d0 + frac * (d1 - d0) for d0, d1 in zip(start_dists, target_dists)]
        # 원자를 공유하는 쌍도 정확히 유지되도록 구속 하나로 묶습니다.
        atoms.set_constraint(FixBondLengths(zero_pairs, bondlengths=dists))
        atoms.set_positions(atoms.get_positions())      # 새 거리를 바로 적용
        converged = BFGS(atoms, logfile=None).run(fmax=fmax, steps=max_steps)
        scan_traj.append(snapshot(atoms))
        rel = (scan_traj[-1].get_potential_energy() - scan_traj[0].get_potential_energy()) * EV_TO_KCAL
        print(f"  {step:3d}  " + "  ".join(f"{d:5.2f}" for d in dists)
              + f"  {rel:8.2f} kcal/mol" + ("" if converged else "  (미수렴)"))

    energies = np.array([f.get_potential_energy() for f in scan_traj])
    top = int(energies.argmax())
    # 최고점이 양 끝이면 장벽을 지난 것이 아니므로 TS 추정 구조로 쓰지 않습니다.
    ts_guess = scan_traj[top] if 0 < top < n_steps else None
    prod_atoms = relax(atoms, calc, FMAX_END)
    return scan_traj, energies, ts_guess, prod_atoms


def main(calc):
    atoms = read(INPUT)
    atoms.info.update(charge=CHARGE, spin=SPIN)

    print("[1] 반응물 최적화")
    reactant = relax(atoms, calc, FMAX_END)
    write("reactant.xyz", reactant)

    print("[2] relaxed scan")
    scan_traj, energies, ts_guess, product = run_relaxed_scan(
        reactant, calc, PAIRS, TARGET_DISTS, N_STEPS, FMAX_SCAN)
    write("scan_path.xyz", scan_traj)
    write("product.xyz", product)
    if ts_guess is None:
        print("  경고: 최고점이 스캔의 끝에 있어 ts_guess_scan.xyz를 만들지 않았습니다.")
    else:
        write("ts_guess_scan.xyz", ts_guess)

    print("[3] 구속을 푼 생성물의 결합 변화")
    print_bond_change(reactant, product)
    print(f"  스캔 최고점 {(energies.max() - energies[0]) * EV_TO_KCAL:.2f}, "
          f"반응 에너지 {(product.get_potential_energy() - energies[0]) * EV_TO_KCAL:.2f} kcal/mol")


if __name__ == "__main__":
    from fairchem.core import FAIRChemCalculator
    from fairchem.core.units.mlip_unit import load_predict_unit

    CHECKPOINT = "uma-s-1p2p1.pt"      # 실제 경로로 수정하세요.
    predictor = load_predict_unit(path=CHECKPOINT, device="cuda", inference_settings="batch")
    main(FAIRChemCalculator(predictor, task_name="omol"))
