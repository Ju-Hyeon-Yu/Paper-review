# 생성물에서 역방향 스캔을 돌려 생성물과 좌표가 이어지는 반응물을 만드는 스크립트
from ase.io import read, write

from Constraint import (EV_TO_KCAL, FMAX_SCAN, N_STEPS, bond_change,
                        print_bond_change, run_relaxed_scan)


def main(calc):
    reactant, product = read("reactant.xyz"), read("product.xyz")

    # 정방향에서 끊어진 결합만 다시 만듭니다. 생긴 결합이 언제 끊어질지는 포텐셜에 맡깁니다.
    # 끊어진 결합이 없는 반응(단순 결합)이면 생긴 결합을 반응물 거리까지 벌립니다.
    formed, broken = bond_change(reactant, product)
    if not formed and not broken:
        raise SystemExit("반응물과 생성물의 결합이 같습니다. Constraint.py 결과를 먼저 확인하세요.")
    reverse_pairs = [(a + 1, b + 1) for a, b in broken or formed]
    targets = [reactant.get_distance(a - 1, b - 1, mic=True) for a, b in reverse_pairs]

    print("[1] 역방향 scan")
    reverse_traj, energies, _, matched = run_relaxed_scan(
        product, calc, reverse_pairs, targets, N_STEPS, FMAX_SCAN)
    write("reverse_path.xyz", reverse_traj)
    write("reactant_matched.xyz", matched)

    print("[2] 원래 반응물과 비교")
    print_bond_change(reactant, matched)
    diff = (matched.get_potential_energy() - reactant.get_potential_energy()) * EV_TO_KCAL
    print(f"  에너지 차이 {diff:.2f} kcal/mol")
    if any(bond_change(reactant, matched)):
        print("  경고: 원래 반응물로 돌아오지 않았습니다. NEB 전에 구조를 확인하세요.")

    print("[3] 정방향·역방향 최고점 비교 (반응물 기준, 차이가 크면 hysteresis)")
    forward = max(f.get_potential_energy() for f in read("scan_path.xyz", ":"))
    e0 = reactant.get_potential_energy()
    print(f"  정방향 {(forward - e0) * EV_TO_KCAL:.2f}, 역방향 {(energies.max() - e0) * EV_TO_KCAL:.2f} kcal/mol")


if __name__ == "__main__":
    from fairchem.core import FAIRChemCalculator
    from fairchem.core.units.mlip_unit import load_predict_unit

    CHECKPOINT = "uma-s-1p2p1.pt"      # 실제 경로로 수정하세요.
    predictor = load_predict_unit(path=CHECKPOINT, device="cuda", inference_settings="batch")
    main(FAIRChemCalculator(predictor, task_name="omol"))
