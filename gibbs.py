# 반응물, 중간체, TS, 생성물의 깁스 자유에너지를 구해 비교하는 스크립트 (ts_opt.py 다음에 실행)
import numpy as np
from ase import units
from ase.io import read, write
from sella import Sella

from Constraint import EV_TO_KCAL, bond_change, get_bonds, relax

# ---------------- 입력 ----------------
TEMPERATURE = 298.15        # K
CONCENTRATION = 1.0         # mol/L, 표준 상태의 농도
CUTOFF = 100.0              # cm^-1, 이보다 낮은 진동은 자유 회전으로 부드럽게 전환 (Grimme quasi-RRHO)
SYMMETRY = {"H2O": 2}       # 회전 대칭수, 나머지는 1
FMAX = 0.01                 # eV/Å, 진동수 계산 전 재최적화 기준
DELTA = 0.03                # Å, 진동수용 변위 (힘의 수치 오차 영향을 줄이려고 크게 잡음)
ETA = 0.02                  # Å, Sella가 곡률을 잴 때의 변위
# --------------------------------------

K, H, HBAR, C = units._k, units._hplanck, units._hbar, units._c     # SI 단위
J_TO_EV = 1 / units._e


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


def get_wavenumbers(atoms):
    """병진과 회전을 뺀 진동수(cm^-1, 허수는 음수)를 구합니다."""
    mass = atoms.get_masses()
    x = atoms.get_positions() - atoms.get_center_of_mass()
    rigid = [np.tile(axis, len(atoms)).reshape(-1, 3) for axis in np.eye(3)]
    rigid += [np.cross(axis, x) for axis in np.eye(3)]
    rigid = np.array([(r * np.sqrt(mass)[:, None]).ravel() for r in rigid]).T
    u, s, _ = np.linalg.svd(rigid, full_matrices=True)
    vib = u[:, int((s > 1e-3 * s.max()).sum()):]        # 비선형 분자는 6개, 선형은 5개를 뺍니다.
    weight = np.repeat(mass, 3) ** -0.5
    w = np.linalg.eigvalsh(vib.T @ (get_hessian(atoms) * weight[:, None] * weight) @ vib)
    omega = np.sign(w) * np.sqrt(np.abs(w) * units._e * 1e20 / units._amu)
    return omega / (2 * np.pi * C * 100)


def thermal(atoms, wavenumbers):
    """(영점에너지, 엔탈피 보정, 깁스 보정)을 eV로 돌려줍니다."""
    kt = K * TEMPERATURE
    nu = np.abs(wavenumbers)                            # 작은 허수 진동수는 양수로 봅니다.
    x = H * C * 100 * nu / kt
    zpe = 0.5 * kt * x.sum()
    u_vib = zpe + kt * (x / np.expm1(x)).sum()

    s_harmonic = K * (x / np.expm1(x) - np.log1p(-np.exp(-x)))
    inertia = H / (8 * np.pi ** 2 * C * 100 * nu)       # 낮은 진동을 자유 회전자로 볼 때의 관성모멘트
    inertia = inertia * 1e-44 / (inertia + 1e-44)
    s_rotor = K * (0.5 + 0.5 * np.log(8 * np.pi ** 3 * inertia * kt / H ** 2))
    damping = 1 / (1 + (CUTOFF / nu) ** 4)
    s_vib = (damping * s_harmonic + (1 - damping) * s_rotor).sum()

    mass = atoms.get_masses().sum() * units._amu
    volume = 1 / (CONCENTRATION * 1000 * units._Nav)
    s_trans = K * (np.log((2 * np.pi * mass * kt / H ** 2) ** 1.5 * volume) + 2.5)

    moments = atoms.get_moments_of_inertia() * units._amu * 1e-20
    moments = moments[moments > 1e-3 * moments.max()]
    sigma = SYMMETRY.get(atoms.get_chemical_formula(), 1)
    theta = HBAR ** 2 / (2 * moments * K)
    if len(moments) == 3:
        s_rot, u_rot = K * (np.log(np.sqrt(np.pi * TEMPERATURE ** 3 / theta.prod()) / sigma) + 1.5), 1.5 * kt
    else:
        s_rot, u_rot = K * (np.log(TEMPERATURE / (sigma * theta[0])) + 1), kt

    enthalpy = u_vib + u_rot + 1.5 * kt + kt
    gibbs = enthalpy - TEMPERATURE * (s_vib + s_trans + s_rot)
    return zpe * J_TO_EV, enthalpy * J_TO_EV, gibbs * J_TO_EV


def split(atoms):
    """결합으로 이어진 분자별로 나눕니다."""
    group = list(range(len(atoms)))
    for a, b in get_bonds(atoms):
        old, new = group[b], group[a]
        group = [new if g == old else g for g in group]
    return [atoms[[i for i, g in enumerate(group) if g == name]] for name in dict.fromkeys(group)]


def analyse(atoms, make_calc, is_ts=False):
    """[전자에너지, 영점에너지 포함, 엔탈피, 깁스 자유에너지]를 eV로 구합니다."""
    calc = make_calc(atoms)
    if is_ts:
        atoms = atoms.copy()
        atoms.calc = calc
        opt = Sella(atoms, order=1, internal=True, eta=ETA, hessian_function=get_hessian, logfile=None)
        if not opt.run(fmax=FMAX, steps=100):
            print(f"    경고: TS가 fmax={FMAX}까지 수렴하지 않았습니다.")
    else:
        atoms = relax(atoms, calc, FMAX, max_steps=500)
        atoms.calc = calc
    energy = atoms.get_potential_energy()
    nu = get_wavenumbers(atoms)
    if is_ts:
        print(f"    반응 모드 {nu[0]:.0f} cm^-1 제외")
        nu = nu[1:]
    if (nu < -50).any():
        print(f"    경고: 허수 진동수 {nu[nu < -50].round()} cm^-1 (수치 오차이거나 최적화 부족, 양수로 계산)")
    zpe, enthalpy, gibbs = thermal(atoms, nu)
    return np.array([energy, energy + zpe, energy + enthalpy, energy + gibbs]), atoms


def main(make_calc):
    reactant, ts, product = read("reactant.xyz"), read("ts_opt.xyz"), read("product.xyz")
    states = [("반응물 (가까이 있음)", reactant)]
    for name in ("ts_side_a.xyz", "ts_side_b.xyz"):
        side = read(name)
        if any(bond_change(reactant, side)) and any(bond_change(product, side)):
            states.append(("중간체", side))
    states += [("TS", ts), ("생성물 (가까이 있음)", product)]

    results = {}
    neutral = ts.info.get("charge", 0) == 0 and ts.info.get("spin", 1) == 1
    for label, whole in (("반응물 (분리)", reactant), ("생성물 (분리)", product)):
        parts = split(whole)
        if not neutral or len(parts) == 1:
            print(f"{label}: 분자가 하나로 붙어 있거나 전하·스핀이 있어 건너뜁니다.")
            continue
        total = np.zeros(4)
        for part in parts:
            part.info = {"charge": 0, "spin": 1}
            print(f"{label}: {part.get_chemical_formula()}", flush=True)
            total += analyse(part, make_calc)[0]
        results[label] = total
    for label, atoms in states:
        print(label, flush=True)
        results[label], final = analyse(atoms, make_calc, is_ts=label == "TS")
        write(f"gibbs_{len(results)}.xyz", final)
        if label == "중간체" and not any(bond_change(reactant, final)):
            print("    경고: 재최적화하니 반응물로 돌아갔습니다. 독립된 중간체가 아닙니다.")

    order = ["반응물 (분리)"] + [s[0] for s in states] + ["생성물 (분리)"]
    order = [name for name in order if name in results]
    zero = results[order[0]]
    print(f"\n{TEMPERATURE} K, {CONCENTRATION} mol/L, 기준: {order[0]} (kcal/mol)")
    print("      ΔE    ΔE+ZPE      ΔH      ΔG   상태")
    for name in order:
        print("".join(f"{v:8.1f}" for v in (results[name] - zero) * EV_TO_KCAL) + f"   {name}")

    before = order[:order.index("TS")]
    lowest = min(before, key=lambda name: results[name][3])
    barrier = (results["TS"] - results[lowest]) * EV_TO_KCAL
    final = (results[order[-1]] - zero) * EV_TO_KCAL
    print(f"\n요약: ΔG‡ {barrier[3]:.1f} (ΔE‡ {barrier[0]:.1f}, 기준 {lowest})  반응 ΔG {final[3]:.1f} kcal/mol")


if __name__ == "__main__":
    from fairchem.core import FAIRChemCalculator
    from fairchem.core.units.mlip_unit import load_predict_unit

    CHECKPOINT = "uma-s-1p2p1.pt"      # 실제 경로로 수정하세요.
    loaded = {}

    def make_calc(atoms):
        """multigpu 모드는 처음 계산한 조성만 받으므로 조성마다 모델을 따로 불러옵니다."""
        formula = atoms.get_chemical_formula()
        if formula not in loaded:
            predictor = load_predict_unit(path=CHECKPOINT, device="cuda", inference_settings="multigpu")
            loaded[formula] = FAIRChemCalculator(predictor, task_name="omol")
        return loaded[formula]

    main(make_calc)
