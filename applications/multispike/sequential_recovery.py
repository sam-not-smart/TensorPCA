"""Classical emulation of guided Kikuchi filtering and multispike span recovery."""

from functools import lru_cache
from itertools import combinations
from math import sqrt

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from run_single_spike_pilot import channel_setup, core_call


def compress(tensor, basis):
    return np.einsum("ijkl,ia,jb,kc,ld->abcd", tensor, basis, basis, basis, basis,
                     optimize=True)


def gaussian_views(tensor, noise_sigma, count, rng):
    """Create independent equal-variance views in the ordered i.i.d. Gaussian model."""
    draws = rng.normal(scale=sqrt(count) * noise_sigma, size=(count,) + tensor.shape)
    return tensor + draws - draws.mean(axis=0)


@lru_cache(maxsize=None)
def symmetric_basis(d):
    """Ordered-to-occupation embedding for the tiny full bosonic endgame."""
    labels = np.indices((d,) * 4).reshape(4, -1).T
    _, columns, multiplicities = np.unique(np.sort(labels, axis=1), axis=0,
                                           return_inverse=True, return_counts=True)
    basis = np.zeros((d**4, len(multiplicities)))
    basis[np.arange(len(labels)), columns] = 1 / np.sqrt(multiplicities[columns])
    return basis


def symmetry_average(tensor):
    from itertools import permutations

    return sum(tensor.transpose(order) for order in permutations(range(4))) / 24


def lifted_problem(hamiltonian, guide):
    """At level four the proposed guide uses one four-register tensor state."""
    d = hamiltonian.shape[0]
    hamiltonian = symmetry_average(hamiltonian)
    if d >= 6:
        quartets = np.array(list(combinations(range(d), 4)))
        indices = tuple(quartets.T)
        input_coefficients = hamiltonian[indices] / 3  # 4 / (4*3)
        size = len(quartets)
        matrix = core_call("matrix", d, 4, coefficients=input_coefficients.tolist())
        projected = sqrt(24) * symmetry_average(guide)[indices]
        return matrix.reshape(size, size), projected, "distinct_index"

    # Fewer than six modes leave no two-index replacement on the level-four
    # distinct slice. In this finite-size case keep all symmetric occupations.
    basis = symmetric_basis(d)
    paired_basis = basis.reshape(d*d, d*d, -1)
    pair_operator = hamiltonian.reshape(d*d, d*d)
    applied = np.einsum("ij,jkl->ikl", pair_operator, paired_basis)
    matrix = basis.T @ applied.reshape(basis.shape)
    return matrix, basis.T @ guide.ravel(), "full_bosonic"


def one_particle(state, d, kind):
    if kind == "distinct_index":
        lower, rows, modes, indices = channel_setup(d, 4)
        amplitudes = np.zeros((d, lower), dtype=state.dtype)
        amplitudes[modes, rows] = state[indices] / 2
    else:
        amplitudes = (symmetric_basis(d) @ state).reshape(d, -1)
    rho = (amplitudes @ amplitudes.conj().T).real
    if not np.isclose(np.trace(rho), 1, atol=1e-9):
        raise ArithmeticError("One-particle density matrix lost unit trace")
    return rho


def filtered_density(hamiltonian, guide, cutoff_fraction, signed):
    matrix, lifted_guide, kind = lifted_problem(hamiltonian, guide)
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2)
    sign = -1 if signed and abs(values[0]) > abs(values[-1]) else 1
    energies = sign * values
    peak = float(energies.max())
    if peak <= 0:
        raise ArithmeticError("Hamiltonian has no positive energy in the chosen band")
    accepted = energies >= cutoff_fraction * peak
    frame = vectors[:, accepted]
    coefficients = frame.T @ lifted_guide
    mass = float(np.linalg.norm(coefficients)**2)
    guide_norm_squared = float(np.linalg.norm(guide)**2)
    if guide_norm_squared == 0 or mass <= 1e-24 * guide_norm_squared:
        raise ArithmeticError("Guide has negligible overlap with the energy band")
    state = frame @ coefficients / sqrt(mass)
    density = one_particle(state, hamiltonian.shape[0], kind)
    diagnostics = {
        "lift": kind,
        "lift_dimension": len(values),
        "spectral_sign": sign,
        "band_dimension": int(accepted.sum()),
        "max_signed_energy": peak,
        "accepted_signed_energy": float(np.dot(abs(coefficients)**2, energies[accepted]) / mass),
        "joint_acceptance": mass / guide_norm_squared,
        "lifted_guide_acceptance": mass / float(np.linalg.norm(lifted_guide)**2),
    }
    return density, diagnostics


def sequential_span(round_views, rank, count, seed, cutoff_fraction=0.6,
                    signed=False, identity_density=False, imaginary_sigma=0.0):
    """Use an RDM to contract a third tensor view and deflate the resulting direction."""
    if not 1 <= count <= rank or len(round_views) < count:
        raise ValueError("Expected one view triple per requested direction")
    rng = np.random.default_rng(seed)
    remaining = np.eye(rank)
    directions, rounds = [], []
    for j in range(count):
        d = remaining.shape[1]
        if d == 1:
            directions.append(remaining[:, 0])
            rounds.append({"remaining_dimension": 1, "lift": "last_complement"})
            break

        rotation, triangular = np.linalg.qr(rng.normal(size=(d, d)))
        rotation *= np.sign(np.diag(triangular))
        rotated = remaining @ rotation
        hamiltonian, guide, extraction = round_views[j]
        if identity_density:
            density, info = np.eye(d) / d, {"lift": "identity_density"}
        else:
            projected_guide = compress(guide, rotated)
            if imaginary_sigma:
                projected_guide = projected_guide + 1j * rng.normal(
                    scale=imaginary_sigma, size=projected_guide.shape)
            density, info = filtered_density(compress(hamiltonian, rotated), projected_guide,
                                             cutoff_fraction, signed)
        contracted = np.einsum("ijkl,kl->ij", compress(extraction, rotated), density)
        values, vectors = np.linalg.eigh((contracted + contracted.T) / 2)
        selected = int(np.argmax(abs(values))) if signed else len(values) - 1
        direction = vectors[:, selected]
        directions.append(rotated @ direction)
        remaining = rotated @ np.linalg.qr(direction[:, None], mode="complete")[0][:, 1:]
        rounds.append(dict(info, remaining_dimension=d,
                           contraction_eigenvalue=float(values[selected]),
                           density_top=float(np.linalg.eigvalsh(density)[-1])))
    frame = np.column_stack(directions)
    if not np.allclose(frame.T @ frame, np.eye(count), atol=1e-10):
        raise ArithmeticError("Sequential span lost orthogonality")
    return frame, rounds


def fit_spikes(tensor, frame, signed=False):
    """Fit unit CP directions inside the frame using the reserved full tensor."""
    target = symmetry_average(compress(tensor, frame))
    scale = float(np.linalg.norm(target))
    if scale == 0:
        raise ValueError("The fit tensor has zero energy in the recovered span")
    target /= scale
    rank = frame.shape[1]

    def objective(parameters):
        raw = parameters[:rank**2].reshape(rank, rank)
        lengths = np.linalg.norm(raw, axis=0)
        unit = raw / np.maximum(lengths, 1e-15)
        weights = parameters[rank**2:]
        gram = unit.T @ unit
        partial = np.einsum("ijkl,ja,ka,la->ia", target, unit, unit, unit, optimize=True)
        signal = np.sum(partial * unit, axis=0)
        weight_grad = gram**4 @ weights - signal
        direction_grad = 4 * (unit @ (weights[:, None] * gram**3) - partial) * weights
        raw_grad = direction_grad - unit * np.sum(unit * direction_grad, axis=0)
        raw_grad /= np.maximum(lengths, 1e-15)
        loss = (1 + weights @ (weight_grad - signal)) / 2
        return loss, np.r_[raw_grad.ravel(), weight_grad]

    starts = [np.eye(rank)]
    if not signed:
        # In the positive, well-conditioned model, an identity contraction
        # supplies the whitening matrix for simultaneous diagonalization.
        metric = np.einsum("ijkk->ij", target)
        values, vectors = np.linalg.eigh(metric)
        if values[0] > 1e-10 * values[-1]:
            inv_root = (vectors / np.sqrt(values)) @ vectors.T
            root = (vectors * np.sqrt(values)) @ vectors.T
            probe = np.random.default_rng(193).normal(size=rank)
            contracted = np.einsum("ijkl,k,l->ij", target, probe, probe)
            _, axes = np.linalg.eigh(inv_root @ contracted @ inv_root)
            directions = root @ axes
            starts.append(directions / np.linalg.norm(directions, axis=0))

    def initialized(directions):
        patterns = np.einsum("ia,ja,ka,la->ijkla", directions, directions, directions,
                             directions).reshape(-1, rank)
        weights = np.linalg.lstsq(patterns, target.ravel(), rcond=1e-10)[0]
        return np.r_[directions.ravel(), weights if signed else np.maximum(weights, 0)]

    initial = min(map(initialized, starts), key=lambda params: objective(params)[0])
    bounds = None if signed else [(None, None)] * rank**2 + [(0, None)] * rank
    solved = minimize(objective, initial, jac=True, method="L-BFGS-B", bounds=bounds,
                      options={"maxiter": 250, "ftol": 1e-12, "gtol": 1e-8})
    columns = solved.x[:rank**2].reshape(rank, rank)
    directions = frame @ (columns / np.linalg.norm(columns, axis=0))
    return directions, {
        "weights": (scale * solved.x[rank**2:]).tolist(),
        "residual_fraction": max(0., float(2 * solved.fun)),
        "initial_residual_fraction": float(2 * objective(initial)[0]),
        "min_singular_value": float(np.linalg.svd(directions, compute_uv=False)[-1]),
        "optimizer_converged": bool(solved.success),
        "optimizer_message": str(solved.message),
        "iterations": int(solved.nit),
    }


def fit_orthogonal_spikes(tensor, frame):
    """Signed, orthogonal least-squares fit for the whitened EEG comparison."""
    target = symmetry_average(compress(tensor, frame))
    scale_squared = float(np.linalg.norm(target)**2)
    if scale_squared == 0:
        raise ValueError("The fit tensor has zero energy in the recovered span")
    fitted = frame.copy()
    rank = fitted.shape[1]
    diagonal = (np.arange(rank),)*4
    captured = float(np.sum(target[diagonal]**2))
    initial = captured
    spacing = np.pi / 32
    grid = np.arange(-8, 8) * spacing

    for sweep in range(30):
        before = captured
        for p, q in combinations(range(rank), 2):
            a, b, c, d, e = (target[(p,)*(4-j) + (q,)*j] for j in range(5))

            def pair_loss(angle):
                x, y = np.cos(angle), np.sin(angle)
                common = (a+e)*(x**4+y**4)/2 + 6*c*x*x*y*y + 2*(b-d)*x*y*(x*x-y*y)
                difference = (a-e)*(x*x-y*y)/2 + 2*(b+d)*x*y
                return -2 * (common**2 + difference**2)

            coarse = grid[np.argmin(pair_loss(grid))]
            step = minimize_scalar(pair_loss, bounds=(coarse-spacing, coarse+spacing),
                                   method="bounded", options={"xatol": 1e-9})
            if pair_loss(0) - step.fun <= 1e-14 * scale_squared:
                continue
            x, y = np.cos(step.x), np.sin(step.x)
            rotation = np.array([[x, -y], [y, x]])
            for axis in range(4):
                front = np.moveaxis(target, axis, 0)
                front[[p, q]] = np.tensordot(rotation.T, front[[p, q]], axes=1)
            fitted[:, [p, q]] = fitted[:, [p, q]] @ rotation
        captured = float(np.sum(target[diagonal]**2))
        if captured < before - 1e-10 * scale_squared:
            raise ArithmeticError("Orthogonal tensor fit decreased its objective")
        if captured - before <= 1e-10 * scale_squared:
            break
    if not np.allclose(fitted.T @ fitted, np.eye(rank), atol=1e-9):
        raise ArithmeticError("Orthogonal tensor fit lost orthogonality")
    return fitted, {"weights": target[diagonal].tolist(),
                    "initial_residual_fraction": 1 - initial / scale_squared,
                    "residual_fraction": 1 - captured / scale_squared,
                    "sweeps": sweep + 1, "converged": bool(captured-before <= 1e-10 * scale_squared)}
