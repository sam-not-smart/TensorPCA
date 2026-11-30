"""Small full-spectrum single-spike study using the shared JavaScript operator.

Run from any directory: python applications/multispike/run_single_spike_pilot.py
Dependencies: NumPy, Matplotlib and Node.js. No datasets are modified.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import time

# Keep this tiny dense diagnostic predictable on machines with many BLAS threads.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
PROTOCOL = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))


def core_call(action, n, level, **payload):
    result = subprocess.run(
        ["node", str(HERE / "core_bridge.cjs")],
        input=json.dumps(dict(action=action, dimension=n, level=level, **payload)).encode(),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
    )
    return np.frombuffer(result.stdout, dtype="<f8").copy()


def channel_setup(n, level):
    states = list(itertools.combinations(range(n), level))
    lower = list(itertools.combinations(range(n), level - 1))
    lower_lookup = {r: i for i, r in enumerate(lower)}
    rows, modes, indices = [], [], []
    for j, state in enumerate(states):
        for a in state:
            rows.append(lower_lookup[tuple(x for x in state if x != a)])
            modes.append(a)
            indices.append(j)
    return len(lower), np.array(rows), np.array(modes), np.array(indices)


def rdm(vectors, setup, n, level):
    """One-particle channel of the uniform mixture of orthonormal columns."""
    if vectors.ndim == 1:
        vectors = vectors[:, None]
    lower_size, rows, modes, indices = setup
    a = np.zeros((lower_size, n, vectors.shape[1]))
    a[rows, modes, :] = vectors[indices, :]
    rho = np.einsum("rik,rjk->ij", a, a, optimize=True) / (level * vectors.shape[1])
    assert abs(np.trace(rho) - 1) < 1e-9
    assert np.linalg.eigvalsh(rho)[0] > -1e-9
    return rho


def eigen_groups(values):
    # Values are descending. Grouping is only for numerical degeneracy, not inference.
    tolerance = 1e-8 * max(float(np.max(np.abs(values))), 1e-12)
    bounds = [0]
    for i in range(1, len(values)):
        if abs(values[i] - values[bounds[-1]]) > tolerance:
            bounds.append(i)
    bounds.append(len(values))
    return [slice(a, b) for a, b in zip(bounds[:-1], bounds[1:])]


def summarize_rdm(rho, u, include_matrix=False):
    out = dict(eigenvalues=np.linalg.eigvalsh(rho)[::-1].tolist(),
               planted_mass=float(u @ rho @ u), trace=float(np.trace(rho)))
    if include_matrix:
        out["matrix"] = rho.tolist()
    return out


def shapes(n, seed):
    rng = np.random.default_rng(seed)
    entries = [("flat_12", np.ones(n)),
               ("signed_flat_12", np.where(np.arange(n) % 2, -1., 1.)),
               ("coordinate_contrast_2", np.r_[2., np.ones(n-1)]),
               ("coordinate_contrast_4", np.r_[4., np.ones(n-1)]),
               ("gaussian_dense", rng.normal(size=n))]
    for support in [8, 6, 4]:
        name = f"flat_support_{support}" + ("_boundary" if support == 4 else "")
        entries.append((name, np.r_[np.ones(support), np.zeros(n-support)]))
    return [(name, u / np.linalg.norm(u)) for name, u in entries]


def johnson_spectrum(n, level, coefficient):
    # J_1^2 = ell(n-ell)I + (n-2)J_1 + 4J_2, independent check of K.
    values = []
    for j in range(min(level, n-level) + 1):
        theta = (level-j)*(n-level-j)-j
        value = coefficient * (theta*theta - (n-2)*theta - level*(n-level))/4
        multiplicity = math.comb(n, j) - (math.comb(n, j-1) if j else 0)
        values.extend([value] * multiplicity)
    return np.sort(values)[::-1]


def main():
    start = time.perf_counter()
    n = PROTOCOL["dimension"]
    quartets = np.array(list(itertools.combinations(range(n), 4)))
    cases = []
    checks = dict(shared_channel_max_error=0., maximum_eigen_residual=0.,
                  flat_spectrum_max_error=0., flat_top_rdm_max_error=0.,
                  amplitude_scaling_max_error=0.)
    for level in PROTOCOL["levels"]:
        setup = channel_setup(n, level)
        dimension = math.comb(n, level)
        for name, u in shapes(n, PROTOCOL["seed"]):
            raw_pattern = np.prod(u[quartets], axis=1)
            raw_norm = float(np.linalg.norm(raw_pattern))
            coefficients = raw_pattern / raw_norm
            k = core_call("matrix", n, level, coefficients=coefficients.tolist()).reshape(dimension, dimension)
            assert np.max(np.abs(k-k.T)) < 1e-12
            assert abs(np.trace(k)) < 1e-10
            expected_frobenius = 6 * math.comb(n-4, level-2)
            assert abs(np.sum(k*k)-expected_frobenius) < 1e-8 * expected_frobenius
            values, vectors = np.linalg.eigh(k)
            values, vectors = values[::-1], vectors[:, ::-1]
            residual = float(np.max(np.linalg.norm(k @ vectors - vectors*values, axis=0)))
            assert residual < 1e-8 * max(1., np.max(np.abs(values)))
            checks["maximum_eigen_residual"] = max(checks["maximum_eigen_residual"], residual)
            groups = []
            for block in eigen_groups(values):
                rho = rdm(vectors[:, block], setup, n, level)
                groups.append(dict(eigenvalue=float(np.mean(values[block])),
                                   relative_to_top=float(np.mean(values[block])/values[0]),
                                   multiplicity=block.stop-block.start,
                                   rdm=summarize_rdm(rho, u)))
            top_block = eigen_groups(values)[0]
            top_rho = rdm(vectors[:, top_block], setup, n, level)
            bands = []
            for fraction in PROTOCOL["spectral_readouts"]["noiseless_exploratory_bands"]:
                indices = np.flatnonzero(values > max(fraction*values[0], 1e-10*values[0]))
                rho = rdm(vectors[:, indices], setup, n, level)
                bands.append(dict(relative_cutoff=fraction, dimension=len(indices),
                                  rdm=summarize_rdm(rho, u, include_matrix=True)))
            # Cross-check the independently batched channel against the shared core.
            test_vector = vectors[:, 0]
            shared_rho = core_call("density", n, level, vector=test_vector.tolist()).reshape(n,n)
            channel_error = float(np.max(np.abs(shared_rho-rdm(test_vector, setup,n,level))))
            assert channel_error < 1e-10
            checks["shared_channel_max_error"] = max(checks["shared_channel_max_error"], channel_error)
            if name == "flat_12":
                expected = johnson_spectrum(n, level, coefficients[0])
                error = float(np.max(np.abs(values-expected)))
                assert error < 1e-9
                checks["flat_spectrum_max_error"] = max(checks["flat_spectrum_max_error"], error)
                expected_rho = (n-level)/(n-1)*np.outer(u,u) + (level-1)/(n*(n-1))*np.eye(n)
                error = float(np.max(np.abs(top_rho-expected_rho)))
                assert error < 1e-9
                checks["flat_top_rdm_max_error"] = max(checks["flat_top_rdm_max_error"], error)
                doubled = core_call("matrix", n, level, coefficients=(2*coefficients).tolist()).reshape(dimension,dimension)
                scale_error = float(np.max(np.abs(doubled-2*k)))
                assert scale_error < 1e-12
                checks["amplitude_scaling_max_error"] = max(checks["amplitude_scaling_max_error"], scale_error)
            cases.append(dict(shape=name, level=level, dimension=dimension, direction=u.tolist(),
                              raw_product_pattern_norm=raw_norm, coefficient_norm=float(np.linalg.norm(coefficients)),
                              spectrum=values.tolist(), eigenvalue_groups=groups,
                              maximum_eigen_residual=residual, top_eigenspace_rdm=summarize_rdm(top_rho,u,True),
                              diagnostic_uniform_bands=bands))
            print(f"level={level} shape={name}: {len(groups)} eigenvalue groups; top multiplicity={groups[0]['multiplicity']}", flush=True)
    sign_errors = []
    for level in PROTOCOL["levels"]:
        flat = next(x for x in cases if x["level"] == level and x["shape"] == "flat_12")
        signed = next(x for x in cases if x["level"] == level and x["shape"] == "signed_flat_12")
        sign_errors.append(float(np.max(np.abs(np.array(flat["spectrum"])-signed["spectrum"]))))
    checks["sign_flip_spectrum_max_error"] = max(sign_errors)
    assert max(sign_errors) < 1e-9
    outdir = HERE / "results"
    outdir.mkdir(exist_ok=True)
    sources = [HERE / "protocol.json", HERE / "core_bridge.cjs", Path(__file__).resolve(), REPO / "src/kikuchi.cjs"]
    result = dict(scope="16 noiseless spectra; no noisy, multispike, or quantum-circuit runs",
                  dimension=n, levels=PROTOCOL["levels"], seed=PROTOCOL["seed"],
                  numpy_version=np.__version__,
                  source_sha256={str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                  validation=checks, elapsed_seconds=time.perf_counter()-start, cases=cases)
    (outdir / "single_spike_pilot.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    plot_results(cases, outdir)
    write_report(result, outdir)
    print(json.dumps(dict(validation=checks, elapsed_seconds=result["elapsed_seconds"])), flush=True)


def plot_results(cases, outdir):
    names = ["flat_12", "coordinate_contrast_4", "gaussian_dense", "flat_support_6"]
    labels = ["Equal magnitudes", "One coordinate x4", "Gaussian direction", "Six active coordinates"]
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.5))
    for row, level in enumerate(PROTOCOL["levels"]):
        for name, label, color in zip(names, labels, colors):
            case = next(x for x in cases if x["shape"] == name and x["level"] == level)
            vals = np.array(case["spectrum"])
            axes[row,0].plot(np.linspace(0,1,len(vals)), vals/vals[0], color=color, label=label, lw=1.8)
            eig = case["top_eigenspace_rdm"]["eigenvalues"]
            axes[row,1].plot(np.arange(1,len(eig)+1),eig,marker="o",ms=3,color=color,label=label,lw=1.4)
        axes[row,0].axhline(0,color="0.7",lw=.7)
        axes[row,0].set(title=f"Kikuchi spectrum, level {level}",xlabel="Fractional eigenvalue rank",ylabel="Eigenvalue / largest eigenvalue")
        axes[row,1].set(title=f"Top-eigenspace RDM, level {level}",xlabel="RDM eigenvalue rank",ylabel="RDM eigenvalue",xticks=[1,3,6,9,12])
        axes[row,1].axhline(1/PROTOCOL["dimension"], color="0.65",ls="--",lw=.8)
        for axis in axes[row]:
            axis.spines[["top","right"]].set_visible(False)
    axes[0,0].legend(frameon=False,fontsize=8)
    fig.suptitle("One planted spike can produce many spectral modes",fontsize=14)
    fig.text(.5,.012,"Noiseless distinct-index order-four tensors; n=12; equal observed signal norm. A degenerate top eigenspace is averaged.",ha="center",fontsize=8)
    fig.tight_layout(rect=[0,.035,1,.95])
    fig.savefig(outdir / "single_spike_spectra.png",dpi=160)
    plt.close(fig)


def write_report(result, outdir):
    lines = ["# Single-spike spectrum pilot", "",
             "Executed a limited noiseless diagnostic: eight deterministic single-spike shapes, two Kikuchi levels, n=12. This is not a noisy recovery benchmark or a quantum-circuit experiment.", "",
             "All actual distinct-index coefficient vectors have norm one. Full matrices come from the shared JavaScript core; NumPy computes every eigenpair, including multiplicities. RDMs of degenerate eigenspaces are averaged to avoid arbitrary basis choices.", "",
             "## Equal-magnitude single spike", "",
             "The table gives eigenvalues divided by the top eigenvalue. Planted mass is u^T rho u for the uniform mixture within each eigenspace; it is not an individual component-count estimate.", "",
             "| Level | Relative eigenvalue | Multiplicity | RDM planted mass |", "|---|---:|---:|---:|"]
    for case in result["cases"]:
        if case["shape"] == "flat_12":
            for group in case["eigenvalue_groups"]:
                lines.append(f"| {case['level']} | {group['relative_to_top']:.6f} | {group['multiplicity']} | {group['rdm']['planted_mass']:.6f} |")
    lines += ["", "## Shape exploration", "",
              "Group counts use a numerical degeneracy tolerance, not a statistical signal threshold. Support four is an intentional identifiability boundary: a single nonzero observed quartet cannot determine all coordinate signs and magnitudes.", "",
              "| Shape | Level | Distinct eigenvalue groups | Top multiplicity | Top-group RDM leading eigenvalue | Top-group planted mass |", "|---|---:|---:|---:|---:|---:|"]
    for case in result["cases"]:
        lines.append(f"| {case['shape']} | {case['level']} | {len(case['eigenvalue_groups'])} | {case['eigenvalue_groups'][0]['multiplicity']} | {case['top_eigenspace_rdm']['eigenvalues'][0]:.6f} | {case['top_eigenspace_rdm']['planted_mass']:.6f} |")
    lines += ["", "## Band-selection diagnostic", "",
              "These relative cutoffs are exploratory only. The noisy study will use independently null-calibrated cutoffs. A uniform mixture over a band is different from projecting and conditioning a particular guide state.", "",
              "| Level | Relative cutoff (strict) | Accepted dimension | RDM planted mass |", "|---|---:|---:|---:|"]
    for case in result["cases"]:
        if case["shape"] == "flat_12":
            for band in case["diagnostic_uniform_bands"]:
                lines.append(f"| {case['level']} | {band['relative_cutoff']:.1f} | {band['dimension']} | {band['rdm']['planted_mass']:.6f} |")
    lines += ["", "## Interpretation", "",
              "- One rank-one planted tensor produces many nonzero, positive and negative Kikuchi eigenvalues. Eigenvalue counts cannot be read as spike counts.",
              "- Equal coordinate magnitudes produce large degeneracies. Sign flips at fixed magnitudes preserve eigenvalues exactly, while changing magnitudes or support can split groups and change information content.",
              "- Even the flat single spike has a mixed one-particle RDM: its top-eigenvector RDM has leading eigenvalue (n-level+1)/n and n-1 background eigenvalues (level-1)/(n*(n-1)).",
              "- Averaging every positive-energy mode can dilute planted information. The band and guide must be evaluated separately.",
              "- The four-coordinate case probes information discarded by the distinct-index representation; it is not evidence of general rank-one recovery failure in a full tensor model.",
              "- Noisy single-spike controls and all two-spike sweeps remain proposed in protocol.json; no transition boundary or speedup is inferred here.", "",
              "## Numerical validation", "",
              "Checked shared-core RDM agreement, analytic Johnson spectra and flat-spike RDMs, full eigen residuals, symmetry, trace, Frobenius norm, RDM positivity, sign-flip isospectrality and scalar-amplitude linearity.", "", "```json", json.dumps(result["validation"],indent=2), "```", "",
              "![Spectra and RDMs](single_spike_spectra.png)", "",
              "Full spectra, eigenspace RDM summaries, matrices for the exploratory bands, source hashes and numerical diagnostics are saved in single_spike_pilot.json.", ""]
    (outdir / "SINGLE_SPIKE_PILOT.md").write_text("\n".join(lines),encoding="utf-8")


if __name__ == "__main__":
    main()
