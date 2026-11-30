"""Evaluate sequential Kikuchi span recovery on the saved jo74 split."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.io import loadmat
from threadpoolctl import threadpool_limits

from sequential_recovery import fit_orthogonal_spikes, fit_spikes, gaussian_views, sequential_span


HERE = Path(__file__).resolve().parent
DEFAULT_EEG = HERE.parents[2] / "eeg-replication"
SEEDS = (90210, 90211, 90212)
METHODS = ("epoch_views", "round_disjoint", "pooled", "identity_contraction")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def synthetic_check(match):
    cases = []
    for i, overlap in enumerate((0., .6, .9, .97)):
        rng = np.random.default_rng(1712 + i)
        orthogonal = np.linalg.qr(rng.normal(size=(12, 2)))[0]
        u, w = orthogonal.T
        v = overlap * u + np.sqrt(1 - overlap**2) * w
        components = np.column_stack([u, v])
        signal = 16 * np.einsum("ia,ja,ka,la->ijkl", components, components,
                                components, components)
        for sigma in (0., .08):
            observed = signal + rng.normal(scale=sigma, size=signal.shape)
            views = gaussian_views(observed, sigma, 7, rng)
            frame, rounds = sequential_span(views[:6].reshape(2, 3, *signal.shape),
                                            12, 2, 1750 + i, imaginary_sigma=np.sqrt(7)*sigma)
            fitted, fit = fit_spikes(views[-1], frame)
            span_cosines = np.linalg.svd(orthogonal.T @ frame, compute_uv=False)
            cases.append({"overlap": overlap, "entry_noise_sigma": sigma,
                          "min_span_cosine": float(span_cosines[-1]),
                          "fitted_match": match(components, fitted), "fit": fit,
                          "rounds": rounds})
    if min(min(x["fitted_match"]["cosines"]) for x in cases
           if x["entry_noise_sigma"] == 0) < .999:
        raise ArithmeticError("Noiseless synthetic validation missed a planted direction")
    return cases


def score(directions, jade, test_samples, full_train, full_test, match, transfer):
    pairing = match(jade, directions)
    reference, candidate = test_samples @ jade, test_samples @ directions
    correlations = [
        float(abs(np.corrcoef(reference[:, i], candidate[:, j])[0, 1]))
        for i, j in zip(pairing["reference_indices"], pairing["recovered_indices"])
    ]
    return {
        "JADE_match": pairing,
        "count_above_0p90": sum(x > .9 for x in pairing["cosines"]),
        "mean_heldout_score_correlation": float(np.mean(correlations)),
        "heldout_tensor_fraction": transfer(full_train, full_test, directions, False)[
            "fixed_training_amplitude_explained_fraction"],
    }


def evaluate(eeg_root, out):
    sys.path.insert(0, str(eeg_root / "neural-ica-kikuchi"))
    from methods import fourth, match, tensor_transfer

    archive = eeg_root / "results" / "jo74_arrays.npz"
    original_results = eeg_root / "results" / "jo74.json"
    source = eeg_root / "neural-ica-kikuchi" / "sources" / "jo74.set"
    reference = json.loads(original_results.read_text(encoding="utf-8"))
    source_hash = sha256(source)
    if source_hash != reference["source"]["recording"]["sha256"]:
        raise ValueError("Raw recording differs from the original replication")
    data = loadmat(source, simplify_cells=True)["EEG"]["data"]
    train_ids = np.asarray(reference["train_epochs_zero_based"])
    test_ids = np.asarray(reference["test_epochs_zero_based"])
    if np.intersect1d(train_ids, test_ids).size:
        raise ValueError("Original train and test epochs overlap")
    train = data[:, :, train_ids].transpose(2, 1, 0).astype(float)
    test = data[:, :, test_ids].transpose(2, 1, 0).astype(float)
    eyes = reference["eye_indices_zero_based"]
    scalp = [i for i in range(train.shape[-1]) if i not in eyes]
    report = {
        "subject": "jo74", "source_sha256": source_hash,
        "original_result_sha256": sha256(original_results),
        "original_arrays_sha256": sha256(archive),
        "source_files_sha256": {p.name: sha256(p) for p in
                                (Path(__file__), HERE / "sequential_recovery.py",
                                 HERE / "core_bridge.cjs", HERE.parents[1] / "src" / "kikuchi.cjs")},
        "train_epoch_count": len(train_ids), "test_epoch_count": len(test_ids),
        "rotation_and_split_seeds": list(SEEDS), "cutoff_fraction": .6, "level": 4,
        "software": {"numpy": np.__version__, "python": sys.version.split()[0]},
        "synthetic": synthetic_check(match), "arms": {},
    }
    saved = {}
    with np.load(archive) as original:
        for arm in ("original", "eog_control"):
            prefix = arm + "_"
            def get(name):
                return original[prefix + name]

            def whiten(samples):
                if arm == "eog_control":
                    samples = (samples[..., scalp] - get("scalp_mean")
                               - (samples[..., eyes] - get("eye_mean")) @ get("eog_regression"))
                return (samples - get("train_mean")) @ get("whitening")

            z_train, z_test = whiten(train), whiten(test)
            samples = z_test.reshape(-1, z_test.shape[-1])
            full_train, full_test, jade = (get(name) for name in ("c_train", "c_test", "JADE"))
            dimension = jade.shape[0]
            jade_strength = np.einsum("ijkl,ia,ja,ka,la->a", full_train, jade, jade, jade,
                                      jade, optimize=True)
            strongest = np.argsort(-abs(jade_strength))[:4]
            reference_span = jade[:, strongest]
            for z, expected in ((z_train, full_train), (z_test, full_test)):
                if not np.allclose(fourth(z.reshape(-1, dimension)), expected, atol=2e-9):
                    raise ArithmeticError(f"{arm} does not reproduce the archived cumulant")
            result = {"baselines": {
                method: score(get(method), jade, samples, full_train, full_test, match, tensor_transfer)
                for method in ("JADE", "PCA", "tanh_ICA", "sequential_bosonic_l4")
            }, "rank_four_reference_JADE_indices": strongest.tolist(), "runs": []}
            for method, baseline in result["baselines"].items():
                previous = reference["arms"][arm]["methods"][method]
                expected = [previous["JADE_whitened_direction_match"]["mean_cosine"],
                            previous["mean_heldout_source_correlation"],
                            previous["fixed_full_tensor_transfer"][
                                "fixed_training_amplitude_explained_fraction"]]
                actual = [baseline["JADE_match"]["mean_cosine"],
                          baseline["mean_heldout_score_correlation"],
                          baseline["heldout_tensor_fraction"]]
                if not np.allclose(actual, expected, atol=2e-9):
                    raise ArithmeticError(f"Archived {arm} {method} baseline did not reproduce")
            directly_fitted, direct_info = fit_orthogonal_spikes(full_train, np.eye(dimension))
            result["direct_orthogonal_fit"] = score(directly_fitted, jade, samples, full_train,
                                                    full_test, match, tensor_transfer)
            result["direct_orthogonal_fit_info"] = direct_info
            saved[prefix + "direct_orthogonal_fit"] = directly_fitted
            report["arms"][arm] = result
            for seed in SEEDS:
                order = np.random.default_rng(seed).permutation(len(z_train))
                # Reserve a common fit view, then subdivide the same remaining epochs.
                groups = np.array_split(order, 4)
                fit_idx = groups[-1]
                separate = np.array_split(np.concatenate(groups[:3]), 3*dimension)

                def cumulant(indices):
                    return fourth(z_train[indices].reshape(-1, dimension))

                four_views = [cumulant(indices) for indices in groups]
                disjoint_views = [cumulant(indices) for indices in separate]
                for method in METHODS:
                    if method == "pooled":
                        rounds = [(full_train,)*3]*dimension
                        fit_tensor = full_train
                        pool_sizes = [len(train_ids)]
                    elif method == "round_disjoint":
                        rounds = [disjoint_views[j:j+3] for j in range(0, 3*dimension, 3)]
                        fit_tensor = four_views[-1]
                        pool_sizes = [len(group) for group in separate] + [len(fit_idx)]
                    else:
                        rounds = [four_views[:3]]*dimension
                        fit_tensor = four_views[-1]
                        pool_sizes = [len(group) for group in groups]
                    frame, diagnostics = sequential_span(
                        rounds, dimension, dimension, seed, signed=True,
                        identity_density=method == "identity_contraction")
                    fitted, fit_info = fit_spikes(fit_tensor, frame, signed=True)
                    ortho_fitted, ortho_info = fit_orthogonal_spikes(fit_tensor, frame)
                    pre = score(frame, jade, samples, full_train, full_test, match, tensor_transfer)
                    post = score(fitted, jade, samples, full_train, full_test, match, tensor_transfer)
                    ortho = score(ortho_fitted, jade, samples, full_train, full_test, match,
                                  tensor_transfer)
                    prefix_frame = frame[:, :4]
                    prefix_fit, _ = fit_orthogonal_spikes(fit_tensor, prefix_frame)
                    span_cosines = np.linalg.svd(reference_span.T @ prefix_frame,
                                                 compute_uv=False)
                    result["runs"].append({
                        "method": method, "seed": seed, "epoch_pool_sizes": pool_sizes,
                        "before_fit": pre, "after_fit": post, "fit": fit_info,
                        "orthogonal_fit": ortho, "orthogonal_fit_info": ortho_info,
                        "rank_four": {
                            "strongest_JADE_span_principal_cosines": span_cosines.tolist(),
                            "orthogonal_fit": score(prefix_fit, jade, samples, full_train,
                                                   full_test, match, tensor_transfer),
                        },
                        "rounds": diagnostics,
                    })
                    saved[f"{arm}_{method}_{seed}_frame"] = frame
                    saved[f"{arm}_{method}_{seed}_fitted"] = fitted
                    saved[f"{arm}_{method}_{seed}_orthogonal"] = ortho_fitted
                    saved[f"{arm}_{method}_{seed}_rank4"] = prefix_fit
                    print(f"{arm} {method} {seed}: JADE {pre['JADE_match']['mean_cosine']:.4f}"
                          f" -> {post['JADE_match']['mean_cosine']:.4f} free /"
                          f" {ortho['JADE_match']['mean_cosine']:.4f} orthogonal;"
                          f" orthogonal test tensor {ortho['heldout_tensor_fraction']:.4f}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "jo74_sequential_directions.npz", **saved)
    (out / "jo74_sequential.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eeg-root", type=Path, default=DEFAULT_EEG)
    parser.add_argument("--out", type=Path, default=HERE / "results" / "eeg_sequential")
    args = parser.parse_args()
    start = time.perf_counter()
    with threadpool_limits(limits=1):
        evaluate(args.eeg_root.resolve(), args.out.resolve())
    print(f"Completed in {time.perf_counter()-start:.1f} seconds.", flush=True)


if __name__ == "__main__":
    main()
