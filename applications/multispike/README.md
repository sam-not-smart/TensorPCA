# Sequential TensorPCA recovery

The same fourth-order pipeline recovers one or more spikes. Each round projects
its input views into the remaining subspace, builds a Kikuchi operator and
guide, and obtains the one-particle reduced density matrix (RDM) of the filtered
guide. Contraction with the extraction view gives a new direction in the
planted span. The final fit uses the original fit view to separate the
components within that span. The code evaluates the spectral filter by exact
classical diagonalization at level four.

## Run on a synthetic tensor

Requires Python 3.11 or newer and Node.js 20 or newer on PATH. From the repository
root, install the Python dependencies:

```sh
python -m pip install numpy scipy matplotlib threadpoolctl
```

Run this Python example from the repository root. It fits two overlapping
components to a noiseless ordered-entry tensor.

```python
import sys
import numpy as np

sys.path.insert(0, "applications/multispike")
from sequential_recovery import fit_spikes, gaussian_views, sequential_span

dimension, count = 8, 2
rng = np.random.default_rng(7)
u, w = np.linalg.qr(rng.normal(size=(dimension, 2)))[0].T
v = 0.6 * u + 0.8 * w
components = np.column_stack([u, v])[:, :count]
tensor = 16 * np.einsum("ia,ja,ka,la->ijkl",
                        components, components, components, components)
views = gaussian_views(tensor, noise_sigma=0.0, count=3 * count + 1, rng=rng)
round_views = views[:-1].reshape(count, 3, *tensor.shape)
frame, diagnostics = sequential_span(round_views, dimension, count, seed=11)
directions, fit = fit_spikes(views[-1], frame)
print(fit["weights"])
```

Set `count = 1` in the example for the same pipeline on a single spike. For the
theoretical ordered i.i.d. Gaussian model, `gaussian_views` accepts a noisy
observation and its entrywise standard deviation. Each round gets its own
operator, guide, and extraction view and the fit uses the last reserved view.

## Reproduce the EEG evaluation

```powershell
python applications/multispike/run_eeg_sequential.py --eeg-root ../eeg-replication
```

Point `--eeg-root` at the companion `jo74` replication directory. The runner
expects `results/jo74.json`, `results/jo74_arrays.npz`,
`neural-ica-kikuchi/methods.py`, and
`neural-ica-kikuchi/sources/jo74.set` in that directory. It verifies the
recording hash against the replication inputs before running.

The EEG runner uses signed fourth cumulants and compares separate training
pools, fresh pools per round, and a pooled training view. It also evaluates an
identity RDM and a direct orthogonal fit. The EEG view construction is specific
to that benchmark. The Gaussian view model applies to the synthetic cases.

The runner writes per-seed metrics and spectral diagnostics to JSON and fitted
directions to NPZ under the local, Git-ignored `results/eeg_sequential/`
directory. Use `--out` to choose a different output directory.

## Single-spike spectral controls

`protocol.json` defines the proposed larger two-spike RDM study and its matched
single-spike controls. The limited noiseless shape exploration has been run:

```powershell
python applications/multispike/run_single_spike_pilot.py
```

The script obtains full small Kikuchi matrices from
`src/kikuchi.cjs` through `core_bridge.cjs`; it does not modify the shared solver
or the sales experiment. NumPy supplies the full eigendecomposition because the
production solver returns only up to six Ritz vectors, which cannot enumerate
large degenerate eigenspaces.

The pilot comprises eight deterministic noiseless shapes at levels 2 and 4,
n=12: equal magnitudes, a sign-flipped equal-magnitude control, two coordinate
contrasts, one seeded Gaussian direction, and support sizes 8, 6 and 4. All
observed coefficient vectors have norm one. Support four is an identifiability
boundary of the distinct-index observation model.

Results are in `results/SINGLE_SPIKE_PILOT.md`, with a figure and machine-readable
full spectra. Numerical validation and source hashes are recorded. This small
diagnostic does not establish noisy recovery performance or quantum speedup.
