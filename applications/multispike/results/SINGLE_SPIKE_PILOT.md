# Single-spike spectrum pilot

Executed a limited noiseless diagnostic: eight deterministic single-spike shapes, two Kikuchi levels, n=12. This is not a noisy recovery benchmark or a quantum-circuit experiment.

All actual distinct-index coefficient vectors have norm one. Full matrices come from the shared JavaScript core; NumPy computes every eigenpair, including multiplicities. RDMs of degenerate eigenspaces are averaged to avoid arbitrary basis choices.

## Equal-magnitude single spike

The table gives eigenvalues divided by the top eigenvalue. Planted mass is u^T rho u for the uniform mixture within each eigenspace; it is not an individual component-count estimate.

| Level | Relative eigenvalue | Multiplicity | RDM planted mass |
|---|---:|---:|---:|
| 2 | 1.000000 | 1 | 0.916667 |
| 2 | 0.022222 | 54 | 0.000000 |
| 2 | -0.200000 | 11 | 0.416667 |
| 4 | 1.000000 | 1 | 0.750000 |
| 4 | 0.250000 | 11 | 0.500000 |
| 4 | 0.035714 | 275 | 0.000000 |
| 4 | -0.047619 | 54 | 0.291667 |
| 4 | -0.071429 | 154 | 0.125000 |

## Shape exploration

Group counts use a numerical degeneracy tolerance, not a statistical signal threshold. Support four is an intentional identifiability boundary: a single nonzero observed quartet cannot determine all coordinate signs and magnitudes.

| Shape | Level | Distinct eigenvalue groups | Top multiplicity | Top-group RDM leading eigenvalue | Top-group planted mass |
|---|---:|---:|---:|---:|---:|
| flat_12 | 2 | 3 | 1 | 0.916667 | 0.916667 |
| signed_flat_12 | 2 | 3 | 1 | 0.916667 | 0.916667 |
| coordinate_contrast_2 | 2 | 5 | 1 | 0.911991 | 0.889520 |
| coordinate_contrast_4 | 2 | 5 | 1 | 0.902291 | 0.744327 |
| gaussian_dense | 2 | 66 | 1 | 0.864362 | 0.774000 |
| flat_support_8 | 2 | 4 | 1 | 0.875000 | 0.875000 |
| flat_support_6 | 2 | 4 | 1 | 0.833333 | 0.833333 |
| flat_support_4_boundary | 2 | 3 | 3 | 0.250000 | 0.250000 |
| flat_12 | 4 | 5 | 1 | 0.750000 | 0.750000 |
| signed_flat_12 | 4 | 5 | 1 | 0.750000 | 0.750000 |
| coordinate_contrast_2 | 4 | 9 | 1 | 0.748640 | 0.712133 |
| coordinate_contrast_4 | 4 | 9 | 1 | 0.746738 | 0.551438 |
| gaussian_dense | 4 | 495 | 1 | 0.696883 | 0.518962 |
| flat_support_8 | 4 | 10 | 1 | 0.625000 | 0.625000 |
| flat_support_6 | 4 | 7 | 6 | 0.500000 | 0.500000 |
| flat_support_4_boundary | 4 | 3 | 84 | 0.125000 | 0.125000 |

## Band-selection diagnostic

These relative cutoffs are exploratory only. The noisy study will use independently null-calibrated cutoffs. A uniform mixture over a band is different from projecting and conditioning a particular guide state.

| Level | Relative cutoff (strict) | Accepted dimension | RDM planted mass |
|---|---:|---:|---:|
| 2 | 0.0 | 55 | 0.016667 |
| 2 | 0.1 | 1 | 0.916667 |
| 2 | 0.3 | 1 | 0.916667 |
| 2 | 0.6 | 1 | 0.916667 |
| 4 | 0.0 | 287 | 0.021777 |
| 4 | 0.1 | 12 | 0.520833 |
| 4 | 0.3 | 1 | 0.750000 |
| 4 | 0.6 | 1 | 0.750000 |

## Interpretation

- One rank-one planted tensor produces many nonzero, positive and negative Kikuchi eigenvalues. Eigenvalue counts cannot be read as spike counts.
- Equal coordinate magnitudes produce large degeneracies. Sign flips at fixed magnitudes preserve eigenvalues exactly, while changing magnitudes or support can split groups and change information content.
- Even the flat single spike has a mixed one-particle RDM: its top-eigenvector RDM has leading eigenvalue (n-level+1)/n and n-1 background eigenvalues (level-1)/(n*(n-1)).
- Averaging every positive-energy mode can dilute planted information. The band and guide must be evaluated separately.
- The four-coordinate case probes information discarded by the distinct-index representation; it is not evidence of general rank-one recovery failure in a full tensor model.
- Noisy single-spike controls and all two-spike sweeps remain proposed in protocol.json; no transition boundary or speedup is inferred here.

## Numerical validation

Checked shared-core RDM agreement, analytic Johnson spectra and flat-spike RDMs, full eigen residuals, symmetry, trace, Frobenius norm, RDM positivity, sign-flip isospectrality and scalar-amplitude linearity.

```json
{
  "shared_channel_max_error": 0.0,
  "maximum_eigen_residual": 1.4890652911317377e-14,
  "flat_spectrum_max_error": 6.217248937900877e-15,
  "flat_top_rdm_max_error": 3.885780586188048e-16,
  "amplitude_scaling_max_error": 0.0,
  "sign_flip_spectrum_max_error": 2.1649348980190553e-15
}
```

![Spectra and RDMs](single_spike_spectra.png)

Full spectra, eigenspace RDM summaries, matrices for the exploratory bands, source hashes and numerical diagnostics are saved in single_spike_pilot.json.
