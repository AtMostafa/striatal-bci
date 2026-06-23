# Metrics for comparing covariance matrices (first half vs second half)

Companion notes for [`mo-pca-dim-cov.ipynb`](mo-pca-dim-cov.ipynb). A curated, literature-grounded
list of metrics to quantify how much two neuron×neuron covariance matrices have changed,
organized by *what kind of change* each is sensitive to, with pros/cons and a recommendation
tailored to this setup (same neurons in both halves, large matrices ≈262×262 / 219×219,
~270k well-sampled time bins per half, smoothed rates).

A covariance matrix can "change" in three distinguishable ways, and metrics differ in which they capture:

1. **Magnitude** — overall gain/variance scaling (neurons fire more).
2. **Structure/pattern** — the *relative* co-fluctuation pattern (which pairs co-vary), independent of scale.
3. **Orientation** — rotation of the dominant eigen-subspace (the "shared dimensions" move).

---

## 1. Element-wise / vectorized distances

Treat the matrices as flattened vectors (or just their upper triangles).

**(a) Frobenius distance** `‖A−B‖_F`, or normalized `‖A−B‖_F / ‖A‖_F`.
- **Pros:** trivial to compute, no positive-definiteness requirement, interpretable in original (rate²) units, robust to rank deficiency.
- **Cons:** ignores the curved geometry of the SPD cone (a linear chord through a curved space → "swelling" artifacts); **dominated by the diagonal/high-variance neurons**, so off-diagonal structural changes get masked; scale-dependent (raw vs normalized gives different stories).

**(b) Correlation of off-diagonal entries** — Pearson/Spearman between `vec(triu(A))` and `vec(triu(B))`; the **Mantel test** is the permutation-based significance version.
- **Pros:** isolates *pattern* change (ignores magnitude); bounded, intuitive ("r=0.9 → structure largely preserved"); Mantel handles the non-independence of matrix entries.
- **Cons:** discards all magnitude information (a global gain change is invisible); a few large entries can dominate Pearson (use Spearman); still ignores SPD geometry.

---

## 2. Geometry-aware SPD / Riemannian distances

These respect that covariances live on a curved manifold of positive-(semi)definite matrices.

**(c) Affine-invariant Riemannian metric (AIRM)** `‖log(A^{-1/2} B A^{-1/2})‖_F = √Σ log²λᵢ`, where λᵢ are the generalized eigenvalues of (A, B).
- **Pros:** the "gold standard" geodesic distance; **affine/congruence-invariant** (invariant to invertible linear remixing of neurons — robust to electrode gain, whitening, basis choice); handles multiplicative changes naturally; no swelling.
- **Cons:** **requires both matrices invertible** and is **extremely sensitive to small eigenvalues** — one near-silent neuron or smoothing-induced near-degeneracy makes `log λ → −∞` and blows the distance up. With smoothed rates this is a real risk → needs Ledoit-Wolf **shrinkage/regularization** first. Less interpretable in physical units; eigendecomp per comparison (fine at n≈260).

**(d) Log-Euclidean distance** `‖log A − log B‖_F`.
- **Pros:** most of AIRM's geometric benefits (operates in the matrix-log domain, no swelling) but **much cheaper** — each matrix's log is computed once, then it's just a Frobenius distance, so it's a proper metric you can average/cluster with. Good for many pairwise comparisons.
- **Cons:** only **similarity-invariant** (orthogonal), not fully affine-invariant; still needs invertibility and shares the small-eigenvalue sensitivity (milder than AIRM).

**(e) Bures–Wasserstein distance** (= 2-Wasserstein between zero-mean Gaussians with these covariances).
- **Pros:** **defined for positive *semi*-definite** matrices (no invertibility needed) → robust for high-dim/rank-deficient covariances, which matters as your n_neurons grows; optimal-transport interpretation ("how far to morph one population's fluctuation distribution into the other"); well-behaved barycenters/averaging.
- **Cons:** not affine-invariant (changes under linear remixing); involves a matrix square root `(A^{1/2} B A^{1/2})^{1/2}`; behaves more like a Euclidean-flavored distance near the boundary (less "multiplicative" than AIRM).

---

## 3. Spectral / dimensionality summaries

Compare scalar functions of the eigenvalue spectrum — a natural complement to the **participation ratio you already compute**.

**(f) ΔParticipation-Ratio / Δeffective-dimensionality / spectral entropy**, or a divergence (KL) between normalized eigenvalue spectra.
- **Pros:** cheap scalar, directly answers "did dimensionality change?", ties straight into your existing `spike.pca_pr` analysis; no neuron-alignment needed.
- **Cons:** **spectrum-only — blind to orientation**: two covariances with identical eigenvalues but completely rotated eigenvectors look identical. Captures "how many dimensions" but not "which/whether they moved."

---

## 4. Subspace / orientation metrics

These directly target whether the *dominant patterns rotated* — and they're the house style in systems neuroscience (and already partly in your repo).

**(g) Principal angles between top-k PCA subspaces** (and the min/mean principal angle as a scalar).
- **Pros:** directly measures rotation of the leading covariance subspace; geometrically interpretable in degrees; standard for "stability across days."
- **Cons:** must choose k; only looks at the top subspace (ignores variance magnitudes and the tail); needs a null to interpret (what angle counts as "changed?").

**(h) Subspace alignment index** (Elsayed/Cunningham; Gallego et al.) — fraction of B's variance captured by A's top-k PCs, normalized by B's own top-k variance; =1 identical, ≈0 orthogonal.
- **Pros:** **normalizes for variance and dimensionality differences**, bounded and interpretable; the field-standard way to ask "is the population structure shared?"; you already have the machinery — `subspaces.variance_in_subspace()` and the alignment-index code in `latents`. A random-subspace control gives a built-in chance level.
- **Cons:** asymmetric (A→B ≠ B→A unless symmetrized); k-dependent; insensitive to magnitude changes *within* the shared subspace.

**(i) Linear CKA (centered kernel alignment)** — normalized similarity of the two Gram/covariance structures.
- **Pros:** single bounded [0,1] number; invariant to orthogonal rotation and isotropic scaling; popular, easy.
- **Cons:** those very invariances can hide changes you might care about; like correlation, it's a *pattern* measure.

---

## 5. Formal equality tests (use with caution here)

**(j) Box's M test** (likelihood ratio for equal covariances), and robust variants.
- **Pros:** gives a formal p-value for H₀: Σ₁ = Σ₂.
- **Cons:** **not recommended for your data.** With ~270k samples per half, it will reject for trivially small differences (p-value ≠ effect size); assumes multivariate normality and is notoriously fragile to non-normality/outliers; and your **smoothed rates are heavily temporally autocorrelated**, so the effective sample size is tiny and the nominal p-values are meaningless. Report an *effect size* (a distance above) instead.

---

## Recommendation for this notebook

Given that the two halves share the same neurons and are densely sampled, report **three complementary numbers per area**, each answering a different question, plus a null:

1. **Off-diagonal Spearman correlation (1b)** — "did the *pattern* of co-fluctuation drift?" Cheap, interpretable, separates structure from gain. Compute on the **correlation matrix** (covariance normalized by the diagonal) so it isn't swamped by variance changes; report the diagonal/variance change separately.
2. **Subspace alignment index (4h)** at the existing k=10 — "did the *dominant dimensions* rotate?" Reuses `subspaces.variance_in_subspace` / `latents`, and is the metric the decorrelation/RRR framing already speaks.
3. **One geometry-aware distance** — **log-Euclidean (2d)** as the default (cheap, well-behaved), or **Bures–Wasserstein (2e)** if rank issues are expected as neuron count grows. Apply **Ledoit-Wolf shrinkage** first.

Crucially, **calibrate against a within-half null**: split each half into sub-blocks (or block-bootstrap to respect autocorrelation) and compute within-half vs across-half distances. That converts any metric above into "change beyond what noise/short-timescale nonstationarity already produces," which is what makes the number trustworthy — the same logic as the random-subspace control already used elsewhere in this repo.

---

## Sources

- [Riemannian Metric Learning for SPD matrices (AIRM/log-Euclidean overview)](https://arxiv.org/pdf/1501.02393)
- [Arsigny et al., Log-Euclidean metrics (MRM 2006)](https://onlinelibrary.wiley.com/doi/full/10.1002/mrm.20965)
- [Covariance matrices encoding: log-Euclidean vs affine-invariant (CVPR 2018)](https://openaccess.thecvf.com/content_cvpr_2018_workshops/papers/w10/Ilea_Covariance_Matrices_Encoding_CVPR_2018_paper.pdf)
- [Towards Analysis of Covariance Descriptors via Bures–Wasserstein Distance (2025)](https://www.mdpi.com/2227-7390/13/13/2157)
- [Bures–Wasserstein geodesics between covariances of different ranks](https://arxiv.org/pdf/2204.09928)
- [Dynamical brain functional connectivity as trajectories on the space of covariance matrices (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC7164686/)
- [Neural subspace reorganization / alignment index (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC7035164/)
- [Making BMIs robust to future neural variability — principal angles/subspace stability (Gallego et al.)](https://arxiv.org/pdf/1610.05872)
- [Shared population structure across observed/executed movement — alignment index usage](https://www.sciencedirect.com/science/article/pii/S2211124720309918)
- [Box's M test (Wikipedia)](https://en.wikipedia.org/wiki/Box's_M_test)
- [Visualizing tests for equality of covariance matrices](https://arxiv.org/pdf/1805.05756)
