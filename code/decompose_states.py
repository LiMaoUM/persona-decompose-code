"""Study 1 geometry: orthogonal decomposition of persona vs demographic directions.

Consumes the .npz files from extract_hidden_states.py and produces the Fig-1
quantities: per-layer residual fraction of v_spirit w.r.t. v_demo (direction and
subspace versions), with shuffled-pairing and random-direction noise floors, plus
the diversity-collapse separability curve (analysis D).

    uv run python decompose_states.py --states states/gemma27b_twitter \
        --out e2_results/gemma27b_twitter
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(0)


def load(states_dir, cond):
    z = np.load(Path(states_dir) / f"{cond}.npz")
    s = z["states"].astype(np.float32)
    n_bad = int((~np.isfinite(s)).sum())
    if n_bad:
        print(f"WARNING: {cond} has {n_bad} non-finite values (fp16 overflow?); "
              "states should be re-extracted in float32. Zeroing them for now.")
        s = np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
    return s, z["case_ids"]


def res_fraction(v_sp, v_demo, eps=1e-8):
    """Per-user fraction of v_sp orthogonal to that user's v_demo. [N, L]"""
    d_hat = v_demo / (np.linalg.norm(v_demo, axis=-1, keepdims=True) + eps)
    shared = np.sum(v_sp * d_hat, axis=-1, keepdims=True) * d_hat
    return np.linalg.norm(v_sp - shared, axis=-1) / (np.linalg.norm(v_sp, axis=-1) + eps)


def subspace_res_fraction(v_sp, v_demo, var_kept=0.9, eps=1e-8):
    """Residual fraction w.r.t. the PCA subspace of all users' v_demo, per layer."""
    n, L, d = v_sp.shape
    out = np.empty((n, L), dtype=np.float32)
    for l in range(L):
        X = v_demo[:, l, :] - v_demo[:, l, :].mean(0)
        _, s, vt = np.linalg.svd(X, full_matrices=False)
        k = int(np.searchsorted(np.cumsum(s**2) / (s**2).sum(), var_kept)) + 1
        basis = vt[:k]                                  # [k, d]
        proj = v_sp[:, l, :] @ basis.T @ basis           # [n, d]
        out[:, l] = (np.linalg.norm(v_sp[:, l, :] - proj, axis=-1)
                     / (np.linalg.norm(v_sp[:, l, :], axis=-1) + eps))
    return out


def separability(h, n_pairs=20000):
    """Identity separability per layer: mean pairwise distance between users,
    normalized by mean vector norm (scale-free across layers). [L]"""
    n, L, d = h.shape
    i = RNG.integers(0, n, n_pairs)
    j = RNG.integers(0, n, n_pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    dist = np.linalg.norm(h[i] - h[j], axis=-1)          # [pairs, L]
    scale = np.linalg.norm(h, axis=-1).mean(0)           # [L]
    return dist.mean(0) / (scale + 1e-8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-standardize", action="store_true",
                    help="skip per-dim standardization (keeps Gemma massive-activation scale)")
    args = ap.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    hB, ids = load(args.states, "B")
    hD, idsD = load(args.states, "D")
    hP, idsP = load(args.states, "P")
    assert (ids == idsD).all() and (ids == idsP).all(), "case_id order mismatch"
    n, L, d = hB.shape
    print(f"{n} users, {L} layers, d={d}")

    if not args.no_standardize:
        # Gemma has massive-activation channels (|h|~9e4) that otherwise dominate
        # every L2 norm and cosine. Scale each (layer, dim) to unit std over the
        # pooled B/D/P users so geometry reflects all dims, not a few outliers.
        sd = np.concatenate([hB, hD, hP], 0).std(0, keepdims=True)  # [1, L, d]
        sd[sd < 1e-6] = 1.0
        hB, hD, hP = hB / sd, hD / sd, hP / sd
        print(f"standardized per-dim; max dim std was {sd.max():.0f}")

    v_demo = hD - hB
    v_sp = hP - hB

    rows = []
    rf = res_fraction(v_sp, v_demo)
    rows.append(("residual_frac", rf))
    rows.append(("residual_frac_subspace", subspace_res_fraction(v_sp, v_demo)))
    # noise floor 1: shuffled pairing (breaks user identity, keeps norms/lengths)
    perm = RNG.permutation(n)
    rows.append(("floor_shuffled", res_fraction(v_sp, v_demo[perm])))
    # subspace floor: shuffle which users' v_sp are tested against the demo subspace.
    # The demo PCA subspace is global, so shuffle v_sp rows instead.
    rows.append(("floor_subspace_shuffled", subspace_res_fraction(v_sp[perm], v_demo)))
    # noise floor 2: random directions with matched norms
    rand = RNG.standard_normal(v_demo.shape).astype(np.float32)
    rand *= np.linalg.norm(v_demo, axis=-1, keepdims=True) / (
        np.linalg.norm(rand, axis=-1, keepdims=True) + 1e-8)
    rows.append(("floor_random", res_fraction(v_sp, rand)))

    curves = pd.DataFrame({name: arr.mean(0) for name, arr in rows})
    curves["cos_vsp_vdemo"] = np.sum(
        v_sp * v_demo, axis=-1).mean(0) / (
        (np.linalg.norm(v_sp, axis=-1) * np.linalg.norm(v_demo, axis=-1)).mean(0) + 1e-8)
    curves["norm_v_demo"] = np.linalg.norm(v_demo, axis=-1).mean(0)
    curves["norm_v_sp"] = np.linalg.norm(v_sp, axis=-1).mean(0)
    curves["separability_D"] = separability(hD)
    curves["separability_P"] = separability(hP)
    curves.index.name = "layer"
    curves.to_csv(out / "layer_curves.csv")

    # per-user residual fraction at the most-orthogonal layer, for analysis B
    gap = curves.residual_frac - curves.floor_shuffled
    l_star = int(gap.iloc[2:-2].idxmax())  # skip embedding & final layers
    pd.DataFrame({"case_id": ids, "res_frac": rf[:, l_star],
                  "norm_v_sp": np.linalg.norm(v_sp[:, l_star, :], axis=-1),
                  "shared_norm": np.linalg.norm(v_sp[:, l_star, :], axis=-1)
                  * np.sqrt(np.clip(1 - rf[:, l_star] ** 2, 0, 1)),
                  "layer": l_star}).to_csv(out / "per_user_residual.csv", index=False)

    print(f"layer* = {l_star} (max residual gap over shuffled floor)")
    print(curves.round(3).iloc[:: max(1, L // 15)])
    print(f"Wrote {out}/layer_curves.csv and per_user_residual.csv")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for c, ls in [("residual_frac", "-"), ("residual_frac_subspace", "--"),
                      ("floor_shuffled", ":"), ("floor_random", ":")]:
            axes[0].plot(curves.index, curves[c], ls, label=c)
        axes[0].axvline(l_star, color="grey", lw=0.5)
        axes[0].set(xlabel="layer", ylabel="‖r‖/‖v_spirit‖", title="Orthogonal residual fraction")
        axes[0].legend(fontsize=8)
        axes[1].plot(curves.index, curves.separability_D, label="D (demographic)")
        axes[1].plot(curves.index, curves.separability_P, label="P (SPIRIT)")
        axes[1].set(xlabel="layer", ylabel="normalized pairwise distance",
                    title="Identity separability (collapse curve)")
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "fig1_geometry.png", dpi=150)
        print(f"Wrote {out}/fig1_geometry.png")
    except ImportError:
        print("matplotlib unavailable; skipped figure")


if __name__ == "__main__":
    main()
