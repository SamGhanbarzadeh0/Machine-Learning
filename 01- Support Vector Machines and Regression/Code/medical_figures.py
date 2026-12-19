"""Figures for the matched medical benchmark."""

import numpy as np
import matplotlib.pyplot as plt

from medical_data import model_label


def model_bars(table, metrics, labels, limits=None):
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.1 * len(metrics) + 3, max(4.5, 0.29 * len(table))), sharey=True, squeeze=False)
    axes = axes[0]
    y = np.arange(len(table))
    for i, (ax, metric, label) in enumerate(zip(axes, metrics, labels)):
        ax.barh(y, table[metric].astype(float), color="C0", alpha=0.8)
        ax.set_xlabel(label)
        ax.grid(axis="x", alpha=0.2)
        if limits is not None:
            ax.set_xlim(limits[i])
    axes[0].set_yticks(y, [model_label(name) for name in table.index])
    axes[0].invert_yaxis()
    return fig


def heatmap(table, label, diverging=False, limits=None, decimals=2):
    A = table.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(max(6.5, 0.68 * A.shape[1] + 3), max(3.8, 0.36 * A.shape[0] + 1.6)))
    cmap = "RdBu_r" if diverging else "Blues"
    if diverging and limits is None:
        vmax = max(np.nanmax(abs(A)), 1e-12)
        limits = (-vmax, vmax)
    im = ax.imshow(np.ma.masked_invalid(A), aspect="auto", cmap=cmap,
                   vmin=None if limits is None else limits[0], vmax=None if limits is None else limits[1])
    ax.set_xticks(np.arange(len(table.columns)), table.columns, rotation=40, ha="right")
    ax.set_yticks(np.arange(len(table.index)), [model_label(name) for name in table.index])
    if A.shape[1] <= 12:
        for i, j in np.ndindex(A.shape):
            value = A[i, j]
            shade = im.norm(value) if np.isfinite(value) else 0.5
            dark = shade > 0.68 or (diverging and shade < 0.32)
            ax.text(j, i, f"{value:.{decimals}f}" if np.isfinite(value) else "-",
                    ha="center", va="center", fontsize=7, color="white" if dark else "black")
    fig.colorbar(im, ax=ax, label=label, fraction=0.04, pad=0.025)
    return fig


def confusion_panels(reports, names, normalized):
    ncols = min(3, len(names))
    nrows = (len(names) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.7 * nrows),
                             sharex=True, sharey=True, squeeze=False)
    vmax = 1 if normalized else max(
        np.asarray(report["confusion_matrix"]).sum(axis=1).max()
        for report in reports.values()
    )
    for ax, name in zip(axes.flat, names):
        M = np.asarray(reports[name]["confusion_matrix"], dtype=float)
        if normalized:
            counts = M.sum(axis=1, keepdims=True)
            M = np.divide(M, counts, out=np.zeros_like(M), where=counts > 0)
        im = ax.imshow(M, cmap="Blues", vmin=0, vmax=vmax)
        for i, j in np.ndindex(M.shape):
            ax.text(j, i, f"{M[i, j]:.2f}" if normalized else f"{M[i, j]:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if im.norm(M[i, j]) > 0.6 else "black")
        ax.set_title(model_label(name), fontsize=9)
        n_classes = M.shape[0]
        ax.set_xticks(range(n_classes), range(1, n_classes + 1))
        ax.set_yticks(range(n_classes), range(1, n_classes + 1))
    for ax in axes.flat[len(names):]:
        ax.set_visible(False)
    fig.supxlabel("Predicted diagnosis")
    fig.supylabel("Observed diagnosis")
    return fig
