"""Color the same C1-filtered FISH2 UMAP by cell type, compartment, cluster or volume."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FormatStrFormatter
import numpy as np
import pandas as pd

KEYS = ["record_id", "body_id"]
XY = ["refit_umap_1", "refit_umap_2"]
UNKNOWN = "Unannotated"
COMPARTMENTS = {
    "Axon": "#0072B2", "Dendrite": "#D55E00", "Soma": "#009E73",
    "Cell body fiber": "#CC79A7", "Connecting cable": "#E69F00", "Ambiguous": "#645B82",
}


def plot_volume(data, output):
    volume = (data.voxel_count * 8 * 8 * 30 / 1e9).rename("volume_um3")
    if (not np.isfinite(volume).all() or not volume.gt(0).all()
            or not data.voxel_size_xyz_nm.eq("8,8,30").all()):
        raise ValueError("QC entries must have positive voxel counts on the FISH2 grid")
    low, high = volume.quantile([.01, .99])
    if not low < high:
        raise ValueError("The central volume range must span multiple values")
    # Trim the near-white end so small-volume dots stay visible on white.
    colors = plt.get_cmap("GnBu")(np.linspace(.23, 1, 256))
    cmap = LinearSegmentedColormap.from_list("volume", colors)
    norm = LogNorm(vmin=low, vmax=high, clip=True)
    xy = data[XY].to_numpy()
    center = (xy.max(axis=0) + xy.min(axis=0)) / 2
    radius = np.ptp(xy, axis=0).max() * .55
    order = np.random.default_rng(20261120).permutation(len(data))

    plt.rcParams["pdf.fonttype"] = 42
    output.mkdir(parents=True, exist_ok=False)
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.scatter(*xy[order].T, c=volume.iloc[order], cmap=cmap, norm=norm,
               s=2.0, linewidths=0, rasterized=True)
    ax.set(xlim=(center[0]-radius, center[0]+radius),
           ylim=(center[1]-radius, center[1]+radius), aspect="equal")
    ax.set_axis_off()
    legend = plt.figure(figsize=(5.2, 1.2))
    ticks = [tick for tick in (.005, .01, .02, .05, .1, .2, .5, 1) if low < tick < high]
    bar = legend.colorbar(ScalarMappable(norm=norm, cmap=cmap),
                          cax=legend.add_axes([.10, .60, .80, .20]),
                          orientation="horizontal", extend="both",
                          ticks=FixedLocator(ticks), format=FormatStrFormatter("%.2g"))
    bar.minorticks_off()
    bar.ax.tick_params(labelsize=11, length=3, pad=4)
    bar.set_label("Volume (µm³)", fontsize=12, labelpad=6)
    for ext in ("pdf", "png"):
        fig.savefig(output / f"FISH2_QC_UMAP_volume.{ext}", dpi=300)
        legend.savefig(output / f"FISH2_QC_UMAP_volume_colorbar.{ext}", dpi=300)
    plt.close(fig)
    plt.close(legend)
    data[KEYS + XY].assign(volume_um3=volume).rename(columns=dict(zip(XY, ("umap_1", "umap_2")))).to_csv(
        output / "umap_volume.csv.gz", index=False)
    pd.DataFrame([dict(instances=len(data), min_um3=volume.min(), max_um3=volume.max(),
                       color_low_um3=low, color_high_um3=high,
                       below_color_range=int(volume.lt(low).sum()),
                       above_color_range=int(volume.gt(high).sum()))]).to_csv(
        output / "volume_summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("coordinates", "qc_dataset", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--final-layout", action="store_true",
                        help="Read the already rotated coordinates from the final Fig. 2 panel")
    parser.add_argument('--volume-only', action='store_true', help='Color by native mask volume')
    args = parser.parse_args()
    dtype = dict.fromkeys(KEYS, str)
    if args.final_layout:
        frozen = dict(zip(("umap_1", "umap_2", "original_cluster"), [*XY, "cluster"]))
        data = pd.read_csv(args.coordinates, usecols=KEYS + list(frozen), dtype=dtype).rename(columns=frozen)
    else:
        data = pd.read_csv(args.coordinates, usecols=KEYS + XY + ["cluster"], dtype=dtype)
    columns = ["voxel_count", "voxel_size_xyz_nm"] if args.volume_only else ["cell_type"]
    meta = pd.read_csv(args.qc_dataset / "instance_map.csv",
                       usecols=KEYS + columns + ["original_cluster"], dtype=dtype)
    data = data.merge(meta, how="outer", on=KEYS, validate="one_to_one", indicator=True)
    if not (data._merge.eq("both").all() and data.cluster.eq(data.original_cluster).all()
            and np.isfinite(data[XY]).all().all() and not data.cluster.eq("C1").any()):
        raise ValueError("Coordinates and QC cohort do not align")
    if args.volume_only:
        plot_volume(data, args.output)
        return
    reviewed = pd.read_csv(args.qc_dataset / "metadata/instances.csv",
                           usecols=KEYS + ["compartment"], dtype=dtype)
    data = data.merge(reviewed, how="left", on=KEYS, validate="one_to_one")
    data.cell_type = data.cell_type.replace({"unlabeled": UNKNOWN}).fillna(UNKNOWN)
    data.compartment = data.compartment.str.replace("_", " ").str.capitalize().fillna(UNKNOWN)
    accepted = set(COMPARTMENTS) | {UNKNOWN}
    if not set(data.compartment) <= accepted:
        raise ValueError(f"Unexpected compartment labels: {set(data.compartment) - accepted}")

    cell_types = sorted(set(data.cell_type) - {UNKNOWN}, key=str.casefold)
    cell_colors = [c for name in ("tab20", "tab20b", "tab20c") for c in plt.get_cmap(name).colors]
    if len(cell_types) > len(cell_colors):
        raise ValueError("Extend the categorical cell type palette")
    # Spread successive labels across the three palettes.
    cell_colors = np.asarray(cell_colors).reshape(3, 20, 3).transpose(1, 0, 2).reshape(60, 3)
    clusters = {f"C{i}": plt.get_cmap("tab10").colors[i - 1] for i in range(2, 11)}
    panels = {
        "celltype": ("cell_type", "Cell type", dict(zip(cell_types, cell_colors)), 3),
        "compartment": ("compartment", "Compartment", COMPARTMENTS, 1),
        "cluster": ("cluster", "Cluster", clusters, 1),
    }
    if args.final_layout:
        del panels["cluster"]
        xy = data[XY].to_numpy()
        center = (xy.max(axis=0)+xy.min(axis=0))/2
        radius = np.ptp(xy, axis=0).max()*.55
    plt.rcParams["pdf.fonttype"] = 42
    args.output.mkdir(parents=True, exist_ok=False)
    order = np.random.default_rng(20261120).permutation(len(data))
    counts = []
    for name, (column, title, palette, legend_columns) in panels.items():
        labels = data[column]
        freq = labels.value_counts()
        palette = {label: color for label, color in palette.items() if label in freq}
        if UNKNOWN in freq:
            palette[UNKNOWN] = "#C9CDD2"
        if set(palette) != set(freq.index):
            raise ValueError(f"Palette does not cover {column}")

        if args.final_layout:
            fig = plt.figure(figsize=(6, 6))
            ax = fig.add_axes([0, 0, 1, 1])
        else:
            fig = plt.figure(figsize=(11.8, 5.8) if legend_columns == 3 else (8.8, 5.8))
            # Equal-sized plotting region in inches across all PDFs.
            width, height = fig.get_size_inches()
            ax = fig.add_axes([.60 / width, .58 / height, 6.30 / width, 4.78 / height])
        missing = labels.eq(UNKNOWN).to_numpy()
        for unknown in (True, False):
            ix = order[missing[order] == unknown]
            colors = [palette[label] for label in labels.iloc[ix]]
            ax.scatter(*data[XY].to_numpy()[ix].T, c=colors, s=2.3 if args.final_layout else 3.1,
                       alpha=(.32 if unknown else .78) if args.final_layout else (.53 if unknown else .80),
                       linewidths=0, rasterized=True)
        ax.set(title=title, xlabel="UMAP 1", ylabel="UMAP 2", aspect="equal", xticks=[], yticks=[])
        ax.spines[["top", "right"]].set_visible(False)
        handles = [Line2D([], [], marker="o", linestyle="none", markersize=5,
                          markeredgewidth=0, color=color, label=label)
                   for label, color in palette.items()]
        if args.final_layout:
            ax.set(xlim=(center[0]-radius,center[0]+radius), ylim=(center[1]-radius,center[1]+radius),
                   aspect="equal", title="", xlabel="", ylabel="")
            ax.set_axis_off()
            legend = plt.figure(figsize=(7.8 if legend_columns == 3 else 3.1,
                                         max(1.1,.24*np.ceil(len(handles)/legend_columns)+.25)))
            legend.legend(handles=handles, frameon=False, ncols=legend_columns,
                          loc="center", fontsize=9, columnspacing=1.15, handletextpad=.5)
            for extension in ("pdf", "png"):
                legend.savefig(args.output / f"FISH2_QC_UMAP_{name}_legend.{extension}", dpi=280)
            plt.close(legend)
        else:
            ax.legend(handles=handles, frameon=False, ncols=legend_columns,
                      loc="center left", bbox_to_anchor=(1.02, .5), fontsize=7.5 if legend_columns == 3 else 10,
                      columnspacing=1.15, handletextpad=.5, labelspacing=.65)
        for extension in ("pdf", "png"):
            fig.savefig(args.output / f"FISH2_QC_UMAP_{name}.{extension}", dpi=280)
        plt.close(fig)
        counts.extend((name, label, int(freq[label])) for label in palette)
        print(f"{name}: {len(freq)} labels; {int(freq.get(UNKNOWN, 0))} unannotated; {len(labels)} total")
    if args.final_layout:
        (data.groupby(["cell_type", "compartment", "cluster"]).size().rename("instances")
         .to_csv(args.output / "cluster_label_counts.csv"))
    pd.DataFrame(counts, columns=["color_by", "label", "instances"]).to_csv(
        args.output / "label_counts.csv", index=False)


if __name__ == "__main__":
    main()
