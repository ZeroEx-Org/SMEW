# SPDX-License-Identifier: AGPL-3.0-only
"""Diagnostic figures for Step 1 (static PNGs for the report folder)."""
import numpy as np
import matplotlib
import matplotlib.ticker  # noqa: F401

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Validated categorical order (dataviz reference palette), assigned in fixed order.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK_2, GRID, SURFACE = "#1f1f1e", "#5f5e58", "#e4e3df", "#ffffff"
TYPE_COLOR = {"T": SERIES[0], "C": SERIES[1]}   # identity follows plot type, never rank


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def box_by_unit(iu, path, variables=None):
    """One panel per variable: baseline values per Unit, box + every sample as a dot."""
    variables = variables or iu._vars()
    ncol = 3
    nrow = int(np.ceil(len(variables) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.0 * nrow), squeeze=False)
    rng = np.random.default_rng(0)
    utype = iu.rows.groupby("unit")["type"].first()
    for ax, var in zip(axs.flat, variables):
        _style(ax)
        for i, u in enumerate(iu.units):
            x = iu._x(u, var)
            if len(x) == 0:
                continue
            c = TYPE_COLOR.get(utype.get(u), SERIES[2])
            ax.boxplot(x, positions=[i], widths=0.55, showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor="none", edgecolor=INK_2, linewidth=1),
                       medianprops=dict(color=INK, linewidth=1.5),
                       whiskerprops=dict(color=INK_2), capprops=dict(color=INK_2))
            ax.scatter(i + rng.uniform(-0.18, 0.18, len(x)), x, s=8, color=c, alpha=0.45,
                       edgecolors="none", zorder=3)
            ax.text(i, 1.0, f"n={len(x)}", transform=ax.get_xaxis_transform(), ha="center",
                    va="bottom", fontsize=7, color=INK_2)
        ax.set_xticks(range(len(iu.units)), iu.units, rotation=30, ha="right", fontsize=7)
        sp = iu.spec[var]
        ax.set_title(f"{var} [{sp.unit_out}]", fontsize=9, color=INK, loc="left", pad=14)
    for ax in list(axs.flat)[len(variables):]:
        ax.set_visible(False)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=lab)
               for lab, c in (("treatment", TYPE_COLOR["T"]), ("control", TYPE_COLOR["C"]))]
    fig.legend(handles=handles, loc="upper right", frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle(f"Baseline inputs per Unit ({iu.lab}, {iu.depth} cm)", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def rarefaction_curves(curves, summary, path):
    """One panel per Unit: 95 % width of the subset mean (% of observed range) vs size."""
    units = list(summary["unit"])
    variables = list(dict.fromkeys(curves["var"]))
    ncol = 4
    nrow = int(np.ceil(len(units) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 2.8 * nrow), squeeze=False)
    for ax, u in zip(axs.flat, units):
        _style(ax)
        rec = summary.set_index("unit").loc[u]
        for j, var in enumerate(variables):
            c = curves[(curves["unit"] == u) & (curves["var"] == var)]
            ax.plot(c["size"], c["width_pct"], color=SERIES[j], linewidth=2, label=var)
        if np.isfinite(rec["nstar"]):
            ax.axvline(rec["nstar"], color=INK_2, linewidth=1, linestyle="--")
        verdict = "passes" if rec["passes"] else "FAILS"
        ax.set_title(f"{u}  n={int(rec['n'])}  n*={rec['nstar']:.0f}  {verdict}",
                     fontsize=8, color=INK, loc="left")
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("subset size", fontsize=8, color=INK_2)
        ax.set_ylabel("95 % width, % of range", fontsize=8, color=INK_2)
    for ax in list(axs.flat)[len(units):]:
        ax.set_visible(False)
    h, lab = axs.flat[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper right", ncol=len(variables), frameon=False, fontsize=8,
               labelcolor=INK)
    fig.suptitle("Rarefaction (EW G-TYZ3-0); dashed = n*", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


SUMMARY_VARS = ["pH", "Ca", "Mg", "K", "H_Al", "CEC7", "BS7", "OM"]
LABEL = {"pH": "pH (CaCl₂)", "Al": "Al", "Ca": "Ca", "Mg": "Mg", "K": "K", "H_Al": "H+Al", "CEC7": "CEC at pH 7",
         "BS7": "Base saturation", "OM": "Organic matter"}
UNIT = {"BS7": "%", "pH": "-"}


def farm_summary(iu, year, path, title):
    """One page per farmer x deployment year: baseline boxes per Unit, map, status table.

    Units are those whose baseline falls in `year`. Treatment fields first (blue), pooled
    control(s) last (orange), separated by a thin rule.
    """
    import pandas as pd
    yr = {u: iu.baseline_campaign[u].year for u in iu.units}
    utype = iu.rows.groupby("unit")["type"].first()
    units = sorted([u for u in iu.units if yr[u] == year and utype[u] == "T"]) + \
        sorted([u for u in iu.units if yr[u] == year and utype[u] == "C"])
    if not units:
        return None
    names = iu.raw.dropna(subset=["field_name"]).groupby("field")["field_name"].first() \
        if "field_name" in iu.raw else {}
    farm = iu.rows["farm"].iloc[0]

    def short(u):
        if utype[u] == "C":
            return f"Control\n{iu.baseline_campaign[u]}"
        f = u[len(farm) + 1:-2]
        return f"{f}\n{names.get(f, '')}" if len(names) else f

    rar, _ = iu.rarefaction()
    rar = rar.set_index("unit")
    mor = iu.morans_i()
    cmap = iu.control_map().set_index("treatment")
    tex = iu.texture().set_index("unit")

    fig = plt.figure(figsize=(16, 13.5))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 1.15], hspace=0.5, wspace=0.28, top=0.92)
    rng = np.random.default_rng(0)
    xs = range(len(units))
    nT = sum(utype[u] == "T" for u in units)
    for k, var in enumerate(SUMMARY_VARS):
        ax = fig.add_subplot(gs[k // 4, k % 4])
        _style(ax)
        for i, u in enumerate(units):
            x = iu._x(u, var)
            if len(x) == 0:
                continue
            c = TYPE_COLOR[utype[u]]
            ax.boxplot(x, positions=[i], widths=0.6, showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor="none", edgecolor=INK_2, linewidth=1),
                       medianprops=dict(color=INK, linewidth=1.6),
                       whiskerprops=dict(color=INK_2), capprops=dict(color=INK_2))
            ax.scatter(i + rng.uniform(-0.2, 0.2, len(x)), x, s=8, color=c, alpha=0.4,
                       edgecolors="none", zorder=3)
        if 0 < nT < len(units):
            ax.axvline(nT - 0.5, color=INK_2, linewidth=0.8, linestyle=":")
        ax.set_xticks(list(xs), [short(u) for u in units], rotation=90 if len(units) > 6 else 0,
                      fontsize=6.5)
        unit = UNIT.get(var, iu.spec[var].unit_out if var in iu.spec else "cmolc/dm3")
        ax.set_title(f"{LABEL[var]} [{unit}]", fontsize=9.5, color=INK, loc="left")

    # map of baseline samples
    ax = fig.add_subplot(gs[2, 0])
    _style(ax)
    ax.yaxis.grid(False)
    for u in units:
        r = iu.rows[iu.rows["unit"] == u]
        ax.scatter(r["lon"], r["lat"], s=6, color=TYPE_COLOR[utype[u]], alpha=0.7, edgecolors="none")
        if utype[u] == "T" and len(r):
            ax.text(r["lon"].median(), r["lat"].median(), u[len(farm) + 1:-2], fontsize=6.5,
                    color=INK, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.15", fc=SURFACE, ec="none", alpha=0.8))
    ax.set_aspect(1 / np.cos(np.deg2rad(iu.rows["lat"].mean())), adjustable="datalim")
    ax.tick_params(labelsize=6.5)
    ax.set_title("Baseline sample locations", fontsize=9.5, color=INK, loc="left")

    # status table
    ax = fig.add_subplot(gs[2, 1:])
    ax.axis("off")
    rows = []
    for u in units:
        r = rar.loc[u]
        m = mor[(mor["unit"] == u)].dropna(subset=["n_eff"])
        low = m.loc[m["n_eff"].idxmin()] if len(m) else None
        ctl = ""
        if u in cmap.index:
            cm = cmap.loc[u]
            ctl = (f"{cm['control'][len(farm) + 1:]} ({cm['gap_months']:+d} mo)"
                   if cm["meets_R_SZ02_0"] else f"NONE (nearest {cm['gap_months']:+d} mo)")
        fl = sorted(iu.rows.loc[iu.rows["unit"] == u, "field_unit"].unique())
        flds = ", ".join(f[len(farm) + 1:-2] for f in fl) if len(fl) <= 4 else f"{len(fl)} fields pooled"
        rows.append([short(u).replace("\n", " ") if utype[u] == "T" else f"Control: {flds}",
                     str(iu.baseline_campaign[u]), str(int(r["n"])),
                     "-" if not np.isfinite(r["nstar"]) else f"{r['nstar']:.0f}",
                     "pass" if r["passes"] else "FAIL",
                     "" if low is None else f"{low['var']} {low['n_eff']:.0f}",
                     ctl, str(tex["texture_class"].get(u, "") or "none")])
    cols = ["Unit", "Baseline", "n", "n*", "Rarefaction", "Lowest n_eff", "Control (gap)", "Texture class"]
    t = ax.table(cellText=rows, colLabels=cols, loc="upper left", cellLoc="left", colLoc="left",
                 colWidths=[0.27, 0.08, 0.05, 0.05, 0.09, 0.11, 0.2, 0.15])
    t.auto_set_font_size(False)
    t.set_fontsize(7.5)
    t.scale(1, 1.25)
    for (i, j), cell in t.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.get_text().set_color(INK if i else INK_2)
        if i and j == 4 and cell.get_text().get_text() == "FAIL":
            cell.get_text().set_fontweight("bold")
        if i and j == 6 and cell.get_text().get_text().startswith("NONE"):
            cell.get_text().set_fontweight("bold")
    ax.set_title("Step 1 checks (rarefaction EW G-TYZ3-0; control timing R-SZ02-0)",
                 fontsize=9.5, color=INK, loc="left")

    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=lab)
               for lab, c in (("treatment field", TYPE_COLOR["T"]), ("control (pooled)", TYPE_COLOR["C"]))]
    fig.legend(handles=handles, loc="upper right", frameon=False, fontsize=9, labelcolor=INK, ncol=2)
    fig.suptitle(title, x=0.01, ha="left", fontsize=14, color=INK)
    fig.text(0.01, 0.955, f"Baseline inputs, ESALQ, {iu.depth} cm. Exchangeable cations in cmolc/dm3. "
                          "Box = median and quartiles; dots = individual samples.",
             fontsize=9, color=INK_2)
    fig.savefig(path, dpi=170, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return path


MC_VARS = ["pH", "Ca", "Mg", "K", "H_Al", "Al", "CEC7", "BS7"]


def mc_ranges(hb, year, path, title):
    """Per farmer x deployment year: the MC input range of each Unit mean.

    Thick bar = P16-P84 of the drawn means (P16 is the credited percentile, module §9.4),
    thin bar = P2.5-P97.5, open circle = mean of the raw baseline samples.
    """
    iu = hb.iu
    d = hb.draw()
    utype = iu.rows.groupby("unit")["type"].first()
    units = [u for u in iu.units if iu.baseline_campaign[u].year == year]
    units = sorted(u for u in units if utype[u] == "T") + sorted(u for u in units if utype[u] == "C")
    if not units:
        return None
    farm = iu.rows["farm"].iloc[0]
    plan = hb.plan().set_index("unit")
    lab = [f"{u[len(farm) + 1:-2]}  (m={plan.at[u, 'm']})" if utype[u] == "T"
           else f"Control {iu.baseline_campaign[u]}  (m={plan.at[u, 'm']})" for u in units]
    y = np.arange(len(units))[::-1]
    fig, axs = plt.subplots(2, 4, figsize=(16, 0.32 * len(units) * 2 + 3.2), sharey=True)
    for ax, var in zip(axs.flat, MC_VARS):
        _style(ax)
        ax.yaxis.grid(False)
        ax.xaxis.grid(True, color=GRID, linewidth=0.6)
        for yi, u in zip(y, units):
            x = d.loc[d["unit"] == u, var].to_numpy()
            p = np.percentile(x, [2.5, 16, 84, 97.5])
            c = TYPE_COLOR[utype[u]]
            ax.plot([p[0], p[3]], [yi, yi], color=c, linewidth=1.2, solid_capstyle="round")
            ax.plot([p[1], p[2]], [yi, yi], color=c, linewidth=5, solid_capstyle="round")
            raw = iu.rows.loc[iu.rows["unit"] == u, var] if var in iu.rows else None
            if raw is not None and raw.notna().any():
                ax.scatter(raw.mean(), yi, s=22, facecolor=SURFACE, edgecolor=INK, linewidth=1, zorder=4)
        ax.set_yticks(y, lab, fontsize=7.5)
        unit = UNIT.get(var, "cmolc/dm3")
        ax.set_title(f"{LABEL.get(var, var)} [{unit}]", fontsize=9.5, color=INK, loc="left")
    handles = [plt.Line2D([], [], color=TYPE_COLOR["T"], lw=5, label="treatment P16-P84"),
               plt.Line2D([], [], color=TYPE_COLOR["T"], lw=1.2, label="P2.5-P97.5"),
               plt.Line2D([], [], color=TYPE_COLOR["C"], lw=5, label="control (pooled)"),
               plt.Line2D([], [], marker="o", ls="", mfc=SURFACE, mec=INK, label="raw sample mean")]
    fig.legend(handles=handles, loc="upper right", frameon=False, fontsize=8.5, ncol=4, labelcolor=INK)
    fig.suptitle(title, x=0.01, ha="left", fontsize=14, color=INK)
    fig.text(0.01, 0.94 if len(units) > 8 else 0.9,
             f"Monte Carlo input means, {hb.n_iter} iterations, m = rows drawn per iteration "
             f"({hb.size}); values below LQ: {hb.censoring}.", fontsize=9, color=INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.9 if len(units) > 8 else 0.86))
    fig.savefig(path, dpi=170, facecolor=SURFACE)
    plt.close(fig)
    return path
