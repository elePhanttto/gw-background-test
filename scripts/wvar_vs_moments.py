#!/usr/bin/env python
"""白色化したノイズの分散 (横軸) と、窓ごとの real と gauss_est の違い (縦軸) の関係を調べる。

縦軸 (窓ごと, 同じ窓 = 同じ注入値どうしで比べる)
  dz2       : z_real^2 - z_est^2                 (誤差の過小評価の増え方; ビンでは平均)
  std_ratio : post_std_real / post_std_est       (事後分布の幅の比; ビンでは中央値)
  skew_diff : post_skew_real - post_skew_est     (事後分布の歪度の差; ビンでは中央値)
  kurt_diff : post_kurt_real - post_kurt_est     (事後分布の尖度の差; ビンでは中央値)
  ※ --cmp / --ref で比べる2条件を変えられる (既定 real vs gauss)。
     例: --cmp real_mod --ref gauss_est_mod  (オラクル補正後: 相関が消えるか)
         --cmp real_mod --ref real            (補正でどれだけ減るか)
横軸 (--x で選ぶ)
  ratio : wvar_real / wvar_gauss_est
  real  : wvar_real だけ (既定; 基準が gauss なら gauss_est のゆらぎを混ぜない)
  est   : wvar_gauss_est だけ (対照: gauss_est 側のゆらぎの効果)

検定は窓ごとの Spearman 相関 (約2300点)。ビンの図は傾向を見るためのもの。

使い方
  python wvar_moment.py                            # real vs gauss, 横軸 wvar_real (既定)
  python wvar_moment.py --x ratio --ref gauss_est   # 以前の比較
  python wvar_moment.py --campaign campaign_all_mod.csv --band 20_150 --cmp real_mod --ref gauss_est_mod
出力
  wvar_vs_moments_{band}_{x}[_{cmp}_vs_{ref}].png, ..._spearman.csv
"""
import argparse
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FREE = ["chirp_mass", "mass_ratio", "luminosity_distance", "theta_jn"]
PARAM_TITLES = {
    "chirp_mass": r"Chirp mass $\mathcal{M}$",
    "mass_ratio": r"Mass ratio $q$",
    "luminosity_distance": r"Luminosity distance $d_L$",
    "theta_jn": r"Inclination $\theta_{jn}$",
}
# (キー, 縦軸ラベル, 基準線, ビンでの集約方法)
def metrics(cmp, ref):
    a, b = cmp.replace("_", " "), ref.replace("_", " ")
    return [
        ("dz2", rf"$z^2$ ({a}) $-$ $z^2$ ({b})", 0.0, "mean"),
        ("std_ratio", rf"$\sigma_\mathrm{{post}}$ ratio ({a} / {b})", 1.0, "median"),
        ("skew_diff", f"post skew diff ({a} - {b})", 0.0, "median"),
        ("kurt_diff", f"post kurt diff ({a} - {b})", 0.0, "median"),
    ]
X_COL = {"ratio": "ratio_real_est_{b}", "real": "wvar_real_{b}", "est": "wvar_gauss_est_{b}"}
X_LABEL = {"ratio": "whitened noise variance ratio real/gauss_est",
           "real": "whitened noise variance (real)",
           "est": "whitened noise variance (gauss_est)"}


def load(campaign, wvar, cmp="real", ref="gauss_est"):
    """窓ごとに cmp と ref の列を横に並べ、白色化した分散と結合する (両方そろった窓だけ)"""
    d = pd.read_csv(campaign)
    cols = [f"{q}_{p}" for p in FREE for q in ("z", "post_std", "post_skew", "post_kurt")]
    wide = d[d.noise.isin([cmp, ref])].pivot_table(
        index=["event", "window"], columns="noise", values=cols).reset_index()
    wide.columns = ["_".join(c for c in col if c) for col in wide.columns]  # 例 z_chirp_mass_real
    need = [f"z_{p}_{n}" for p in FREE for n in (cmp, ref)]
    missing = [c for c in need if c not in wide.columns]
    if missing:
        raise SystemExit(f"{campaign} に {missing[:2]} などの列がありません (noise={cmp}/{ref} の PE は集計済み?)")
    wide = wide.dropna(subset=need)
    m = pd.read_csv(wvar).merge(wide, on=["event", "window"])
    for p in FREE:
        m[f"dz2_{p}"] = m[f"z_{p}_{cmp}"] ** 2 - m[f"z_{p}_{ref}"] ** 2
        m[f"std_ratio_{p}"] = m[f"post_std_{p}_{cmp}"] / m[f"post_std_{p}_{ref}"]
        m[f"skew_diff_{p}"] = m[f"post_skew_{p}_{cmp}"] - m[f"post_skew_{p}_{ref}"]
        m[f"kurt_diff_{p}"] = m[f"post_kurt_{p}_{cmp}"] - m[f"post_kurt_{p}_{ref}"]
    return m


def binned(x, y, edges, how, rng, n_boot=1000):
    """x のビンごとに y を集約 (mean か median) し、68% ブートストラップ区間を付ける"""
    f = np.mean if how == "mean" else np.median
    out = []
    for l, r in zip(edges[:-1], edges[1:]):
        k = (x >= l) & (x < r)
        if k.sum() < 10:
            continue
        yy = y[k]
        boot = f(yy[rng.integers(0, yy.size, size=(n_boot, yy.size))], axis=1)
        out.append((np.median(x[k]), f(yy), np.percentile(boot, 16), np.percentile(boot, 84)))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", default="campaign_all.csv")
    ap.add_argument("--wvar", default="window_whitened_var.csv")
    ap.add_argument("--band", default="20_150", choices=["20_60", "60_200", "20_1024", "20_150"])
    ap.add_argument("--cmp", default="real", help="比べる側 (例 real_mod)")
    ap.add_argument("--ref", default="gauss", help="基準 (例 gauss_est, gauss_est_mod, real)")
    ap.add_argument("--x", default="real", choices=list(X_COL))
    ap.add_argument("--nbins", type=int, default=6)
    a = ap.parse_args()
    rng = np.random.default_rng(0)

    m = load(a.campaign, a.wvar, a.cmp, a.ref)
    METRICS = metrics(a.cmp, a.ref)
    x_col = X_COL[a.x].format(b=a.band)
    print(f"窓の数: {len(m)}   横軸: {x_col}   縦軸: {a.cmp} vs {a.ref}")
    edges = np.quantile(m[x_col], np.linspace(0, 1, a.nbins + 1))   # 分位点で切る (各ビンの窓数がそろう)
    edges[-1] += 1e-9

    fig, axes = plt.subplots(len(METRICS), len(FREE), figsize=(4.2 * len(FREE), 3.2 * len(METRICS)),
                             sharex=True)
    rows = []
    for i, (key, ylab, base, how) in enumerate(METRICS):
        for j, p in enumerate(FREE):
            ax = axes[i, j]
            col = f"{key}_{p}"
            v = m[[x_col, col]].replace([np.inf, -np.inf], np.nan).dropna()
            x, y = v[x_col].values, v[col].values
            rho, pv = stats.spearmanr(x, y)
            rows.append(dict(metric=key, param=p, cmp=a.cmp, ref=a.ref, N=len(v), rho=rho, p_value=pv))

            ax.plot(x, y, ".", ms=1.5, alpha=0.12, color="0.4")          # 各窓 (薄く)
            b = binned(x, y, edges, how, rng)
            ax.errorbar(b[:, 0], b[:, 1], yerr=[b[:, 1] - b[:, 2], b[:, 3] - b[:, 1]],
                        fmt="o-", capsize=3, color="C0", label=f"bin {how}")
            ax.axhline(base, color="crimson", ls="--", lw=1)
            # 外れ値で軸が伸びないよう、ビンの点が必ず入る範囲で 2-98% に切る
            lo, hi = np.percentile(y, [2, 98])
            lo, hi = min(lo, b[:, 2].min()), max(hi, b[:, 3].max())
            span = max(hi - lo, 1e-3)
            ax.set_ylim(lo - 0.1 * span, hi + 0.15 * span)
            ax.text(0.04, 0.94, rf"$\rho={rho:+.3f}$ ($p={pv:.2g}$)", transform=ax.transAxes,
                    fontsize=8.5, va="top",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8, edgecolor="none"))
            ax.set_xscale("log")
            ax.grid(True, alpha=0.25)
            if i == 0:
                ax.set_title(PARAM_TITLES[p], fontsize=11, fontweight="bold")
            if j == 0:
                ax.set_ylabel(ylab, fontsize=9)
            if i == len(METRICS) - 1:
                ax.set_xlabel(f"{X_LABEL[a.x]} ({a.band.replace('_', '-')} Hz)", fontsize=8)
    axes[0, 0].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    tag = f"{a.band}_{a.x}_{a.cmp}_vs_{a.ref}"
    fig.savefig(f"wvar_vs_moments_{tag}.png", dpi=150)
    plt.close(fig)

    s = pd.DataFrame(rows)
    s.to_csv(f"wvar_vs_moments_{tag}_spearman.csv", index=False)
    pd.set_option("display.width", 160)
    print(s.round(4).to_string(index=False))
    print(f"-> wvar_vs_moments_{tag}.png, wvar_vs_moments_{tag}_spearman.csv")


if __name__ == "__main__":
    main()