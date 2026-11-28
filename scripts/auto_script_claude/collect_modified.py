#!/usr/bin/env python
"""PSD をオラクル補正した PE (campaign_modified_PSD/) を集計し、元の campaign_all.csv と結合する。

使い方 (pe_campaign.py, collect_campaign.py と同じフォルダで):
  python collect_modified.py --posterior     # 1回目 (結果ファイルから事後分布の統計量も計算)
  python collect_modified.py --from-csv      # 2回目以降 (campaign_mod_runs.csv から集計だけ)
出力:
  campaign_mod_runs.csv  : 補正した PE だけ (窓ごと)
  campaign_all_mod.csv   : campaign_all.csv と結合したもの (wvar_vs_moments.py の入力)
  mod_std_z_table.csv    : 5条件の std(z) と比 (イベント単位ブートストラップの 68% 区間)
"""
import argparse
import glob
import json
import os
import numpy as np
import pandas as pd
from collect_campaign import posterior_stats, FREE

ROOT = "campaign_modified_PSD"
NOISES = ["gauss", "gauss_est", "real", "gauss_mod", "gauss_est_mod", "real_mod"]
RATIOS = [("real", "gauss"), ("real_mod", "real"), ("real_mod", "gauss"),
          ("real_mod", "gauss_mod"), ("gauss_mod", "gauss"),
          ("real", "gauss_est"), ("real_mod", "gauss_est_mod"), ("gauss_est_mod", "gauss")]
N_BOOT = 2000


def load_mod_runs(with_posterior):
    rows = []
    for fn in glob.glob(f"{ROOT}/*/*/w*/summary.json"):
        s = json.load(open(fn))
        r = dict(event=s["event"], noise=s["noise"], window=s["window"],
                 snr=s["optimal_snr"], t_win=s.get("t_win", np.nan),
                 t_minus_event=s.get("t_minus_event", np.nan))
        for k in FREE:
            r[f"z_{k}"] = s[k]["z"]
            r[f"p_{k}"] = s[k]["p"]
            r[f"in90_{k}"] = s[k]["in90"]
            r[f"w90_{k}"] = s[k]["width90"]
        r.update({f"inj_{k}": v for k, v in s.get("injection", {}).items()})
        r.update({f"deg_{k}": v for k, v in s["degeneracy"].items()})
        r["n_hit"] = s["contamination"]["n_hit"]
        r["n_windows"] = s["contamination"]["n_windows"]
        r.update({f"psdfac_{b}": v for b, v in s.get("psd_factors", {}).items()})
        if with_posterior:
            r.update(posterior_stats(os.path.dirname(fn)))
        rows.append(r)
    return pd.DataFrame(rows)


def std_table(all_df, rng):
    """5条件がすべてそろった窓だけで、std(z) と比を出す。区間はイベントを復元抽出。"""
    d = all_df[all_df.noise.isin(NOISES)]
    wide = d.pivot_table(index=["event", "window"], columns="noise",
                         values=[f"z_{p}" for p in FREE]).dropna()
    events = wide.index.get_level_values("event")
    uniq = np.unique(events)
    pos = {e: np.where(events == e)[0] for e in uniq}
    print(f"5条件そろった窓: {len(wide)} 個 / {len(uniq)} イベント")
    out = []
    for p in FREE:
        Z = {n: wide[(f"z_{p}", n)].values for n in NOISES}
        boot = {n: [] for n in NOISES}
        for _ in range(N_BOOT):
            idx = np.concatenate([pos[e] for e in rng.choice(uniq, len(uniq))])
            for n in NOISES:
                boot[n].append(Z[n][idx].std(ddof=1))
        boot = {n: np.array(v) for n, v in boot.items()}
        row = dict(param=p, N=len(wide))
        for n in NOISES:
            row[f"std_{n}"] = Z[n].std(ddof=1)
            row[f"std_{n}_lo68"], row[f"std_{n}_hi68"] = np.percentile(boot[n], [16, 84])
        for a, b in RATIOS:
            r = boot[a] / boot[b]
            row[f"{a}/{b}"] = Z[a].std(ddof=1) / Z[b].std(ddof=1)
            row[f"{a}/{b}_lo68"], row[f"{a}/{b}_hi68"] = np.percentile(r, [16, 84])
        out.append(row)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-csv", action="store_true")
    ap.add_argument("--posterior", action="store_true")
    a = ap.parse_args()
    mod = (pd.read_csv("campaign_mod_runs.csv") if a.from_csv
           else load_mod_runs(a.posterior))
    if not a.from_csv:
        mod.to_csv("campaign_mod_runs.csv", index=False)
    print(mod.groupby("noise").size().to_string())

    base = pd.read_csv("campaign_all.csv")
    allm = pd.concat([base, mod], ignore_index=True, sort=False)
    allm.to_csv("campaign_all_mod.csv", index=False)

    fac = mod.filter(like="psdfac_")
    if len(fac.columns):
        print("\n--- 補正の倍率 c_b の中央値 (帯域ごと) ---")
        print(mod.groupby("noise")[list(fac.columns)].median().round(3).T.to_string())

    t = std_table(allm, np.random.default_rng(0))
    t.to_csv("mod_std_z_table.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n--- std(z) (68% 区間はイベント単位ブートストラップ) ---")
    for _, r in t.iterrows():
        print(f"\n[{r.param}]  N={int(r.N)}")
        for n in NOISES:
            print(f"  {n:14s} {r[f'std_{n}']:.3f}  [{r[f'std_{n}_lo68']:.3f}, {r[f'std_{n}_hi68']:.3f}]")
        for x, y in RATIOS:
            k = f"{x}/{y}"
            print(f"  {k:26s} {r[k]:.3f}  [{r[k + '_lo68']:.3f}, {r[k + '_hi68']:.3f}]")


if __name__ == "__main__":
    main()
