# 注入キャンペーン解析一式（2026-11-28 時点）

LIGO L1 の O3 イベント周辺の背景ノイズに信号を注入して Bilby/dynesty で PE を回し、
**実ノイズ（real）と真の PSD のガウスノイズ（gauss）で較正（std(z)）がどれだけ違うか**、
その原因が **PSD と窓のパワーのずれ（非定常性）** かを調べるためのスクリプト群。

- 本線の比較：**real vs gauss**（11/24 に gauss_est 基準から変更）
- gauss_est は補助（PSD 推定誤差だけを含む「つもり」の対照。ビンごとのずれが大きく、基準としては不十分な可能性あり）
- *_mod は PSD のオラクル補正（改善の**上限**を見る実験。実解析では使えない）

---

## 必要なファイル

| ファイル                                                  | 役割                                                                                                                              |
| --------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| `bgtest_func.py`, `bgtest_func_frac.py`, `bgtest_grid.py` | 背景テスト（fp）の関数。`bg_auto.py` が import する                                                                               |
| `make_event_list.py`                                      | GWOSC から O3 の confident イベントを取得し、L1 の 4096 s HDF5 をダウンロードして `events.csv` を作る                             |
| `bg_auto.py`                                              | 1 イベントの背景テスト（real と sim）。過渡・エピソード窓を `{name}_L1_bg_windows.json` に保存                                    |
| `pe_campaign.py`                                          | 注入 + PE 本体（下記）                                                                                                            |
| `collect_campaign.py`                                     | `campaign/` を集計して `campaign_all.csv` を作る（`posterior_stats`, `FREE`, `background_metric`, `fp_csv_path` を他から import） |
| `zure.py`                                                 | 各窓の注入前ノイズの**白色化した分散**を測り `window_whitened_var.csv` を作る                                                     |
| `make_mod_jobs.py`                                        | オラクル補正 PE のジョブリストを作る                                                                                              |
| `collect_modified.py`                                     | `campaign_modified_PSD/` を集計し、元の結果と結合                                                                                 |
| `v2/z_t_test.py`                                          | イベント単位の対応のある t 検定・Wilcoxon（std(z)、中心・幅の分解）                                                               |
| `v2/wvar_vs_stdzratio.py`                                 | 白色化した分散のビンごとの std(z) 比（√x 線と比較）                                                                               |
| `wvar_moment.py`                                          | 白色化した分散と z²・事後分布の幅などの窓単位 Spearman 相関                                                                       |
| `v2/fp_spearman.py`                                       | イベント単位の fp と std(z) 比・事後分布の統計量の相関                                                                            |
| `fp_vs_centre.py`                                         | （旧版）fp と center_factor / zrms_ratio の比較。**gauss_est→real のまま**なので、使うなら `A = "gauss"` に変更                   |
| `run_all.sh`                                              | イベント取得〜背景テスト〜PE を順に並列実行（PE の結果がある窓は飛ばす）                                                          |

---

## pe_campaign.py の設定

| 項目           | 値                                                                                                             |
| -------------- | -------------------------------------------------------------------------------------------------------------- |
| 解析窓         | 8 s（合体後 2 s）、fs = 2048 Hz、f_min = 20 Hz                                                                 |
| PSD            | 窓の直前 128 s（間隔 2 s）を median Welch（8 s セグメント、4 s ずらし＝50% overlap、31 セグメント、tukey 0.1） |
|                | ※ bilby_pipe の既定は off-source median Welch で min(32T, 1024 s) = 256 s。修論で明記する                      |
| 波形           | IMRPhenomPv2、f_ref = 50 Hz                                                                                    |
| 自由パラメータ | chirp_mass, mass_ratio, luminosity_distance, theta_jn（他は固定）                                              |
| サンプラー     | dynesty, nlive = 500, npool = 1                                                                                |
| 窓の除外       | イベント ±11 s、白色化後 6σ 超・NaN・データ端、`bg_windows.json` の過渡・エピソード窓                          |
| シード         | 注入 = 1000 + i、ノイズ = 50000 + i（条件をまたいで共通 → 同じ窓は同じ注入・同じノイズ）                       |

### ノイズ条件 `--noise`

| 条件                                       | 中身                                                                                                         | 出力先                   |
| ------------------------------------------ | ------------------------------------------------------------------------------------------------------------ | ------------------------ |
| `real`                                     | 実ノイズ + 直前 128 s の推定 PSD                                                                             | `campaign/`              |
| `gauss`                                    | その推定 PSD を「真の PSD」とした合成ガウス（PSD は真値）                                                    | `campaign/`              |
| `gauss_est`                                | 合成ガウスを 146 s 作り、real と同じ手順で PSD を推定し直す                                                  | `campaign/`              |
| `real_mod` / `gauss_mod` / `gauss_est_mod` | 上の各条件で、注入**前**のノイズの帯域ごとの白色化した分散 c_b を測り、PSD を c_b·S に置き換えてから注入・PE | `campaign_modified_PSD/` |

- 補正帯域：20/30/40/60/80/100/150/250/500/1024 Hz（`MOD_EDGES`）。c_b は `summary.json` の `psd_factors` に保存。
- 同じノイズで自分を白色化する過剰適合は 1/ビン数 程度（20–30 Hz で約 1%）。

---

## 使い方

### 0. 準備（イベントと背景テスト）
```bash
python make_event_list.py --max 3                 # まず 3 イベントで試す
cut -d, -f1 events.csv | tail -n +2 | xargs -P 3 -I{} python bg_auto.py --event {}
python pe_campaign.py --event GW200129_065458 --list          # 除外窓・汚染率の確認
python pe_campaign.py --event GW200129_065458 --autoprior 300 # dL prior を自動調整（events.csv の prior 列を更新）
```

### 1. 本番の PE（real / gauss / gauss_est）
```bash
bash run_all.sh 40 10          # 1 イベント 40 窓、10 並列
python collect_campaign.py --posterior     # → campaign_all.csv
python zure.py                             # → window_whitened_var.csv
```

### 2. オラクル補正 PE
```bash
# 元の 3 条件がそろった窓から、固定シードで 20 イベントを選ぶ
python make_mod_jobs.py --mode events --n 20 --noises real_mod,gauss_mod,gauss_est_mod > jobs_mod.txt
cat jobs_mod.txt | xargs -P 10 -L 1 sh -c \
  '[ -f campaign_modified_PSD/$0/$2/w$(printf %03d $1)/summary.json ] || python pe_campaign.py --event $0 --window $1 --noise $2'
python collect_modified.py --posterior     # 1 回目
python collect_modified.py --from-csv      # 2 回目以降（集計だけ）
```
出力：`campaign_mod_runs.csv`、`campaign_all_mod.csv`、`mod_std_z_table.csv`（6 条件の std(z) と比、イベント単位ブートストラップの 68% 区間）。

### 3. 検定と図
```bash
python v2/z_t_test.py                                   # real vs gauss（76 イベント）
python v2/z_t_test.py --csv campaign_all_mod.csv --pairs gauss:real_mod,gauss_mod:real_mod,gauss:gauss_mod
python v2/wvar_vs_stdzratio.py --band 20_150            # 主図：std(z) 比 vs 白色化した分散
python v2/wvar_vs_stdzratio.py --campaign campaign_all_mod.csv --cmp real_mod --ref gauss_mod
python wvar_moment.py --band 20_150                     # 既定 real vs gauss, x = real
python wvar_moment.py --band 20_60 ; python wvar_moment.py --band 60_200   # パラメータごとの周波数依存
python v2/fp_spearman.py                                # fp との相関（real vs gauss）
```

---

## 注意点

- **zure.py の比**：`ratio_real_est_*` は real/gauss_est。基準を gauss にした今は、`wvar_real_*`（gauss では定義上 ≈1）をそのまま x 軸に使う（`--x real`）。`zure.py` の `BANDS` は (20,60), (60,200), (20,1024), (20,150)。帯域を足したら再実行。
- **白色化した分散の値の意味**：各ビンの比は平均 1 の指数分布（中央値 ln2）。窓の値はビンの平均。gauss_est で約 1.08 になるのは推定 PSD の揺らぎによるイェンセンのバイアス（median Welch、実効セグメント数 ≈ 21）。std(z) への効果は √1.08 ≈ 1.04 程度。
- **fp_vs_centre.py**：`from scripts.auto_script_claude.collect_campaign import ...` はフォルダ構成依存。同じフォルダに置くなら `from collect_campaign import ...` に直す。
- **イベント名**：events.csv 由来はフル名（`GW200129_065458`）。旧 3 イベント（短い名前）とは別扱い。
- **SNR の偏り**：感度の悪いイベントでは SNR が低めに偏るので、`--autoprior` でイベントごとの dL prior を使う。
- **データの欠け**：NaN を含むデータでは窓が少なくなるイベントがある。

## 計算時間の目安
1 run ≈ 1 時間（nlive = 500, npool = 1）。

> 時間 ≈（条件数 × 窓の数 × イベント数 × 1 run）÷ 同時実行数

| 規模                                               | run 数  | 10 並列   |
| -------------------------------------------------- | ------- | --------- |
| 76 イベント × 30 窓 × 3 条件（本番, 実績 約 6900） | 約 6900 | 約 1 か月 |
| オラクル補正 20 イベント × 30 窓 × 1 条件          | 600     | 約 2.5 日 |
| 同 × 3 条件                                        | 1800    | 約 1 週間 |

速くする手段：nlive 500→250（約 2 倍）、計算機を足す、relative binning（約 1 桁、導入の手間あり）、本格的な大規模化は DINGO。