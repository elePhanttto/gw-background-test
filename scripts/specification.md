例の検定，割と簡単に作れそうなのでチョット仕様をまとめてみた

OS: Windows11

> 何をしているのかをコメントアウトで書いてもらう

- 1: 任意のイベントの前後の背景ノイズの正規化したq-transformed energyを計算する(GWPyのq-gram moduleを使う．4096秒間のうち，off-sourceな部分200箇所を等間隔に選ぶ👈️これは再現性のため)
- 2: 合成ガウスノイズも作っておく
- 3: 論文をベースにKSテスト(scipyのkstestモジュール)，ADテスト，カイ二乗検定を行う(ただし，計算資源の都合上，カイ二乗検定はサンプル数が10^6のため，p値の下限は10^(-6))
- 4: 横軸は時間(合体時刻からの差)・縦軸が各テストのp値(GW190412_adtest_H1.png/GW190412_chi2test_H1.png/GW190412_kstest_H1.png など)
- 5: kstestのp値の分布及び，q-transformed energyの分布もプロットする(GW190412_pvalue_hist_H1.png/GW190412_dist_check_H1など)
- 6: txtファイルは，q-transformed energyの分布について，裾(y>4)の部分が指数分布からどのくらい離れているか
- 7: ADテストでは，A^2統計量自体もプロットする(GW190412_a2_H1.pngなど)
- 8: 周波数ごとのq-transformedエネルギーの分布は，ホワイトニングがうまく行っているかどうかを見るためのものですが，今のところあまり気にしなくても良いと思います
- 9: q-transformed energyは時間方向に相関があるため(小さいp値がたくさん出る原因)，合成ガウスノイズをシミュレーションし，自己相関関数が0になる値を参考にタイルを間引いています!
- 10: `plot_bg...py`の自己相関関数についてはこちらの記事を参考にしてください: https://ja.wikipedia.org/wiki/%E8%87%AA%E5%B7%B1%E7%9B%B8%E9%96%A2
- 11: AIさんなどが読み込めるよう，結果をCSVファイルに出力するようにしています
- 12: 周波数ごとに同様のテストを行う`band`バージョンもあります．
- 13: ホワイトニングの設定を変えて比較できる`fftsetting`バージョンもあります

As that test seems fairly straightforward to put together, I’ve summarised the specifications briefly.

> Please include a comment explaining what the code is doing

- 1: Calculate the normalised q-transformed energy of the background noise before and after an arbitrary event (using the q-gram module in GWPy. Select 200 off-source sections at regular intervals from the 4096-second period 👈️ This is for reproducibility)
- 2: Generate synthetic Gaussian noise as well
- 3: Based on the paper, perform the KS test (using the `kstest` module in SciPy), the AD test and the chi-squared test (however, due to computational resource constraints, the chi-squared test uses a sample size of 10⁶, so the lower bound for the p-value is 10⁻⁶)
- 4: The x-axis represents time (difference from the merger time) and the y-axis represents the p-values for each test (e.g. GW190412_adtest_H1.png, GW190412_chi2test_H1.png, GW190412_kstest_H1.png)
- 5: Plot the distribution of the p-values from the k-test and the distribution of the q-transformed energy (e.g. GW190412_pvalue_hist_H1.png, GW190412_dist_check_H1, etc.)
- 6: The txt file shows, with regard to the distribution of q-transformed energy, how far the tail (y > 4) deviates from an exponential distribution
- 7: For the AD test, plot the A² statistic itself as well (e.g. GW190412_a2_H1.png)
- 8: The distribution of q-transformed energy by frequency is intended to check whether the whitening process has been carried out correctly, but for the time being, I do not think it is necessary to pay too much attention to this
- 9: As q-transformed energy is correlated in the time domain (which causes a large number of small p-values to be produced), we simulate composite Gaussian noise and thin out the tiles based on the value at which the autocorrelation function becomes zero!
- 10: For details on the autocorrelation function in `plot_bg...py`, please refer to this article: https://ja.wikipedia.org/wiki/%E8%87%AA%E5%B7%B1%E7%9B%B8%E9%96%A2
- 11: I’ve set it up to output the results to a CSV file so that tools such as AI can read them.
- 12: You can test backgrounds deviding frequency into some BLOCKS with `background-test...band.py`
- 13: You can compare results with changing whitening settings with `background-test...fftsetting.py`

---

About blockwise version(Blockwise版について)

- PSDの変動を考慮して，ホワイトニングの期間を256秒・128秒・64秒・32秒に変えて同じ計算をしています
- Considering change of PSD, we calculate in the same way while changing whitening duration, 256 s,128 s,64 s,32 s.

---

About wav.py(`wav.py`について)

- audacityなどで読み込むことを考えて，ホワイトニングした歪データをwavファイルに変換できるようにしています
- You can convert whitened data into a .wav file in order to use in audacity

---

ベイズ推定`...band_frac.py`について

- https://journals.aps.org/prd/abstract/10.1103/PhysRevD.108.063016
- `band`バージョンをベースに作る(30-80Hz,80-120Hz,120-250Hz,250-500Hz)
- Q=8で固定(再現のため)
- 以前の残差テストと同じ様に，信号のない部分を選ぶようにした
- まずはAVERAGE tile power(`q_gram(qrange=[Q,Q], frange=[fmin, fmax], snrthresh=0, norm='mean')`を用いる)
- 式(4)の$\alpha_1$は$\lambda=0.5$固定?(実際には$\lambda=1$ by Claude)👉️lambda = 1.0だと本来ガウシアンな成分を拾えないため，中央値をベースにlambdaを変える感じで
- 式(4)の$\alpha_2$は$\sigma,\nu$?
- 結局，ベイズ推定する$\alpha = (F,\sigma,\nu)$?
- NUTSは非効率
- パラメータ空間全体を調べて，対数尤度を計算する(3次元)(`bgtest_grid.py`)
- ただしFのみ対数一様分布
- 各パラメータ(自由度$\nu$，非ガウス成分の期待値$\mu_{ng}$，$F$)の事後分布をコーナープロット
- fractional powerの事後分布も描く
- "fractional power"の定義を確認
- based on `band` version
- fixed Q = 8 for reproduction
- Pick up 200 segments without signal like the previous residual test 
- first, average tile power(use `q_gram(qrange=[Q,Q], frange=[fmin, fmax], snrthresh=0, norm='mean')`)
- Is $\alpha_1$ in Equation (4) fixed at $\lambda = 0.5$? (Actually, $\lambda = 1$ according to Claude) 👉️ Since $\lambda = 1.0$ would fail to capture the inherently Gaussian component, we should adjust $\lambda$ based on the median.
- Is $\alpha_2$ in Equation (4) equal to $\sigma$ and $\nu$?
- Ultimately, is $\alpha = (F, \sigma, \nu)$ the parameter we estimate using Bayesian inference?
- NUTS is not efficient
- Research whole parameter space and Calculate log likelihood(`bgtest_grid.py`)
- F's prior is log uniform distribution
- Plot the posterior distributions for each parameter (degrees of freedom $\nu$, expected value of the non-Gaussian component $\mu_{ng}$, and $F$) on a corner plot
- Also plot the posterior distribution of the fractional power

---
About `top_tiles.py`

- 巨大タイルのイベントがどの部分にあるかをCSVに出力します
- Output a csv file about where big tiles exist

---

About `auto-script-claude`

- 多数のイベントについて背景テストとパラメータ推定を行います
- 詳しくは`auto-script-claude/README.md`を読んでください
- Do parameter estimation and background test of many events
- Read auto-script-claude/README.md

---

About `z_t_test.py`

- `auto-script-claude`でパラメータ推定+背景テストを行った結果(`campaign_all.csv`)をベースに，イベントごとの各統計量の平均値・標準偏差を調べます
- 背景ノイズの状態(real vs gauss_est,gauss_est vs gauss)について，各統計量の平均値・標準偏差のt検定を行います
- Investigate mean and std of z based on results of parameter estimation and background test on `auto-script-claude ` (campaign_all.csv`)
- Do t test on mean and std of z about background noise status(real vs gauss_est,gauss_est vs gauss)

各統計量について About statistics

1. $z = \frac{|x-u|}{\sigma}$
   1. $x$ is median
   2. $u$ is true value
   3. $\sigma$ is standard deviation of posterior
2. $post_std = \sigma$
3. $post_skew = \frac{\mu_3}{\sigma^3}$
   1. It describes posterior asymmetry
   2. $\mu_n = mean((X-\bar(X))^n)$
   3. $X$ is a sample
   4. $\bar(X)$ is mean of posterior
4. $post_kurt = \frac{\mu_4}{\sigma^4} -3$
   1. It describes weight at the tails of posterior

---

About `auto_script_claude/zure.py`

- 各窓のホワイトニング後の背景ノイズ(real,gauss_est,gauss)の分散(ホワイトノイズであればPSDを$S$として，$sigma^2 = \frac{ST}{2}$が期待される)を計算
- この分散の比とzの分散の比(real/gauss)を調べる
- Calculate the variance of the background noise (real, gauss_est, gauss) after whitening for each window (for white noise, where the PSD is denoted by $S$, $sigma^2 = \frac{ST}{2}$ is expected)
- Examine the ratio of this variance to the variance of $z$ (real/gauss_est)

---

About `wvar_vs_moments.py`,`wvar_vs_stdzratio.py`

- 各窓のホワイトニング後のノイズの分散と各統計量の相関を見る
- `wvar_vs_stdzratio.py`については，イベントごとのノイズの分散の平均とstd(z)の比の相関も見ることができる
- Examine the variance of noise after whitening for each window and the correlations between the various statistical measures
- With regard to `wvar_vs_stdzratio.py`, it is also possible to examine the correlation between the mean of the event-by-event noise variance and the ratio of this to std(z)