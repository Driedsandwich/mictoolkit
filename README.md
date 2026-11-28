# mictoolkit

## Overview (English)

A small Python 3.12 toolkit prepared **before** the Machine Learning for Microscopy Hackathon 3. It was created on 2026-11-25 (JST), before the challenge release on 2026-12-14, and does not target any specific challenge.

- `mictoolkit.io`: loads NSID HDF5, Igor IBW and NumPy NPY into one shape (array, axes with units, quantity, unit, metadata). Suspicious units are kept as recorded and reported as warnings.
- `mictoolkit.validate`: simulates degradations (Gaussian and Poisson noise, dose, drift, blur, row jitter) and reports MAE and RMSE in the signal's unit with block-bootstrap 95% intervals.
- `mictoolkit.loop`: a closed acquisition loop with pluggable point selectors (random, row-order grid, farthest point, GP posterior standard deviation), budget and range guards, and a JSONL log that can be replayed.
- `mictoolkit.afm`: measures single pixels through the DTMicroscope AFM digital twin.
- `mictoolkit.eels`: sparse spectrum acquisition and empirical NMF component maps.
- `mictoolkit.mcp_server` and the CLI: the same functions as an MCP stdio server (dry-run by default, point, dose and time limits, root-confined paths, call log) and as command-line tools.

Status (details in [REPORT.md](REPORT.md)):

- I/O, validation, the loop, the CLI, the MCP server and the 11 tests were re-checked by reinstalling the package in a fresh environment.
- The GP selector works, but it did **not** reduce the number of measurements in our test. A grid laid out for the given budget reached the 5 nm target with 23 points, while GP needed 36 to 41. The GP and farthest-point selectors choose points from positions only; measured values do not change their choice.
- The EELS maps beat a mean-spectrum baseline and a nearest-pixel baseline, but are only 1 to 2% better than interpolating raw spectra from the 4 nearest measured pixels.
- All errors are offline scores against the original image. The digital twin returns stored pixels without noise, so these are not errors on a real instrument. The 5 nm target was chosen after the first loop results were seen.

Built with AI coding assistance. License: MIT ([LICENSE](LICENSE)). The data and the digital twin come from [DTMicroscope](https://github.com/pycroscopy/DTMicroscope) (MIT), which is not included in this repository.

## 概要（日本語）

顕微鏡データの読み込み、劣化に対する検証、少数点計測を比較する Python 3.12 パッケージです。入力データは手元の NSID H5、Igor Binary Wave（IBW）、NumPy NPY です。AFM の点計測をローカルの DTMicroscope で試せます。

**会期前の作成記録** 2026-11-25（日本時間）。12 月 14 日の課題発表の前に、課題に依らない汎用の道具として作りました。ライセンスは MIT（[LICENSE](LICENSE)）です。AI のコード支援を使って作り、別の新しい環境で入れ直して照らし直しました（結果は [REPORT.md](REPORT.md)）。

## セットアップ

`repo` には [DTMicroscope](https://github.com/pycroscopy/DTMicroscope)（MIT・このリポジトリには含めません）を clone したディレクトリ、`pkg` にはこの README のあるディレクトリの絶対パスを指定します。

```bash
repo=/path/to/DTMicroscope
pkg=/path/to/mictoolkit
run=$(mktemp -d)
cp -R "$pkg" "$run/project"
python3.12 -m venv "$run/venv"
cd "$run"
py="$run/venv/bin/python3.12"
"$py" -m pip install './project[afm,mcp,ml,test]'
export PYTHONPATH="$repo"
export MPLCONFIGDIR="$run/mpl"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
afm="$repo/data/AFM/PZT_final0001.h5"
```

読み込みと検証だけの場合は `"$py" -m pip install ./project` で利用できます。`afm` は AFM アダプター、`ml` は GP と EELS、`mcp` は stdio サーバー、`test` は pytest の追加依存です。

## 読み込みと検証

```bash
"$py" -m mictoolkit describe "$afm"
"$py" -m mictoolkit load "$afm" --channel HeightRetrace
"$py" -m mictoolkit validate "$afm" --channel HeightRetrace \
  --gaussian-sigma 2e-9 --drift 0.5 1 --blur-sigma 0.7 --row-jitter 0.25 --seed 7
```

`describe` でチャネルを列挙できます。`load` コマンドは要約を JSON で返し、`--save height.npy` を指定すると配列も保存します。Python からは配列と軸が直接得られます。

```python
from mictoolkit.io import load
from mictoolkit.validate import Degradation, compare, degrade

path = "/path/to/DTMicroscope/data/AFM/PZT_final0001.h5"
data, axes, quantity, unit, meta = load(path, channel="HeightRetrace")
observed = degrade(data, Degradation(gaussian_sigma=2e-9), seed=7)
rows = compare(data, observed, unit, bootstrap=500, block_size=8)
```

- `axes` は `name`、`unit`、`values` を持つ辞書のリストです。NSID は HDF5 内のフルパスか一意の信号名でチャネルを選択します。省略時はパス昇順の先頭です。単位の異常は `meta["warnings"]` に残します。IBW の要素ラベルは `meta["axis_element_labels"]`、波形の注記は `meta["note"]` に入ります。NPY の軸はインデックスで、物理単位は `None` です。
- 比較表の MAE、RMSE、95% 区間は入力信号と同じ単位です。2D の区間は画像内のペア画素をブロックごと再標本化した百分位区間です。比較法は入力のまま、3×3 メディアン、任意の `method=` 関数です。
- ドリフトは最終走査行での縦・横変位、ぼけと走査行ずれは標準偏差を画素で指定します。`poisson_peak` は非負画像の最大強度における全線量時の期待カウントです。`dose_fraction` を小さくすると期待カウントが減り、出力を元の強度尺度に戻します。

## 閉ループとリプレイ

```bash
"$py" -m mictoolkit loop "$afm" --points 50 --seed 7 \
  --max-dose 50 --max-time 50 --log-dir logs
"$py" -m mictoolkit replay logs/uncertainty.jsonl
"$py" -m mictoolkit benchmark "$afm" --points 50 --target-rmse 5e-9 --seeds 7 17 27
```

- `loop` は測定回数ごとの全画像 MAE・RMSE を CSV、RMSE の曲線を PNG に書きます。`random` は未測定点から一様、`grid` は固定した格子を行順、`uncertainty` は最近傍の観測点から最も遠い点を選びます。`--policies gp` なら Matérn カーネルの GP 事後標準偏差を使います。AFM の再構成は共通の最近傍法です。
- `grid` は予算の点数（例 50 点）向けの格子を上の行から順に埋めます。予算の途中の点数では下の行が空くので、途中の点数どうしを比べると `grid` が不利になります。点数を先に決められる時は、その点数で格子を組み直して比べてください（[REPORT.md](REPORT.md) の GP の節）。
- `uncertainty` と `gp` は、どちらも測った値を使わず位置だけで次の点を決めます（空間を埋める選び方）。同じ位置に別の値を与えても同じ点を選びます。
- `mictoolkit.loop.acquire(region, measure, selector, budget, ...)` の `selector(region, observations, rng, limit)` と `measure(point)` を差し替えられます。点は NumPy の先頭 2 軸のインデックスです。`Region` の境界は `(row_min, row_end, col_min, col_end)` で上端を含みません。重複点と範囲外の点は測定前に拒否します。測定値にはスカラーと一次元ベクトルが使えます。
- `Budget` は測定回数、点ごとに指定した線量、予定時間（秒）を集計します。`--target-rmse` は指定単位での初回到達時に止まります。AFM 例の誤差はオフラインの既知の元画像から算出します。実計測で使う場合の誤差指標は呼び出し側の `score` で指定します。
- `replay` はログの点、費用、順番、停止理由を検査し、採点済みの行を返します。デジタルツインの再起動を要しません。

## EELS の疎な成分地図

```bash
stem="$repo/data/STEM/SI/test_stem.h5"
"$py" -m mictoolkit eels "$stem" --points 50 --policy uncertainty --components 3 --seed 7 --npz maps.npz
```

点ごとの測定でスペクトルを取得し、取得分の非負行列因子分解（NMF）で基底を学習します。その基底への非負最小二乗係数を、近い観測点から逆距離の二乗で補間します。`maps.npz` の `maps` は空間 2 軸×成分、`basis` は成分×エネルギー、`points` は取得画素です。`energy`、`axis0`、`axis1` に元の軸値が入ります。成分は経験的なスペクトル因子であり、元素同定は未確認です。`--evaluate` で未取得画素を別途ファイルから読み、地図確定後に評価します。

## MCP とテスト

MCP クライアントから、次の stdio コマンドを新しい `audit.jsonl` パスで起動します。

```bash
"$py" -m mictoolkit.mcp_server --dataset-root "$repo/data" --replay-root "$run" --audit "$run/audit.jsonl"
```

公開ツールは `describe_dataset`、`analyze`、`validate`、`propose_next_measurement`、`replay` です。ファイルの参照先は起動時のルート内に限ります。既定の `dry_run=true` は形状・パラメータの確認や候補の提示に使い、分析の統計、検証の劣化計算、リプレイのログ解析には `dry_run=false` を指定します。IBW の形状確認は波形をデコードします。測定提案は両モードで読み取り専用です。サーバー上限は 50 点、線量 50 予算単位、予定時間 60 秒、提案領域 262,144 画素です。呼び出し順、ツール名、時刻、モード、成否を JSONL に記録します。

```bash
MICROTOOLKIT_REPO="$repo" "$py" -m pytest -q -s -p no:cacheprovider --basetemp "$run/pytest" "$run/project/tests"
```

実行環境、読んだファイルの一覧、実測した結果は [REPORT.md](REPORT.md) に、閉ループの曲線は [results/](results/) に置いています。
