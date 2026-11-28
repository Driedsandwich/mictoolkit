# mictoolkit 実行報告

**会期前の作成記録** 2026-11-25（日本時間）。12 月の課題内容は未確認（課題に依らない汎用の道具として作成）。以下の実行は [DTMicroscope](https://github.com/pycroscopy/DTMicroscope)（MIT）の付属データとデジタルツインと CPU を使用した。

| 範囲 | 結果 |
| --- | --- |
| 1 読み込み、2 検証、3 AFM の閉ループ、4 CLI | 動作を確かめた |
| 5 MCP の SDK クライアント往復、6 pytest 11 件 | 動作を確かめた |
| 7 AFM 上でガウス過程（GP）を 3 シード比較 | 動く。ただし測る回数が減るとは言えない（予算の点数で組んだ格子は 23 点で目標に届き、GP は 36〜41 点） |
| 8 EELS の疎なスペクトル取得と経験的成分地図 | 動く。ただし近い 4 点の生のスペクトルの補間より 1〜2% 良いだけ |

同じ日に、別の新しい環境でこのパッケージを入れ直し、次を独立に照らし直した: pytest 11 件が通る（飛ばし 0）・曲線の CSV と PNG がバイト単位で一致・閉ループで測った 150 点の値が元の像の画素と一致・全画素の RMSE を別の式で出し直して一致・7 つの CLI 命令が通る。GP と EELS の基準の手の比べは、その照らし直しで足した（各節の末）。

**読む時の注意**: 誤差はすべて元の像を正解に置いたオフラインの採点。デジタルツインは保存された画素を雑音なしで返すので、実の装置での誤差ではない。全画素 RMSE の目標 5 nm は、閉ループの最初の結果を見た後に決めた。EELS の成分の元素の帰属とエネルギーの校正は未確認。

## 実行環境

各検証の作業・出力先は `mktemp -d` で作成。以下の実行コマンドでは `venv` がその場で作成した仮想環境、`run` が各実行の一時ディレクトリ、`repo` が DTMicroscope を clone したディレクトリ、`pkg` がこのリポジトリ。`PYTHONPATH` にローカルの DTMicroscope を設定し、CPU 実験は `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` で実施した。外部通信は依存導入時の pip のみ。

```bash
run=$(mktemp -d)
python312=/path/to/python3.12   # 手元の既存の Python 3.12
"$python312" --version
"$python312" -m venv "$run/venv"
"$run/venv/bin/python3.12" -m pip --isolated install --disable-pip-version-check --no-cache-dir numpy scipy h5py igor2 matplotlib SciFiReaders numba setuptools wheel
```

> Python 3.12.16

実行時の主要ライブラリは NumPy 2.5.5、SciPy 1.18.1、h5py 3.16.0、igor2 0.5.16、SciFiReaders 0.12.7、Matplotlib 3.11.2。Python 3.12 はローカルの既存インタープリターを使用した。

## 読み込み・検証・閉ループ・CLI

### 1 読み込み

`data/` 以下を再帰探索し、各 H5 について `describe()` で列挙した全チャネルを個別に `load()` した。NumPy 配列であることと、各軸の値の個数が対応する次元と一致することも確認した。

```bash
"$venv/bin/python3.12" - "$repo" <<'PY' | tee audit.txt
from pathlib import Path
import sys
import numpy as np
from mictoolkit.io import describe, load
root = Path(sys.argv[1])
files = sorted((root / 'data').rglob('*.h5'))
total = 0
for path in files:
    labels = describe(path)['channels']
    ok = warned = 0
    failures = []
    for label in labels:
        try:
            data, axes, quantity, unit, meta = load(path, channel=label['channel'])
            assert isinstance(data, np.ndarray)
            assert [len(a['values']) for a in axes] == list(data.shape)
            ok += 1
            warned += bool(meta['warnings'])
        except Exception as error:
            failures.append(f"{label['channel']}: {error}")
    total += ok
    print(f'{path.relative_to(root)} | {ok}/{len(labels)} | {warned} | {failures or "OK"}')
print(f'{len(files)} files, {total} channels read')
wave = load(root / 'notebooks/AFM/temp/scan_0001.ibw')
print(f"IBW {wave.data.shape}, wave unit {wave.unit}, axis units {[a['unit'] for a in wave.axes]}")
np.save('probe.npy', np.arange(6).reshape(2, 3))
npy = load('probe.npy')
print(f'NPY {npy.data.shape}, unit {npy.unit}, sum {npy.data.sum()}')
PY
```

| ファイル | 読めた / 全チャネル | 読めなかった | 警告あり |
| --- | ---: | ---: | ---: |
| `data/AFM/BEPS_PTO_50x50.h5` | 1/1 | 0 | 0 |
| `data/AFM/PMN28Pt0000.h5` | 4/4 | 0 | 1 |
| `data/AFM/PMN28Pt0001.h5` | 4/4 | 0 | 1 |
| `data/AFM/PMN28Pt0002.h5` | 4/4 | 0 | 1 |
| `data/AFM/PTO_Funakubo0001.h5` | 4/4 | 0 | 1 |
| `data/AFM/PTO_Funakubo0002.h5` | 4/4 | 0 | 1 |
| `data/AFM/PTO_Funakubo0003.h5` | 4/4 | 0 | 1 |
| `data/AFM/PTO_Funakubo0004.h5` | 4/4 | 0 | 1 |
| `data/AFM/PTO_Funakubo0005.h5` | 4/4 | 0 | 1 |
| `data/AFM/PTO_Funakubo0006.h5` | 4/4 | 0 | 1 |
| `data/AFM/PTO_Funakubo0007.h5` | 4/4 | 0 | 1 |
| `data/AFM/PZT_final0001.h5` | 8/8 | 0 | 2 |
| `data/AFM/PZT_final0002.h5` | 8/8 | 0 | 2 |
| `data/AFM/PZT_final0003.h5` | 8/8 | 0 | 2 |
| `data/AFM/PZT_thick0004.h5` | 8/8 | 0 | 2 |
| `data/AFM/PZT_thick0006.h5` | 8/8 | 0 | 2 |
| `data/AFM/PZT_thick0009.h5` | 8/8 | 0 | 2 |
| `data/STEM/SI/test_stem.h5` | 2/2 | 0 | 0 |
| `data/STM/stm_datasets.h5` | 52/52 | 0 | 1 |
| `data/STM/stm_datasets_new.h5` | 52/52 | 0 | 1 |

> data/AFM/PZT_final0001.h5 | 8/8 | 2 | OK  
> data/STEM/SI/test_stem.h5 | 2/2 | 0 | OK  
> data/STM/stm_datasets_new.h5 | 52/52 | 1 | OK  
> 20 files, 195 channels read  
> IBW (256, 256, 6), wave unit m, axis units ['m', 'm', None]  
> NPY (2, 3), unit None, sum 15

警告は信号の単位と空間軸の単位を別々に見る。例では `PhaseRetrace` の信号と両軸の記録がすべて `deg` で、信号値と軸をそのまま保持した。別チャネルの `NapPhaseRetrace` は信号単位の `m`、STM の `Vert.` は閉じ括弧を欠く単位の記録も警告した。IBW は wave 全体の単位とラベルを保持する。チャネル個別の校正単位は未確認。

```bash
"$venv/bin/python3.12" -m mictoolkit load "$afm" --channel NapPhaseRetrace | tee napphase.txt
```

> {"shape": [256, 256], "dtype": "float32", "quantity": "NapPhaseRetrace", "unit": "m", "channel": "/Measurement_000/Channel_5/Channel_5/Channel_5", "warnings": ["Phase signal 'NapPhaseRetrace' records 'm'; expected an angular unit"], "finite_count": 65536, "min": -89.6099853515625, "max": 269.8297119140625, "mean": 162.52713644877076}

### 2 AFM 高さ像の検証

`PZT_final0001.h5` の `HeightRetrace` に、ガウス雑音 2 nm、最終行で (0.5, 1) px のドリフト、標準偏差 0.7 px のぼけ、標準偏差 0.25 px の行ずれを付加。種 7、8×8 px のブロックで 500 回再標本化した。ポアソンと線量の検証には pytest の非負のテスト画像を使用した。

```bash
afm="$repo/data/AFM/PZT_final0001.h5"
"$venv/bin/python3.12" -m mictoolkit validate "$afm" --channel HeightRetrace --gaussian-sigma 2e-9 --drift 0.5 1 --blur-sigma 0.7 --row-jitter 0.25 --seed 7 | tee validate.txt
```

> {"quantity": "HeightRetrace", "warnings": [], "effects": {"gaussian_sigma": 2e-09, "poisson_peak": null, "dose_fraction": 1, "drift": [0.5, 1.0], "blur_sigma": 0.7, "row_jitter": 0.25}, "rows": [{"method": "identity", "unit": "m", "n": 65536, "mae": 1.6234226511463017e-09, "rmse": 2.0357671524239434e-09, "mae_ci95": [1.6147647844978352e-09, 1.632711798706533e-09], "rmse_ci95": [2.024876452295436e-09, 2.046832325171241e-09], "bootstrap_blocks": 1024}, {"method": "median_3x3", "unit": "m", "n": 65536, "mae": 7.327690627929224e-10, "rmse": 9.274931576441052e-10, "mae_ci95": [7.234692075264792e-10, 7.414872728503553e-10], "rmse_ci95": [9.160087861678527e-10, 9.390299056339354e-10], "bootstrap_blocks": 1024}]}

| 手法 | MAE・95% 区間 (nm) | RMSE・95% 区間 (nm) |
| --- | ---: | ---: |
| 何もしない | 1.6234 [1.6148, 1.6327] | 2.0358 [2.0249, 2.0468] |
| 3×3 メディアン | 0.7328 [0.7235, 0.7415] | 0.9275 [0.9160, 0.9390] |

### 3 AFM の閉ループと 4 CLI

同じ高さ像を使った。各測定はローカルの `AFM_Microscope.scan_arbitrary_path` に同じ始点と終点を渡して 1 画素を得る。再構成は全方策で最近傍。RMSE は測定済み画素を含む全 65,536 画素で採点した。方策が受け取るのは領域とそれまでの測定値。実測時間の代わりに、例では 1 点に線量 1（任意の予算単位）、予定時間 1 秒を割り当てた。`uncertainty` 方策は、最近傍の観測点までの距離を代理尺度とし、最も遠い点を選ぶ（モデルの不確かさではなく、測った値も使わない空間を埋める選び方）。`grid` 方策は 50 点向けの格子を上の行から順に埋めるので、50 点より前の途中の点数では下の行が空いている。

```bash
"$venv/bin/python3.12" -m mictoolkit describe "$afm" > describe.json
"$venv/bin/python3.12" -m mictoolkit load "$afm" --channel PhaseRetrace | tee load.txt
time "$venv/bin/python3.12" -m mictoolkit loop "$afm" --points 50 --seed 7 --max-dose 50 --max-time 50 --log-dir logs | tee loop.txt
"$venv/bin/python3.12" -m mictoolkit replay logs/uncertainty.jsonl > replay.json
file loop_curves.png
```

> {"shape": [256, 256], "dtype": "float32", "quantity": "PhaseRetrace", "unit": "deg", "channel": "/Measurement_000/Channel_4/Channel_4/Channel_4", "warnings": ["Spatial axis 'x' records 'deg'; expected a length or pixel unit", "Spatial axis 'y' records 'deg'; expected a length or pixel unit"], "finite_count": 65536, "min": -89.9725341796875, "max": 269.9835205078125, "mean": -22.845508754253387}  
> finished processing dataset  
> {"image": "HeightRetrace", "shape": [256, 256], "runs": [{"policy": "random", "measurements": 50, "reason": "budget_exhausted", "rmse": 5.290022675615688e-09, "unit": "m"}, {"policy": "grid", "measurements": 50, "reason": "budget_exhausted", "rmse": 4.111810828587537e-09, "unit": "m"}, {"policy": "uncertainty", "measurements": 50, "reason": "budget_exhausted", "rmse": 4.6025883809972785e-09, "unit": "m"}], "csv": "loop_curves.csv", "png": "loop_curves.png"}  
> real	0m5.943s  
> loop_curves.png: PNG image data, 1328 x 736, 8-bit/color RGBA, non-interlaced

```bash
"$venv/bin/python3.12" - <<'PY'
import csv, json
for name in ('describe', 'replay'):
    d=json.load(open(name+'.json'))
    print(name, len(d['channels']) if name=='describe' else (d['reason'], len(d['measurements'])))
rows=list(csv.DictReader(open('loop_curves.csv')))
print(len(rows), 'CSV rows, pixels per score:', sorted({row['n'] for row in rows}))
PY
```

> describe 8  
> replay ('budget_exhausted', 50)  
> 150 CSV rows, pixels per score: ['65536']

| 方策 | 測定回数 | 全画素の最終 RMSE (nm) |
| --- | ---: | ---: |
| random | 50 | 5.2900 |
| grid | 50 | 4.1118 |
| uncertainty | 50 | 4.6026 |

[曲線 CSV](results/loop_curves.csv) · [曲線 PNG](results/loop_curves.png)

照らし直し: 閉ループのログ（JSONL）にある各方策の 50 点の値は、元の像の画素と全部一致した（対照として縦横を入れ替えた像と比べると 50・50・48 点が不一致）。測った位置と値から最近傍の全画素 RMSE を別の式（`scipy.spatial.cKDTree`）で出し直し、CSV と相対差 0 で一致した。測った値を点の間で並べ替えた対照では 11.8〜12.8 nm に悪くなった。

## MCP と pytest

### 5 MCP と 6 pytest

公式 `mcp` 1.30.0 の `ClientSession` と `stdio_client` で別プロセスのサーバーに接続した。5 ツールを列挙してすべて呼び、50 点超とデータルート外への入力を拒否した。8 呼び出しの成否を時系列の JSONL から検証した。pytest は NPY と実ファイル IBW、NSID の未修正単位、AFM の点座標、線量によるポアソン雑音、誤差と区間、重複・範囲外・予算・目標停止、リプレイも検査した。

```bash
"$venv/bin/python3.12" -m pip --isolated install --disable-pip-version-check --no-cache-dir 'mcp>=1.12,<2' 'pytest>=8' > install.txt 2>&1
cp -R "$pkg" project
"$venv/bin/python3.12" -m pip --isolated install --no-index --no-deps --no-build-isolation ./project | tee install.txt
"$venv/bin/python3.12" -m pip check
"$venv/bin/python3.12" -m pytest -q -s -p no:cacheprovider --basetemp "$run/pytest" "$pkg/tests" 2>&1 | tee tests.txt
```

> Successfully built mictoolkit  
> Successfully installed mictoolkit-0.1.0  
> No broken requirements found.  
> MCP tools: analyze, describe_dataset, propose_next_measurement, replay, validate  
> MCP dry-run proposal: [2, 2] measured: False  
> MCP budget and path errors: True True  
> MCP audit: [(1, 'ok'), (2, 'ok'), (3, 'ok'), (4, 'ok'), (5, 'ok'), (6, 'error'), (7, 'error'), (8, 'ok')]  
> 11 passed in 4.49s

初回は SDK が起動した子プロセスのモジュール探索パスに開発中のソースが含まれず、インストールしてから再試行した。次の試行で FastMCP の構造化レスポンスに必要な返り値の型注釈を修正し、上記が最終のパッケージをインストールした状態での実行結果。MCP を含め pytest 9.2.0 を使用した。

> Error while finding module specification for 'mictoolkit.mcp_server' (ModuleNotFoundError: No module named 'mictoolkit')  
> TypeError: 'NoneType' object is not subscriptable

最終パッケージから上の閉ループを同じコマンドで再実行し、`results/` の曲線ファイルとバイト単位で一致した。

```bash
cmp loop_curves.csv "$out/loop_curves.csv"
cmp loop_curves.png "$out/loop_curves.png"
printf '%s\n' 'CSV and PNG match final wheel output byte for byte'
```

> CSV and PNG match final wheel output byte for byte

## ガウス過程（GP）の比較

**結論**: GP の選び方は作れて動くが、この像・このしきい値・最近傍の復元では、GP で測る回数が減るとは言えない。下の表の「行の順の格子との差」は、格子を上の行から順に埋める作りから出た差で、公平な基準の手と比べると上積みは示せていない（節の末の照らし直し）。

`HeightRetrace` を使い、上の閉ループの結果を見た後、この比較の実行前に全画素 RMSE のしきい値を 5 nm とした。どの方策も最近傍で再構成し、しきい値を初めて満たした点数を比較した。全方策の予算は 50 点。GP は scikit-learn 1.9.1 の固定 Matérn カーネル（ν=1.5、区画を正規化した長さ尺度 0.15）で、初回は同じ種の random と同じ点。以降は事後標準偏差を最大化する。固定カーネル下の標準偏差は観測位置で決まり、格子は行順のため初期には領域が偏る。結果はこの画像、このしきい値、この走査順での比較。

```bash
time "$venv/bin/python3.12" -m mictoolkit benchmark "$repo/data/AFM/PZT_final0001.h5" --points 50 --target-rmse 5e-9 --seeds 7 17 27 | tee gp.json
"$venv/bin/python3.12" - <<'PY'
import json
d = json.load(open('gp.json'))
for entry in d['table']:
    print(entry['seed'], entry['first_hit'], entry['gp_savings'])
PY
```

> real	0m13.261s  
> 7 {'random': None, 'grid': 43, 'gp': 36} {'random': None, 'grid': 7}  
> 17 {'random': None, 'grid': 43, 'gp': 37} {'random': None, 'grid': 6}  
> 27 {'random': None, 'grid': 43, 'gp': 41} {'random': None, 'grid': 2}

| 種 | random | grid（50 点向けの格子を行の順に埋める） | GP | 行の順の格子との差 |
| ---: | --- | ---: | ---: | ---: |
| 7 | 50 点以内に未到達 | 43 | 36 | 7 点 |
| 17 | 50 点以内に未到達 | 43 | 37 | 6 点 |
| 27 | 50 点以内に未到達 | 43 | 41 | 2 点 |

random に対する正確な削減数は未確認。random の 50 点時点の RMSE は種順に 5.2900、5.4648、5.2360 nm だった。

### 照らし直し（基準の手を公平に組む）

- `grid` は種を使わないので 3 つの種とも 43 点になる。43 点目でも 50 点向けの格子の下の行が空いたままなので、上の表の差は行の順に埋める作りから出ている。
- **点数を先に決められる時**: その点数 N で組み切った格子（`afm_curves(exp, Budget(N), policies=("grid",))`）を N が 10〜50 の範囲で並べると、全画素 RMSE が 5 nm 以下になる最小の N は **23 点**（4.752 nm）。23〜50 点はどれも 5 nm 以下。ただし点数で単調には下がらない（26 点 4.966・37 点 4.762 nm＝格子の目と像の模様の重なりで揺れる）。GP は 36〜41 点かかる。
- **目標の誤差に届いたら止める逐次の比べ**（点数が先に分からない時・どの方策も 1 点ずつ足して同じ目標で止める）:

  | 方策 | 5 nm に届いた点数 |
  | --- | --- |
  | `uncertainty`（最も遠い点） | 35（種 7・閉ループの CSV から数えた） |
  | GP | 36・37・41（種 7・17・27） |
  | `grid`（50 点向けの格子を行の順） | 43（種に依らない） |
  | random | 50 点で届かず |

- 50 点の時の全画素 RMSE（種 7）: 組み切った格子 4.112・GP 4.296・`uncertainty` 4.603・random 5.290 nm。
- GP は測った値を使わない: 同じ位置に別の値を与えても同じ点を選んだ（カーネルを固定しているので、事後の標準偏差は観測の位置だけで決まる）。`uncertainty` も同じ。どちらも空間を埋める選び方で、値に応じて点を寄せる選び方ではない。

## EELS の疎な成分地図

`test_stem.h5` の 62×75×1,496 スペクトル像で、AFM と同じ `loop.acquire` の `random`、`grid`、`uncertainty` を差し替えた。各方策で 4,650 画素中 50 画素（1.08%）から個別にスペクトルを読み、負の強度をゼロで打ち切ってから、NMF で 3 本の基底を学習した。各基底の総和を 1 にし、非負最小二乗で求めた係数を最大 4 近傍の逆距離二乗で補間した。元ファイルの信号単位は `generic`、エネルギー単位は `eV`。元素の帰属とエネルギー校正の妥当性は未確認。

`--evaluate` では地図を確定してから未測定 4,600 画素を採点した。同じ基底に対する非負最小二乗の係数と比較し、スペクトルの RMSE は各画素の推定係数から復元したスペクトルと、負値をゼロにした元スペクトルとの差を集計した。方策ごとに基底を学習するため、係数の成分番号に方策間の対応づけはしていない。NPZ は作業用の一時ディレクトリに生成した。

```bash
stem="$repo/data/STEM/SI/test_stem.h5"
time for policy in random grid uncertainty; do
    "$venv/bin/python3.12" -m mictoolkit eels "$stem" --policy "$policy" --points 50 --components 3 --seed 7 --evaluate --npz "$policy.npz" | tee "$policy.json" || exit
done
"$venv/bin/python3.12" - <<'PY'
import numpy as np
for policy in ('random', 'grid', 'uncertainty'):
    with np.load(f'{policy}.npz') as d:
        assert np.isfinite(d['maps']).all()
        assert len(np.unique(d['points'], axis=0)) == 50
        print(policy, 'maps', d['maps'].shape, 'basis', d['basis'].shape,
              'energy endpoints', d['energy'][[0, -1]].tolist())
PY
```

> {"policy": "uncertainty", "channel": "/Measurement_000/Channel_001/generic/generic", "cube_shape": [62, 75, 1496], "signal_unit": "generic", "energy_unit": "eV", "map_shape": [62, 75, 3], "seed": 7, "measurements": 50, "total_pixels": 4650, "reason": "budget_exhausted", "negative_measured_fraction": 0.13483957219251336, "nmf_iterations": 11, "nmf_max_iterations": 800, "warnings": [], "offline_evaluation": {"held_out_pixels": 4600, "component_rmse": [13935.176587170565, 17937.621167268007, 75834.89343808588], "clipped_spectral_rmse": 99.88179544731341}}  
> real	0m4.776s  
> random maps (62, 75, 3) basis (3, 1496) energy endpoints [0.20024910685065328, 1.1317085079575446]  
> grid maps (62, 75, 3) basis (3, 1496) energy endpoints [0.20024910685065328, 1.1317085079575446]  
> uncertainty maps (62, 75, 3) basis (3, 1496) energy endpoints [0.20024910685065328, 1.1317085079575446]

| 方策 | 取得画素 | 未取得画素のスペクトル RMSE（記録単位 `generic`） | NMF 反復 |
| --- | ---: | ---: | ---: |
| random | 50 | 110.9127 | 13 |
| grid | 50 | 105.6300 | 13 |
| uncertainty | 50 | 99.8818 | 11 |

照らし直し（基準の手）: 同じ集計（未取得の 4,600 画素・負を 0 にした元のスペクトルとの RMSE・記録の単位 `generic`）で、基準の手を 3 つ並べた。上の表の値は別の式で出し直して一致した。

| 方策（50 画素・種 7） | このパッケージ（NMF 3 成分＋非負最小二乗＋近い 4 点の補間） | 基準 a: 測った 50 画素の平均のスペクトル | 基準 b: 最も近い測定画素の生のスペクトル | 基準 c: 生のスペクトルを近い 4 点で逆距離の二乗で補間 |
| --- | ---: | ---: | ---: | ---: |
| random | 110.91 | 120.80 | 136.89 | 112.28 |
| grid | 105.63 | 121.37 | 125.43 | 107.28 |
| uncertainty | 99.88 | 120.92 | 120.68 | 101.61 |

**結論**: 動く。平均と最近傍には 3 方策とも勝つが、生のスペクトルを同じ 4 点で補間した基準 c より 1〜2% 良いだけで、復元の誤差で見ると NMF の層の上積みは小さい。NMF の値打ちは成分の地図に分けて読めることの方にある（元素の帰属は未確認）。

別の一時ディレクトリで `--evaluate` を外した実行も確認した。評価ありの実行と、地図・基底・取得点が一致した。

```bash
"$venv/bin/python3.12" -m mictoolkit eels "$stem" --policy uncertainty --points 50 --components 3 --seed 7 --npz uncertainty.npz | tee eels.txt
"$venv/bin/python3.12" - "$evaluated_run/uncertainty.npz" <<'PY'   # $evaluated_run は --evaluate ありで回した一時ディレクトリ
import sys
import numpy as np
with np.load('uncertainty.npz') as sparse, np.load(sys.argv[1]) as evaluated:
    for key in ('maps', 'basis', 'points'):
        np.testing.assert_array_equal(sparse[key], evaluated[key])
    print('EELS maps, basis and sampled points match with evaluation disabled')
PY
```

> EELS maps, basis and sampled points match with evaluation disabled

## 最終確認

新しい一時ディレクトリで、README と同じ追加依存を選択して最終版をインストールした。GP の比較 JSON も先の出力と一致した。

```bash
"$venv/bin/python3.12" -m pip --isolated install --no-index --no-build-isolation './project[afm,mcp,ml,test]' | tail -5
"$venv/bin/python3.12" -m mictoolkit --help
"$venv/bin/python3.12" -m mictoolkit benchmark "$repo/data/AFM/PZT_final0001.h5" --points 50 --target-rmse 5e-9 --seeds 7 17 27 > gp.json
cmp gp.json "$first_run/gp.json"   # $first_run は上の GP の比較を回した一時ディレクトリ
printf '%s\n' 'GP results match final installed package'
```

> Successfully installed mictoolkit-0.1.0  
> {describe,load,validate,loop,replay,benchmark,eels} ...  
> GP results match final installed package

このリポジトリの実ファイルは約 0.2 MB。DTMicroscope の付属データと作業用の NPZ は含めない（一時ディレクトリか DTMicroscope の clone の中にある）。
