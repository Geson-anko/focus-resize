# focus_resize — フォーカス点を中心にした縮小リサイズ

画像のフォーカス点 `P` の近傍を**等倍で保持**し、周辺へ向かって解像度を**指数的に
滑らかに落としながら**、カットオフ半径より外を棄却してターゲットサイズへ切り取る。
いわゆる中心窩（fovea）的な「P に焦点を当てる」加工＋切り取り。

| 元 1920×1080 | 単純縮小 512² | `focus_resize` 512² |
|:---:|:---:|:---:|
| ![demo](./demo.png) | | |

P 付近（黄マーカー）が単純縮小では潰れるのに対し、`focus_resize` では拡大されて
中心に配置され、周辺は滑らかに圧縮される。

## アルゴリズム

逆マッピングによる放射状ワープ。出力中心からの距離 $\rho$ と、元画像で `P` からの
距離 $d$ を対応づける写像を設計し、各出力画素から元画像をバイリニアサンプリングする。

局所解像度 $d\rho/dd$ を、保持半径 $r$ の内側で $1$（等倍）、外側で指数減衰させる:

$$
\frac{d\rho}{dd} =
\begin{cases}
1 & d \le r \\
e^{-\beta (d - r)} & d > r
\end{cases}
$$

$d = r$ で値が $1$ に一致するため**傾きが連続（C1 接続）**＝継ぎ目に折れが出ない。
積分して順写像と、その閉形式の逆写像を得る:

$$
\rho = G(d) = r + \frac{1 - e^{-\beta (d - r)}}{\beta},
\qquad
d = f(\rho) = r - \frac{\ln\!\bigl(1 - \beta (\rho - r)\bigr)}{\beta}
$$

![mapping](./mapping.png)

減衰率 $\beta$ は、**充填モード**では「カットオフ半径 $R$ が出力の半対角線 $\rho_\text{out}$ に
対応する」条件 $G(R) = \rho_\text{out}$ から自動決定する。$G(R)$ は $\beta$ について単調なので
二分法で一意に解ける。これにより指定するのは $r,\ R,\ $ 出力サイズだけでよい。

## 2 つのモード

| モード | 指定 | 挙動 | 制約 |
|---|---|---|---|
| 充填 | `decay_rate=None` | 出力を隙間なく充填（$R$↔出力隅） | $r < \rho_\text{out} < R$ |
| スポットライト | `decay_rate=β` | $R$ より外を棄却（0埋め） | $r < R$ |

## 使い方

```python
import numpy as np
from focus_resize import focus_resize

img = ...  # (H, W) または (H, W, C)、入力 dtype は維持される

# 充填モード（β 自動）: P を中心に拡大しつつ 512x512 を完全充填
out = focus_resize(img, focus=(1300, 400), retention_radius=80,
                   cutoff_radius=820, out_size=(512, 512))

# スポットライトモード（β 明示）: R より外は黒として棄却
spot = focus_resize(img, focus=(960, 540), retention_radius=60,
                    cutoff_radius=240, out_size=(512, 512), decay_rate=0.02)
```

### PyTorch（微分可能・バッチ）

`build_sampling_grid` で逆写像のサンプリング座標だけ取り出せる。座標を $[-1,1]$ に
正規化すれば `grid_sample` にそのまま渡せる。$\beta$ を固定すれば end-to-end で微分可能。

```python
import torch
import torch.nn.functional as F
from focus_resize import build_sampling_grid

H, W = img.shape[:2]
g = build_sampling_grid(focus=(1300, 400), retention_radius=80,
                        cutoff_radius=820, out_size=(512, 512))
nx = torch.as_tensor(g.sample_x / (W - 1) * 2 - 1)
ny = torch.as_tensor(g.sample_y / (H - 1) * 2 - 1)
grid = torch.stack([nx, ny], dim=-1)[None]                # (1, h, w, 2)
src = torch.as_tensor(img).permute(2, 0, 1)[None].float() # (1, C, H, W)
out = F.grid_sample(src, grid, align_corners=True)
out *= torch.as_tensor(g.kept)                            # R 外を棄却
```

検出結果を元画像座標へ戻したい場合は、順写像 `foveation.to_out_radius` が逆変換に使える
（$f$ と $G$ は互いに逆で、ラウンドトリップ誤差は $\sim 10^{-13}$）。

## パラメータと挙動

- `focus=(x, y)`: フォーカス点 `P`（`x`=列, `y`=行）。
- `retention_radius` `r`: この内側は等倍（出力でも半径 `r` の円板が 1:1 クロップ）。
- `cutoff_radius` `R`: これより外は棄却。
- `R` を画像内に収めれば（`R ≤ Pから最近接エッジまでの距離`）範囲外0埋めが起きない。
  `P` が端に近い／`R` が画像外へ及ぶ場合、その領域は黒になる。

### 保持半径と棄却半径が近い場合

充填モードでは $r < \rho_\text{out} < R$ が必須のため、$r,R$ を近づけると両者が
$\rho_\text{out}$ を挟んで収束する。$\Delta = R - r$ が狭いほど遷移が急峻になり、
$\Delta \to 0$ で**単純な中心クロップに漸近**する（下図右下のプロファイル）。

![near](./near.png)

### 棄却半径が画像内に収まる場合

`R` の円板が完全に画像内に入るので、出力に黒（範囲外0埋め）が出ず非ゼロ率 100%。

![inside](./inside.png)

### スポットライト（周辺棄却）

`decay_rate` を明示し `R < ρ_out` にすると、`R` より外を黒として棄却する。

![spotlight](./spotlight.png)

## ファイル

- `focus_resize.py` — 本体（NumPy のみ、Python 3.12+）。
- `samples.py` — 本 README の図を生成（`python samples.py`、要 matplotlib / Pillow）。

## ライセンス

MIT
