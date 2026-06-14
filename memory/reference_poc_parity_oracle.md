---
name: poc-parity-oracle
description: NumPy POC (focus_resize_poc/focus_resize.py) is the PARITY ORACLE; the exact foveation/grid/bilinear math the Rust port must reproduce within tolerance
metadata:
  type: reference
---

`focus_resize_poc/focus_resize.py` (NumPy のみ、Python 3.12+) は本プロジェクトの
**パリティオラクル**。Rust 移植は出力をこの POC に **数値的に一致** させること
(`parity` マーカー付きテストの合格条件)。許容誤差はグリッド座標 ~1e-9、バイリニア結果は
丸め誤差以内。POC を「正」とみなし、疑義が出たら POC のコードを読んで挙動を確定する。

## アルゴリズム (移植時に保つ正確な式)

出力中心からの距離 ρ と、元画像のフォーカス点からの距離 d を対応づける放射写像。
局所解像度 dρ/dd を d≤r で 1 (等倍)、d>r で exp(-β(d-r)) と減衰させ、d=r で連続 (C1接続):

- 順写像 `G(d) = r + (1 - exp(-β(d - r))) / β`   (d ≥ r、d ≤ r では恒等 `G(d)=d`)
- 逆写像 `f(ρ) = r - ln(1 - β(ρ - r)) / β`        (ρ ≥ r、ρ ≤ r では恒等 `f(ρ)=ρ`)

`r` = `retention_radius`、`R` = `cutoff_radius`、`β` = `decay_rate`。

実装上の細部 (POC と一致させること、ここがズレるとパリティが落ちる):

- `to_source_distance` (逆写像 f): `inner = clip(1 - β(ρ - r), 1e-12, None)`、
  `where(ρ <= r, ρ, r - ln(inner)/β)`。`1e-12` のクランプは log のドメイン保護。
- `to_out_radius` (順写像 G): `where(d <= r, d, r - expm1(-β(d - r))/β)`。`expm1` を使う
  (`exp(x)-1` の桁落ち回避) — Rust 側も `exp_m1` を使うこと。
- `_solve_decay_rate` (充填モードの β): `φ(β) = -expm1(-β·span)/β`、
  `span = R - r`、`target = target_out_radius - r`。`φ` は β 単調減少で一意。
  二分法 = low/high 初期値 `1e-8, 1.0`、`φ(high) > target` の間 `high *= 2`、
  反復 `100` 回、戻り値 `0.5*(low+high)`。**反復回数・初期値・更新規則まで一致させる**
  (β は丸めまで一致しないと下流のグリッド座標が ~1e-9 を超えてズレる)。
- グリッド: 出力中心 `center = ((W-1)/2, (H-1)/2)`、半対角 `hypot(center_x, center_y)`。
  `out_radius = hypot(offset_x, offset_y)`、`offset = (col - cx, row - cy)`。
- `kept = source_distance <= R + 1e-6` (棄却マスク、`1e-6` のスラックを含む)。
- `radial_scale = source_distance / out_radius`、ただし `out_radius > 1e-12` の点のみ、
  中心は 0 (0 除算回避)。`sample = focus + offset * radial_scale`。
- バイリニア: 範囲外を 0 とみなす (`tap` で `inside` マスク乗算)、`floor` で `x0/y0`、
  4 タップ補間。dtype 復元: 整数なら `rint` + `[info.min, info.max]` クランプ後 cast、
  浮動小数はそのまま cast。

## 2 モード

- 充填 (`decay_rate=None`): β を二分法で解き R↔出力半対角。制約 `r < ρ_out < R`。
- スポットライト (`decay_rate=β` 明示): R < ρ_out で R 外を棄却 (0埋め)。制約 `r < R`。

**Why this matters:** β を bisection の途中段階や式変形で「等価なはず」と置き換えると、
最終ピクセル値が許容誤差を超えてズレる。POC のステップを忠実に写経するのが最短。
