---
name: conventions-source
description: /tmp/ResoniteIO_ref is the conventions source repo this project's CLAUDE.md / agents / skills / memory were adapted from; consult it for the "spirit" of a convention, but translate every Resonite/C#/proto-ism to the Rust/pyo3/numpy/maturin equivalent
metadata:
  type: reference
---

本リポジトリの規約資産 (`CLAUDE.md`、`AGENTS.md`、`.claude/agents/*.md`、
`.claude/skills/*/SKILL.md`、`memory/` のインデックス様式) は **ResoniteIO リポジトリ**
から移植・翻案した。規約の「意図」を確かめたいときは元リポジトリを直接読む。

- **元リポジトリの場所:** `/tmp/ResoniteIO_ref` (clone 済み、直接 Read してよい)。
  主要な参照点: `/tmp/ResoniteIO_ref/CLAUDE.md`、`/tmp/ResoniteIO_ref/.claude/agents/`、
  `/tmp/ResoniteIO_ref/.agents/skills/`、`/tmp/ResoniteIO_ref/memory/MEMORY.md`。
- ただし clone は **一時的** (`/tmp`) なので恒久参照には頼らない。確定した規約は
  この repo 自身の `CLAUDE.md` / 各 agent・skill 定義に取り込み済み。

**翻案ルール (Resonite-ism は一切残さない):**

| ResoniteIO 側 (元) | このプロジェクト (置換後) |
|---|---|
| C# / .NET / csproj | Rust / Cargo / `Cargo.toml` |
| proto / gRPC / betterproto | numpy 配列 / pyo3 binding / `_core.pyi` stub |
| BepInEx mod / Core 二層 | binding (`lib.rs`) ← pure logic (`foveation/grid/sampling/resize.rs`) 二層 |
| UDS / Kestrel / Resonite engine | numpy round-trip / `_core` 拡張モジュール |
| `dotnet test` / xunit | `cargo test` (rlib `tests/*.rs`) / `pytest` |
| Thunderstore + PyPI release | (PyPI publish はまだ未実施) |
| 環境セットアップ (Gale/Steam) | `uv sync` + `uv run maturin develop` 開発ループ |

**保持する核 (翻案後も生き残る):**
- 開発原則 4 つ: 実装前に考える / シンプルさを優先 / 外科的な変更 / ゴール駆動の実行。
- カプセル化: 既定 private (Python `_` prefix、Rust 非`pub`/`pub(crate)`)。
- 「自分が所有しないものを mock しない」テスト方針 (→ numpy / `_core` は mock 不可)。
- メモリは repo-root `memory/` で git 管理 (harness の `~/.claude/.../memory` ではない)。
- agent の disjoint ownership、branch/commit 命名規約。
- owner への会話応答は日本語、成果物 (コード/コメント/docstring/commit) は英語。

**Why this file exists:** scaffolding を読む後続 agent が「なぜこの構成なのか」を辿れるよう、
規約の出所を 1 本に固定しておく。元と食い違ったら **このリポジトリの規約が優先** (翻案後が正)、
元は意図確認の補助。
