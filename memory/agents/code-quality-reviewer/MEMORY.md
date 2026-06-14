# code-quality-reviewer agent memory index

このディレクトリは **code-quality-reviewer** 専用の auto-memory 領域。harness が当 agent の
セッションで自動ロード/書き出しするレビュー観点・内部リファクタ判断 (src/ の整理、
public Python API / Rust pub ABI / CLI 不変条件の維持) をここに蓄積する。
project-wide に共有価値が出たものは repo-root の `memory/MEMORY.md` へ昇格する。

まだ蓄積された agent 固有メモはない (scaffolding 段階のプレースホルダ)。
