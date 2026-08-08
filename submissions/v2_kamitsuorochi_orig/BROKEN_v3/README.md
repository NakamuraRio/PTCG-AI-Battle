# v3_pathA-residual-base は**提出してはいけない**（2026-08-09 実戦で全滅）

Kaggle本番で **189決定すべて**が安全ラッパの縮退値 `list(range(minCount))` になった。
1手もエージェントが判断していない（サーチで何も持ってこない／手札の先頭から捨てる）。

## 原因

`main.py` で NN の読み込み `_get()` を try の外に置いたため、
`load_checkpoint()` が本番環境で失敗した瞬間、**torch非依存の教師ルールベースまで
道連れ**になり、ビルダーの安全ラッパの `range(minCount)` に落ちた。

証拠:
- 189/189 (100%) の行動が `list(range(minCount))` と完全一致
- 1決定あたり 32.7ms ＝ 教師の再読み込み(ローカル17.3ms)の約1.9倍
  ＝ 毎決定 `_get()` をやり直して失敗していた時間の形

ローカルの `validate_submission.py` は PASS していたが、venv の editable `.pth` で
`<repo>/src` が常に sys.path に居り、kaggle_environments はエージェントの
ディレクトリを **append** するため、**同梱コードが一度も実行されていなかった**。

## 後継

`v4_pathA-residual-base.tar.gz` を使うこと。縮退の梯子を
NN → 教師 → 教師の安全ラッパ に直し、`scripts/verify_packaged_agent.py`
（別プロセス・リポジトリのソースを sys.path から排除）で
通常時とtorch故障注入時の両方について「教師と1手も違わない」ことを確認済み。
