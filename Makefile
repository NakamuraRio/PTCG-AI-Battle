# 開発タスクの入口。`make <target>` で実行。
PY ?= python
VENV ?= .venv

# デッキ中心レイアウト: 成果物は decks/<DECK>/{runs,models,replays} にまとまる。
# 既定デッキは ver01。別デッキは `make selfplay DECK=ver02` のように上書き。
DECK ?= ver01

.PHONY: setup test selfplay tb replay show train il arena clean

setup:                ## venv作成 + 依存導入 + editable install
	# この環境の python3.13 は ensurepip 非搭載のため virtualenv を使う
	# (未導入なら: python3 -m pip install --user virtualenv)
	virtualenv -p python3.13 $(VENV)
	$(VENV)/bin/pip install --upgrade pip
	$(VENV)/bin/pip install -r requirements.txt
	$(VENV)/bin/pip install -e .

test:                 ## 全テスト（dummy_envでグリーン）
	$(PY) -m pytest

selfplay:             ## デッキ別PPO自己対戦。DECK/STEPSで上書き可（例: make selfplay DECK=ver02）
	$(PY) scripts/train_selfplay.py --deck $(DECK) --steps $(or $(STEPS),2000000)

replay:               ## 公式SDK(cabt)でHTMLリプレイ生成（DECK指定。OPP=self|random）
	$(PY) scripts/cabt_replay.py --deck $(DECK) --opp $(or $(OPP),random)

show:                 ## 直近リプレイをCLI要約（DECK指定、FILE=...で個別指定可）
	$(PY) scripts/show_replay.py $(or $(FILE),$(shell ls -t decks/$(DECK)/replays/*.json 2>/dev/null | head -1))

train:                ## PPO自己対戦（dummy環境でスモーク）
	$(PY) scripts/train_ppo.py --config configs/ppo_selfplay.yaml --env dummy --total-steps 4000

il:                   ## 模倣学習(BC)でpolicy温め
	$(PY) scripts/train_ppo.py --config configs/il_pretrain.yaml --env dummy --il

arena:                ## ベースライン対戦 + rating
	$(PY) scripts/run_arena.py --a random --b random --games 50

tb:                   ## TensorBoardで全デッキの学習進捗を比較（port 6006）
	$(VENV)/bin/tensorboard --logdir decks --port 6006

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
