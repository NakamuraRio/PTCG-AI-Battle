# 開発タスクの入口。`make <target>` で実行。
PY ?= python
VENV ?= .venv

.PHONY: setup test train il arena tb clean

setup:                ## venv作成 + 依存導入 + editable install
	# この環境の python3.13 は ensurepip 非搭載のため virtualenv を使う
	# (未導入なら: python3 -m pip install --user virtualenv)
	virtualenv -p python3.13 $(VENV)
	$(VENV)/bin/pip install --upgrade pip
	$(VENV)/bin/pip install -r requirements.txt
	$(VENV)/bin/pip install -e .

test:                 ## 全テスト（dummy_envでグリーン）
	$(PY) -m pytest

train:                ## PPO自己対戦（dummy環境でスモーク）
	$(PY) scripts/train_ppo.py --config configs/ppo_selfplay.yaml --env dummy --total-steps 4000

il:                   ## 模倣学習(BC)でpolicy温め
	$(PY) scripts/train_ppo.py --config configs/il_pretrain.yaml --env dummy --il

arena:                ## ベースライン対戦 + rating
	$(PY) scripts/run_arena.py --a random --b random --games 50

tb:                   ## TensorBoard
	$(VENV)/bin/tensorboard --logdir runs

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
