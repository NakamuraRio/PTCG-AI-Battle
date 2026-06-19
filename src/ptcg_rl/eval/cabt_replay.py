"""公式 kaggle-environments `cabt` 環境でのHTMLリプレイ生成。

チームメイト方式（lib/replay.py の save_cabt_html_replay）と同じ:
  env = make("cabt"); env.run([a0, a1]) → env.render(mode="html")
ただし pip の kaggle-environments には cabt 用レンダラJSが同梱されず、
html_renderer() が "" を返すため、生成HTMLは
    window.kaggle.renderer = ;
という空行になり描画JSが無い＝黒画面になる。

対策（注入方式）: env.render(mode="html") が返したHTML文字列の上記の空行を
`window.kaggle.renderer = <cabt_renderer.js の中身>;` に**文字列置換で注入**する。
site-packages を書き換えないため自己完結・ポータブルなHTMLになる（公式と同方法）。
レンダラJS(assets/cabt_renderer.js)が無い場合は cabt.py が env.steps[0][0]
["visualize"] に貯めた可視化データを自作 compact ビューア(replay_html)で描画。
"""
from __future__ import annotations
import os
from pathlib import Path
from typing import Callable, Optional

from ..envs import load_deck
from ..agents.pointer_policy import NeuralPolicy

Agent = Callable[[dict], list]

# get_player() が player.html に書き込む空のレンダラ行（html_renderer()=="" のとき）。
# ここを実レンダラ関数で埋めるのが「黒画面対策」の本体。
_EMPTY_RENDERER = "window.kaggle.renderer = ;"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def default_renderer_path() -> Path:
    """同梱を期待する公式レンダラJSの置き場（無ければフォールバック）。"""
    return _repo_root() / "assets" / "cabt_renderer.js"


def cabt_env_dir() -> str:
    import kaggle_environments
    return os.path.join(os.path.dirname(kaggle_environments.__file__), "envs", "cabt")


def renderer_available(renderer_js: Optional[str | Path] = None) -> bool:
    """official 描画が可能か（注入用JS、または env 同梱の公式ビューアの有無）。"""
    rjs = Path(renderer_js) if renderer_js else default_renderer_path()
    d = cabt_env_dir()
    return (rjs.exists()
            or os.path.exists(os.path.join(d, "cabt.js"))
            or os.path.exists(os.path.join(d, "visualizer", "default", "dist", "index.html")))


def inject_renderer(html: str, renderer_js: str) -> str:
    """レンダリング済みHTMLの空レンダラ行に実レンダラJSを注入（黒画面対策）。"""
    js = renderer_js.strip()
    repl = f"window.kaggle.renderer = {js};"
    if _EMPTY_RENDERER in html:
        return html.replace(_EMPTY_RENDERER, repl, 1)
    return html  # 既に index.html 同梱等でレンダラが埋まっている場合はそのまま


def make_cabt_agent(net, deck: list[int], device: str = "cpu",
                    deterministic: bool = True) -> Agent:
    """学習済みネットを cabt 用エージェント(obs->list[int])に。初手はデッキを返す。"""
    pol = NeuralPolicy(net, device, deterministic)

    def agent(obs: dict) -> list:
        if obs.get("select") is None:   # 初期: デッキ提出
            return list(deck)
        return pol(obs)

    return agent


def run_cabt(agent0: Agent, agent1: Agent):
    """cabt 環境で1ゲーム実行し env を返す（env.steps / visualize 格納済み）。"""
    from kaggle_environments import make
    env = make("cabt", debug=True)
    env.run([agent0, agent1])
    return env


def save_cabt_html(env, path: str | Path, renderer_js: Optional[str | Path] = None) -> dict:
    """env のリプレイをHTML保存（チームメイトの save_cabt_html_replay 相当）。

    renderer_js を渡すか assets/cabt_renderer.js があれば、env.render(mode="html")
    の空レンダラ行へそのJSを注入して official 描画。無ければ env の visualize
    データから自作 compact ビューアで描画（フォールバック）。
    """
    out = Path(path).with_suffix(".html")
    out.parent.mkdir(parents=True, exist_ok=True)
    rjs = Path(renderer_js) if renderer_js else default_renderer_path()
    if rjs.exists():
        html = inject_renderer(env.render(mode="html"), rjs.read_text(encoding="utf-8"))
        used = "official"
    else:
        from .replay_html import render_html
        vis = env.steps[0][0].get("visualize") or []
        html = render_html(vis, title=out.stem)
        used = "fallback"
    out.write_text(html, encoding="utf-8")
    return {"html": str(out), "renderer": used, "steps": len(env.steps)}
