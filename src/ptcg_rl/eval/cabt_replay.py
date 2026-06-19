"""公式 kaggle-environments `cabt` 環境でのHTMLリプレイ生成。

チームメイト方式（lib/replay.py の save_cabt_html_replay）と同じ流れ:
  env = make("cabt"); env.run([a0, a1])  → 全手順が env.steps に記録される
  → 公式ビジュアライザに env.toJSON() を渡して Kaggle と同じ盤面再生HTMLにする

ただし pip の kaggle-environments には cabt 用ビジュアライザが**同梱されない**
（visualizer は Vite/TS のソースだけで dist が無い）。そのため公式リポジトリの
`cabt` ビジュアライザを単一HTML(vite-plugin-singlefile)としてビルドし、
`assets/cabt_visualizer.html` に置く（scripts/build_cabt_visualizer.sh で再現可能）。

このビルド済みビジュアライザは「親ウィンドウから postMessage で
`{ environment: <env.toJSON()> }` を受け取って描画する」React 製の単一HTMLアプリ。
そこで save_cabt_html() は次の自己完結HTMLを生成する:
  - 外側HTML が <iframe> にビジュアライザ(Blob)を読み込み、
  - iframe から `{ready:true}` を受けたら env.toJSON() を postMessage で投入する。
これでブラウザで開くだけで Kaggle 同様のステップ送り再生ができる（出力は1ファイル）。

ビジュアライザが未配置なら official 描画はできないため、cabt.py が
env.steps[0][0]["visualize"] に貯めた公式フォーマットの可視化JSONを保存する
（Kaggleの Agents → Open Visualizer で再生可能）。
"""
from __future__ import annotations
import json
import os
from pathlib import Path
from typing import Callable, Optional

from ..envs import load_deck
from ..agents.pointer_policy import NeuralPolicy

Agent = Callable[[dict], list]

# get_player() が player.html に書き込む空のレンダラ行（旧・関数レンダラ方式用）。
_EMPTY_RENDERER = "window.kaggle.renderer = ;"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def default_visualizer_path() -> Path:
    """公式ビジュアライザ（ビルド済み単一HTML）の既定置き場。"""
    return _repo_root() / "assets" / "cabt_visualizer.html"


def default_renderer_path() -> Path:
    """旧・関数レンダラ方式(cabt.js)のJSを置く場所（任意・後方互換）。"""
    return _repo_root() / "assets" / "cabt_renderer.js"


def cabt_env_dir() -> str:
    import kaggle_environments
    return os.path.join(os.path.dirname(kaggle_environments.__file__), "envs", "cabt")


def renderer_available(visualizer_html: Optional[str | Path] = None) -> bool:
    """official 描画が可能か（ビルド済みビジュアライザ、または env 同梱物の有無）。"""
    vis = Path(visualizer_html) if visualizer_html else default_visualizer_path()
    d = cabt_env_dir()
    return (vis.exists()
            or default_renderer_path().exists()
            or os.path.exists(os.path.join(d, "cabt.js"))
            or os.path.exists(os.path.join(d, "visualizer", "default", "dist", "index.html")))


def _js_safe(s: str) -> str:
    """<script> 内に文字列リテラルとして埋め込んでも壊れないようにエスケープ。"""
    # json.dumps 済み文字列に対し、'</script>' や '<!--' でのタグ早期終了を防ぐ。
    return s.replace("</", "<\\/").replace("<!--", "<\\!--")


def build_replay_html(env, visualizer_html: str, title: str = "CABT Replay",
                      agent_names: Optional[list[str]] = None) -> str:
    """env のリプレイを公式ビジュアライザで再生する自己完結HTMLを組み立てる。

    visualizer_html: ビルド済み公式ビジュアライザ(単一HTML)の中身。
    生成物は外側HTMLが iframe(Blob) にビジュアライザを読み込み、ready 受信後に
    env.toJSON() を postMessage で投入する（公式 player.ts の受信契約に準拠）。
    """
    replay = env.toJSON()
    info = replay.setdefault("info", {}) or {}
    if agent_names and not info.get("TeamNames"):
        info["TeamNames"] = list(agent_names)
        replay["info"] = info
    replay_js = _js_safe(json.dumps(replay, ensure_ascii=False))
    vis_js = _js_safe(json.dumps(visualizer_html, ensure_ascii=False))
    agents_js = _js_safe(json.dumps(
        [{"name": n} for n in (agent_names or [])], ensure_ascii=False))
    return f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{title}</title>
<style>html,body{{margin:0;height:100%;background:#1b1b1f}}
#vis{{display:block;border:0;width:100%;height:100vh}}</style>
</head>
<body>
<iframe id="vis" title="{title}"></iframe>
<script>
// 公式 cabt ビジュアライザ(単一HTML)と、このリプレイ(env.toJSON())を埋め込む。
const REPLAY = {replay_js};
const AGENTS = {agents_js};
const VIS_HTML = {vis_js};
const iframe = document.getElementById('vis');
// iframe(ビジュアライザ)から ready を受けたら environment を投入する。
window.addEventListener('message', function (e) {{
  if (e && e.data && e.data.ready) {{
    iframe.contentWindow.postMessage(
      {{ environment: REPLAY, agents: AGENTS, step: 0 }}, '*');
  }}
}});
// ビジュアライザを Blob として読み込む（属性エスケープ不要・自己完結）。
const blob = new Blob([VIS_HTML], {{ type: 'text/html' }});
iframe.src = URL.createObjectURL(blob);
</script>
</body>
</html>
"""


def inject_renderer(html: str, renderer_js: str) -> str:
    """[後方互換] 旧・関数レンダラ方式: 空レンダラ行に実レンダラJSを注入。"""
    js = renderer_js.strip()
    repl = f"window.kaggle.renderer = {js};"
    if _EMPTY_RENDERER in html:
        return html.replace(_EMPTY_RENDERER, repl, 1)
    return html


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


def save_cabt_html(env, path: str | Path,
                   visualizer_html: Optional[str | Path] = None,
                   renderer_js: Optional[str | Path] = None,
                   agent_names: Optional[list[str]] = None) -> dict:
    """env のリプレイを保存（チームメイトの save_cabt_html_replay 相当）。

    優先順位:
      1. 公式ビジュアライザ(assets/cabt_visualizer.html 等)があれば、それを iframe に
         載せ env.toJSON() を postMessage で渡す自己完結HTMLを出力（official 描画）。
      2. [後方互換] 関数レンダラJS(assets/cabt_renderer.js)があれば旧注入方式で出力。
      3. どちらも無ければ official 描画は不可のため、公式フォーマットの可視化JSON
         （env.steps[0][0]["visualize"]）を `.json` で保存（Kaggleの Open Visualizer 用）。
    返り値の "output"/"renderer" で結果を判別できる。
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    vis_path = Path(visualizer_html) if visualizer_html else default_visualizer_path()
    if vis_path.exists():
        out = out.with_suffix(".html")
        html = build_replay_html(
            env, vis_path.read_text(encoding="utf-8"),
            title=out.stem, agent_names=agent_names)
        out.write_text(html, encoding="utf-8")
        return {"output": str(out), "renderer": "official", "steps": len(env.steps)}

    rjs = Path(renderer_js) if renderer_js else default_renderer_path()
    if rjs.exists():
        out = out.with_suffix(".html")
        html = inject_renderer(env.render(mode="html"), rjs.read_text(encoding="utf-8"))
        out.write_text(html, encoding="utf-8")
        return {"output": str(out), "renderer": "legacy-js", "steps": len(env.steps)}

    # ビジュアライザ未配置: official 描画はできないので公式フォーマットJSONを保存
    out = out.with_suffix(".json")
    vis = env.steps[0][0].get("visualize") or []
    out.write_text(json.dumps(vis, ensure_ascii=False), encoding="utf-8")
    return {"output": str(out), "renderer": "json", "steps": len(env.steps)}
