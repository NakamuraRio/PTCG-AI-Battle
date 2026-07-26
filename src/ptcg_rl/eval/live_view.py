"""公式cabtビジュアライザをローカル対局のライブ盤面表示に転用する。

公式ビジュアライザ(assets/cabt_visualizer.html)は「postMessageで
`{environment: <kaggle env JSON>}` を受けて描画する」表示専用の単一HTMLアプリ
（受信契約は cabt_replay.py 参照）。kaggle_environments を通さないローカル対局
(PTCGGame)でも、`visualize_data()` の可視化配列を env JSON の骨格
(assets/cabt_env_template.json) に差し込めば同じ official 描画が得られる。

用途:
  - build_env_json()   : 可視化配列 -> env.toJSON() 互換 dict（偽装env）
  - save_static_html() : 対局後のリプレイHTML（人間対局のレビュー用）
  - LiveViewer         : 対局中のライブ表示。HTTPで player / state.json を配り、
                         ブラウザが state.json をポーリングして最新盤面へ追従する。
"""
from __future__ import annotations
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

from .cabt_replay import _js_safe, build_replay_html, default_visualizer_path


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def default_template_path() -> Path:
    return _repo_root() / "assets" / "cabt_env_template.json"


def load_env_template(path: str | Path | None = None) -> dict:
    p = Path(path) if path else default_template_path()
    return json.loads(p.read_text(encoding="utf-8"))


def build_env_json(viz: list, team_names: list[str],
                   done: bool = False,
                   rewards: Optional[list[float]] = None,
                   template: Optional[dict] = None) -> dict:
    """可視化配列（visualize_data()のJSON）を env.toJSON() 互換dictへ包む。

    ビジュアライザは environment.steps[0][0].visualize の配列で盤面を描き、
    steps の長さでステップ送りUIを作る（実リプレイの構造に合わせる）。
    """
    env = dict(template or load_env_template())
    env["info"] = {"TeamNames": list(team_names)}
    env["statuses"] = ["DONE", "DONE"] if done else ["ACTIVE", "INACTIVE"]
    env["rewards"] = list(rewards) if rewards is not None else [0, 0]
    n = max(1, len(viz))
    blank = {"action": None, "reward": 0, "info": {}, "observation": {},
             "status": "ACTIVE"}
    first = dict(blank)
    first["visualize"] = list(viz)
    steps = [[first, dict(blank)]]
    for _ in range(n - 1):
        steps.append([dict(blank), dict(blank)])
    env["steps"] = steps
    return env


def redact_viz_for_player(viz: list, viewer: int) -> list:
    """可視化配列を「viewer側の人間が実バトルで見てよい情報」だけに削る。

    SDKの visualize_data() は観戦者用の完全情報（両者の手札・サイド・山札の
    中身と順序・相手の選択UI）を含むため、そのまま配信すると実バトル条件に
    ならない。ブラウザへ送るデータ自体から隠すことで「開発者ツールで見れば
    見える」も封じる。

    隠す: 相手の手札の中身 / 両者のサイドの中身 / 両者の山札の中身と順序 /
          相手手番の選択UI(select/selected)・logs・looking
    残す: バトル場・ベンチ・付属カード・トラッシュ・スタジアム・特殊状態・
          枚数情報(handCount/deckCount/サイド枚数)・自分手番の選択UIとlogs
    """
    import copy
    out = []
    for item in viz:
        it = copy.deepcopy(item)
        cur = it.get("current") or {}
        actor = int(cur.get("yourIndex", viewer))
        players = cur.get("players") or []
        for p, ps in enumerate(players):
            if not isinstance(ps, dict):
                continue
            # 山札: 中身と順序は誰のものも見えない（枚数はdeckCountで残る）
            if ps.get("deck"):
                ps["deck"] = []
            # サイド: 実バトルでは自分の分も裏向き（枚数=リスト長は保つ）
            prize = ps.get("prize")
            if prize:
                ps["prize"] = [None] * len(prize)
            # 相手の手札: 裏向きプレースホルダに置換（枚数は保つ）
            if p != viewer:
                hand = ps.get("hand")
                if hand:
                    ps["hand"] = [{"id": 0, "serial": -1, "playerIndex": p,
                                   "name": "???"} for _ in hand]
        if actor != viewer:
            # 相手の意思決定UIは一切見せない（選択肢は相手の私有情報を含む）
            it["select"] = None
            it["selected"] = None
            it["logs"] = []
            if cur.get("looking"):
                cur["looking"] = None
        out.append(it)
    return out


class _EnvShim:
    """cabt_replay.build_replay_html が期待する env.toJSON() 契約の最小実装。"""

    def __init__(self, env_json: dict) -> None:
        self._env = env_json
        self.steps = env_json.get("steps", [])

    def toJSON(self) -> dict:  # noqa: N802 (kaggle_environments命名に合わせる)
        return self._env


def save_static_html(viz: list, path: str | Path, team_names: list[str],
                     done: bool = True, rewards: Optional[list[float]] = None,
                     visualizer_html: str | Path | None = None,
                     title: str = "Human Match Replay",
                     viewer_side: Optional[int] = None) -> Path:
    """対局の可視化配列から自己完結リプレイHTMLを保存する（official描画）。

    viewer_side を渡すとそのプレイヤー視点に情報を削る（実バトル条件の再現）。
    Noneなら完全情報（対局後の検討用）。
    """
    vis_path = Path(visualizer_html) if visualizer_html else default_visualizer_path()
    if not vis_path.exists():
        raise FileNotFoundError(
            f"公式ビジュアライザが見つかりません: {vis_path}\n"
            "bash scripts/build_cabt_visualizer.sh で生成してください。")
    if viewer_side is not None:
        viz = redact_viz_for_player(viz, viewer_side)
    env = build_env_json(viz, team_names, done=done, rewards=rewards)
    html = build_replay_html(_EnvShim(env), vis_path.read_text(encoding="utf-8"),
                             title=title, agent_names=team_names)
    out = Path(path).with_suffix(".html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


def build_live_html(title: str = "PTCG Live", poll_ms: int = 1000) -> str:
    """ライブ表示のプレイヤーページ。

    /visualizer.html を Blob iframe に読み込み、ready 受信後に /version を
    ポーリングして変化があれば /state.json を取得し {environment, step: 最新}
    を再投入する。Blob は生成元と同一オリジンなので contentDocument に触れ、
    Kaggle向けポップアウト用の「Open Visualizer」ボタン除去と自動一時停止
    （最新盤面へのピン留め）を行う。
    """
    title_js = _js_safe(json.dumps(title, ensure_ascii=False))
    return f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{title}</title>
<style>
html,body{{margin:0;height:100%;background:#1b1b1f;color:#ddd;font:12px sans-serif}}
#bar{{height:24px;line-height:24px;padding:0 10px;background:#26262b}}
#vis{{display:block;border:0;width:100%;height:calc(100vh - 24px)}}
</style>
</head>
<body>
<div id="bar">接続中…</div>
<iframe id="vis" title={title_js}></iframe>
<script>
const iframe = document.getElementById('vis');
const bar = document.getElementById('bar');
let ready = false, lastRev = null;

let paused = false;
function tidyViewer() {{
  try {{
    const doc = iframe.contentDocument;
    if (!doc) return;
    // Kaggle向けポップアウトの「Open Visualizer」ボタンはローカルでは
    // 機能しない上に紛らわしいので取り除く。
    for (const b of doc.querySelectorAll('button')) {{
      if ((b.textContent || '').indexOf('Open Visualizer') >= 0) b.remove();
    }}
    if (!paused) {{
      // 自動再生を止めて「常に最新盤面」へピン留めする。
      // コントロールバーはテキスト無しのアイコンbutton列
      // [再開, 前へ, 一時停止, 次へ] — 3番目が一時停止。
      const svgBtns = Array.from(doc.querySelectorAll('button'))
        .filter(b => !(b.textContent || '').trim());
      if (svgBtns.length >= 4) {{
        svgBtns[2].click();
        paused = true;
        lastRev = null;  // 直後のpollで最新stepを再送してピン留め
      }}
    }}
  }} catch (e) {{ /* 触れない場合は手動操作にフォールバック */ }}
}}

async function poll() {{
  try {{
    // 変更検知は軽量な/versionで行い、state.json全文は変化時のみ取得する
    const vres = await fetch('version', {{cache: 'no-store'}});
    const rev = (await vres.text()).trim();
    if (ready && rev !== lastRev) {{
      const res = await fetch('state.json', {{cache: 'no-store'}});
      const text = await res.text();
      lastRev = rev;
      const env = JSON.parse(text);
      const nsteps = (env.steps || []).length;
      const agents = (env.info && env.info.TeamNames || []).map(n => ({{name: n}}));
      iframe.contentWindow.postMessage(
        {{ environment: env, agents: agents, step: Math.max(0, nsteps - 1) }}, '*');
      const done = (env.statuses || []).indexOf('DONE') >= 0;
      bar.textContent = (done ? '対局終了' : '対局中') + ' | step ' + nsteps +
        ' | ' + ((env.info && env.info.TeamNames) || []).join(' vs ');
    }}
    setTimeout(tidyViewer, 300);
  }} catch (e) {{ bar.textContent = '状態取得エラー: ' + e; }}
  setTimeout(poll, {poll_ms});
}}

window.addEventListener('message', function (e) {{
  if (e && e.data && e.data.ready) {{ ready = true; }}
}});

fetch('visualizer.html', {{cache: 'no-store'}}).then(r => r.text()).then(t => {{
  const blob = new Blob([t], {{ type: 'text/html' }});
  iframe.src = URL.createObjectURL(blob);
  poll();
}});
</script>
</body>
</html>
"""


class LiveViewer:
    """対局中の盤面をブラウザへライブ配信する極小HTTPサーバ。

    使い方:
        viewer = LiveViewer(team_names=["you", "ionos"]); url = viewer.start()
        ...各手番後に viewer.update(json.loads(game.visualize()))...
        viewer.update(viz, done=True); viewer.stop()  # 終局後
    """

    def __init__(self, team_names: list[str], port: int = 8765,
                 visualizer_html: str | Path | None = None,
                 title: str = "PTCG Live",
                 viewer_side: Optional[int] = None) -> None:
        """viewer_side を渡すと、そのプレイヤーが実バトルで見てよい情報だけを
        配信する（redact_viz_for_player適用）。Noneなら完全情報（観戦用）。"""
        self._vis_path = (Path(visualizer_html) if visualizer_html
                          else default_visualizer_path())
        if not self._vis_path.exists():
            raise FileNotFoundError(
                f"公式ビジュアライザが見つかりません: {self._vis_path}")
        self._template = load_env_template()
        self._team_names = list(team_names)
        self._viewer_side = viewer_side
        self._lock = threading.Lock()
        self._rev = 0  # /version用の更新カウンタ（クライアントの軽量変更検知）
        self._state_json = json.dumps(
            build_env_json([], self._team_names, template=self._template),
            ensure_ascii=False)
        self._player_html = build_live_html(title=title)
        self._vis_html = self._vis_path.read_text(encoding="utf-8")
        self._port = port
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    # -- 配信内容の更新 --------------------------------------------------
    def update(self, viz: list, done: bool = False,
               rewards: Optional[list[float]] = None) -> None:
        if self._viewer_side is not None:
            viz = redact_viz_for_player(viz, self._viewer_side)
        env = build_env_json(viz, self._team_names, done=done, rewards=rewards,
                             template=self._template)
        text = json.dumps(env, ensure_ascii=False)
        with self._lock:
            self._state_json = text
            self._rev += 1

    # -- サーバ -----------------------------------------------------------
    def start(self) -> str:
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?")[0]
                if path in ("/", "/index.html"):
                    body = outer._player_html.encode("utf-8")
                    ctype = "text/html; charset=utf-8"
                elif path == "/visualizer.html":
                    body = outer._vis_html.encode("utf-8")
                    ctype = "text/html; charset=utf-8"
                elif path == "/state.json":
                    with outer._lock:
                        body = outer._state_json.encode("utf-8")
                    ctype = "application/json; charset=utf-8"
                elif path == "/version":
                    with outer._lock:
                        body = str(outer._rev).encode("ascii")
                    ctype = "text/plain"
                else:
                    self.send_error(404)
                    return
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # タブを閉じた等。CLI画面を汚さない

            def log_message(self, *args) -> None:  # 静かに
                pass

        class _QuietServer(ThreadingHTTPServer):
            def handle_error(self, request, client_address) -> None:
                import sys as _sys
                exc = _sys.exc_info()[1]
                if isinstance(exc, ConnectionError):
                    return  # 接続断は握りつぶす（それ以外は既定の表示を残す）
                super().handle_error(request, client_address)

        self._httpd = _QuietServer(("0.0.0.0", self._port), Handler)
        self._port = self._httpd.server_address[1]  # port=0なら実ポートへ
        self._thread = threading.Thread(target=self._httpd.serve_forever,
                                        daemon=True)
        self._thread.start()
        return f"http://localhost:{self._port}/"

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
