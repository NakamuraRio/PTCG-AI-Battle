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


_LIVE_PAGE_TEMPLATE = r"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>__TITLE__</title>
<style>
html,body{margin:0;height:100%;background:#1b1b1f;color:#ddd;font:13px/1.4 sans-serif}
#bar{height:26px;line-height:26px;padding:0 10px;background:#26262b;white-space:nowrap;overflow:hidden}
#bar button{margin-left:8px;font-size:11px;background:#3a3a42;color:#ddd;border:1px solid #555;
  border-radius:3px;cursor:pointer;padding:1px 8px}
#bar button.on{background:#2d6cdf;border-color:#2d6cdf;color:#fff}
#vis{display:none;border:0;width:100%;height:calc(100vh - 26px)}
#board{display:block;height:calc(100vh - 26px);overflow-y:auto;padding:6px 14px;box-sizing:border-box}
.zone{display:flex;align-items:flex-start;gap:6px;flex-wrap:wrap;margin:3px 0;min-height:20px}
.lab{color:#8a8a94;font-size:11px;margin:4px 0 1px}
.cnt{color:#aaa;font-size:11px;align-self:center;margin-right:10px}
.card{position:relative;width:64px;cursor:zoom-in;flex:none}
.card img{width:64px;border-radius:3px;display:block}
.back{width:46px;height:64px;border-radius:3px;background:linear-gradient(135deg,#2b4a6b,#152238);
  border:1px solid #3d5a7a;display:flex;align-items:center;justify-content:center;
  color:#7aa;font-size:16px;flex:none}
.pkwrap{flex:none;width:78px}
.pk{position:relative;width:76px;cursor:zoom-in}
.pk img{width:76px;border-radius:3px;display:block}
.hp{position:absolute;left:0;right:0;bottom:0;background:#000b;color:#9f9;font-size:10px;
  text-align:center;border-radius:0 0 3px 3px}
.hp.dmg{color:#ff8f8f}
.att{display:flex;margin-top:1px;gap:1px;flex-wrap:wrap}
.att img{width:17px;border-radius:2px;cursor:zoom-in}
.cond{position:absolute;top:0;left:0;background:#c0392b;color:#fff;font-size:9px;
  padding:0 3px;border-radius:2px 0 3px 0}
.pilewrap{position:relative;flex:none;cursor:pointer}
.badge{position:absolute;right:-5px;top:-5px;background:#555;border-radius:8px;
  font-size:10px;padding:0 5px;z-index:1}
#mid{display:flex;gap:14px;align-items:center;margin:5px 0;border-top:1px solid #333;
  border-bottom:1px solid #333;padding:4px 0}
#modal{display:none;position:fixed;inset:0;background:#000d;z-index:10;align-items:center;
  justify-content:center;align-content:center;flex-wrap:wrap;gap:10px;overflow:auto;padding:24px;
  cursor:zoom-out}
#modal img{width:250px;border-radius:10px}
#modal.grid img{width:120px;border-radius:5px}
</style>
</head>
<body>
<div id="bar"><span id="stat">接続中…</span>
<button id="bimg" class="on">画像盤面</button><button id="btxt">テキスト詳細</button>
<span style="color:#777;font-size:11px;margin-left:10px">カードはクリックで拡大</span></div>
<div id="board"><div class="lab" style="margin-top:20px">対局データを待っています…</div></div>
<iframe id="vis" title="__TITLE__"></iframe>
<div id="modal"></div>
<script>
const IMG = 'https://ptcgvis.heroz.jp/img/bqucewmzuceknw/';
const VIEWER = __VIEWER__;
const iframe = document.getElementById('vis');
const stat = document.getElementById('stat');
const board = document.getElementById('board');
const modal = document.getElementById('modal');
let ready = false, lastRev = null, paused = false;
let PILES = {};

// ---- 表示切替・モーダル ----
function setView(img) {
  board.style.display = img ? 'block' : 'none';
  iframe.style.display = img ? 'none' : 'block';
  document.getElementById('bimg').className = img ? 'on' : '';
  document.getElementById('btxt').className = img ? '' : 'on';
}
document.getElementById('bimg').onclick = () => setView(true);
document.getElementById('btxt').onclick = () => setView(false);
modal.onclick = () => { modal.style.display = 'none'; };
board.addEventListener('click', (e) => {
  const c = e.target.closest('[data-card]');
  if (c) {
    modal.className = '';
    modal.innerHTML = '<img src="' + IMG + c.dataset.card + '.png">';
    modal.style.display = 'flex';
    return;
  }
  const p = e.target.closest('[data-pile]');
  if (p && PILES[p.dataset.pile] && PILES[p.dataset.pile].length) {
    modal.className = 'grid';
    modal.innerHTML = PILES[p.dataset.pile].map(
      (id) => '<img src="' + IMG + id + '.png" loading="lazy">').join('');
    modal.style.display = 'flex';
  }
});

// ---- 盤面レンダリング ----
function thumb(id) {
  return '<div class="card" data-card="' + id + '"><img src="' + IMG + id +
         'm.png" loading="lazy"></div>';
}
function backs(n) {
  let h = '';
  for (let i = 0; i < n; i++) h += '<div class="back">🂠</div>';
  return h || '<span class="cnt">なし</span>';
}
function condBadges(ps) {
  const c = [];
  if (ps.poisoned) c.push('どく');
  if (ps.burned) c.push('やけど');
  if (ps.asleep) c.push('ねむり');
  if (ps.paralyzed) c.push('マヒ');
  if (ps.confused) c.push('こんらん');
  return c;
}
function pokemon(pk, conds) {
  if (!pk) return '<span class="cnt">（なし）</span>';
  let h = '<div class="pkwrap"><div class="pk" data-card="' + pk.id + '">' +
          '<img src="' + IMG + pk.id + 'm.png" loading="lazy">';
  if (pk.hp != null) {
    h += '<div class="hp' + (pk.hp < pk.maxHp ? ' dmg' : '') + '">HP ' +
         pk.hp + '/' + pk.maxHp + '</div>';
  }
  if (conds && conds.length) h += '<div class="cond">' + conds.join('・') + '</div>';
  h += '</div>';
  const att = (pk.energyCards || []).concat(pk.tools || []);
  if (att.length) {
    h += '<div class="att">' + att.map((c) =>
      '<img src="' + IMG + c.id + 'm.png" loading="lazy" data-card="' + c.id + '">'
    ).join('') + '</div>';
  }
  return h + '</div>';
}
function pile(ps, key) {
  const dis = ps.discard || [];
  PILES[key] = dis.map((c) => c.id);
  if (!dis.length) return '<span class="cnt">トラッシュ 0</span>';
  return '<div class="pilewrap" data-pile="' + key + '"><div class="card">' +
         '<img src="' + IMG + dis[dis.length - 1].id + 'm.png" loading="lazy">' +
         '</div><div class="badge">' + dis.length + '</div></div>';
}
function counts(ps) {
  return '<span class="cnt">山札 ' + (ps.deckCount != null ? ps.deckCount : '?') +
         '</span><span class="cnt">サイド ' + ((ps.prize || []).length) + '</span>' +
         '<span class="cnt">手札 ' + (ps.handCount != null ? ps.handCount :
           (ps.hand || []).length) + '</span>';
}
function renderBoard(env) {
  const viz = ((env.steps || [[{}]])[0][0] || {}).visualize || [];
  if (!viz.length) return;
  const it = viz[viz.length - 1];
  const cur = it.current || {};
  const P = cur.players || [];
  const me = P[VIEWER] || {}, opp = P[1 - VIEWER] || {};
  const names = (env.info && env.info.TeamNames) || ['P0', 'P1'];
  PILES = {};
  const oppHand = (opp.handCount != null ? opp.handCount : (opp.hand || []).length);
  const myHand = (me.hand || []).map((c) =>
    (c && c.id) ? thumb(c.id) : '<div class="back">🂠</div>').join('') ||
    '<span class="cnt">なし</span>';
  const stadium = (cur.stadium || [])[0];
  let h = '';
  h += '<div class="lab">相手（' + names[1 - VIEWER] + '）手札 ' + oppHand + '枚</div>';
  h += '<div class="zone">' + backs(oppHand) + '</div>';
  h += '<div class="zone">' + counts(opp) + pile(opp, 'dOpp') + '</div>';
  h += '<div class="lab">相手ベンチ</div><div class="zone">' +
       ((opp.bench || []).map((b) => pokemon(b)).join('') || '<span class="cnt">なし</span>') + '</div>';
  h += '<div class="lab">相手バトル場</div><div class="zone">' +
       pokemon((opp.active || [])[0], condBadges(opp)) + '</div>';
  h += '<div id="mid"><span class="cnt">ターン ' + (cur.turn || 0) + '</span>' +
       '<span class="cnt">スタジアム:</span>' +
       (stadium ? thumb(stadium.id) : '<span class="cnt">なし</span>') + '</div>';
  h += '<div class="lab">自分バトル場</div><div class="zone">' +
       pokemon((me.active || [])[0], condBadges(me)) + '</div>';
  h += '<div class="lab">自分ベンチ</div><div class="zone">' +
       ((me.bench || []).map((b) => pokemon(b)).join('') || '<span class="cnt">なし</span>') + '</div>';
  h += '<div class="zone">' + counts(me) + pile(me, 'dMe') + '</div>';
  h += '<div class="lab">自分の手札</div><div class="zone">' + myHand + '</div>';
  board.innerHTML = h;
}

// ---- 公式テキストビジュアライザ側の整形 ----
function tidyViewer() {
  try {
    const doc = iframe.contentDocument;
    if (!doc) return;
    // 「Open Visualizer」ボタンは公式カード画像ビジュアライザ
    // (ptcgvis.heroz.jp) へリプレイをPOSTして新タブで開く入口なので残す。
    if (!paused) {
      // 自動再生を止めて「常に最新盤面」へピン留めする。
      // コントロールバーはテキスト無しのアイコンbutton列
      // [再開, 前へ, 一時停止, 次へ] — 3番目が一時停止。
      const svgBtns = Array.from(doc.querySelectorAll('button'))
        .filter((b) => !(b.textContent || '').trim());
      if (svgBtns.length >= 4) {
        svgBtns[2].click();
        paused = true;
        lastRev = null;  // 直後のpollで最新stepを再送してピン留め
      }
    }
  } catch (e) { /* 触れない場合は手動操作にフォールバック */ }
}

// ---- ポーリング ----
async function poll() {
  try {
    // 変更検知は軽量な/versionで行い、state.json全文は変化時のみ取得する
    const vres = await fetch('version', {cache: 'no-store'});
    const rev = (await vres.text()).trim();
    if (ready && rev !== lastRev) {
      const res = await fetch('state.json', {cache: 'no-store'});
      const text = await res.text();
      lastRev = rev;
      const env = JSON.parse(text);
      const nsteps = (env.steps || []).length;
      const agents = (env.info && env.info.TeamNames || []).map((n) => ({name: n}));
      iframe.contentWindow.postMessage(
        { environment: env, agents: agents, step: Math.max(0, nsteps - 1) }, '*');
      renderBoard(env);
      const done = (env.statuses || []).indexOf('DONE') >= 0;
      stat.textContent = (done ? '対局終了' : '対局中') + ' | step ' + nsteps +
        ' | ' + ((env.info && env.info.TeamNames) || []).join(' vs ');
    }
    setTimeout(tidyViewer, 300);
  } catch (e) { stat.textContent = '状態取得エラー: ' + e; }
  setTimeout(poll, __POLL__);
}

window.addEventListener('message', function (e) {
  if (e && e.data && e.data.ready) { ready = true; }
});

fetch('visualizer.html', {cache: 'no-store'}).then((r) => r.text()).then((t) => {
  const blob = new Blob([t], { type: 'text/html' });
  iframe.src = URL.createObjectURL(blob);
  poll();
});
</script>
</body>
</html>
"""


def build_live_html(title: str = "PTCG Live", poll_ms: int = 1000,
                    viewer_side: Optional[int] = None) -> str:
    """ライブ表示のプレイヤーページ。

    既定表示は「画像盤面」: 公式カード画像
    (ptcgvis.heroz.jp/img/…/{cardId}m.png) を使い、最新盤面を毎手描画する
    真のライブビュー。クリックで原寸拡大、トラッシュは一覧モーダル。
    「テキスト詳細」に切り替えると公式cabtビジュアライザ(iframe)で
    ステップ送り・選択肢・履歴を確認できる（Open Visualizerボタンから
    その時点までのリプレイをカード画像で別タブ再生も可能）。
    どちらのビューも、このページが受け取る視点制限済みデータのみを使う。
    """
    title_safe = title.replace("<", "").replace(">", "").replace('"', "")
    return (_LIVE_PAGE_TEMPLATE
            .replace("__TITLE__", title_safe)
            .replace("__VIEWER__", str(int(viewer_side or 0)))
            .replace("__POLL__", str(int(poll_ms))))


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
        self._player_html = build_live_html(title=title,
                                            viewer_side=viewer_side)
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
