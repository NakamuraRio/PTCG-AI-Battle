"""リプレイJSON(visualize_data出力) -> 自己完結HTMLビューア生成。

current にカード名・HP・エネ等が埋め込まれているため、JSONを埋め込むだけで
オフライン再生できる。手番送り/スライダー/自動再生付き。
"""
from __future__ import annotations
import json
from pathlib import Path

_TEMPLATE = """<!DOCTYPE html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root{color-scheme:dark light}
body{font-family:system-ui,"Segoe UI",sans-serif;margin:0;background:#0f1116;color:#e6e8ee}
#bar{position:sticky;top:0;background:#171a22;padding:10px 14px;display:flex;gap:10px;
  align-items:center;flex-wrap:wrap;border-bottom:1px solid #2a2f3a;z-index:5}
#bar button{background:#2a2f3a;color:#e6e8ee;border:1px solid #3a414f;border-radius:6px;
  padding:6px 12px;cursor:pointer;font-size:14px}
#bar button:hover{background:#39414f}
#slider{flex:1;min-width:160px}
.meta{font-size:13px;color:#9aa3b2}
.turnbadge{background:#2d5bff;color:#fff;border-radius:6px;padding:2px 8px;font-size:12px}
.win{background:#1f8b4c;color:#fff;border-radius:6px;padding:2px 8px;font-size:12px}
#board{display:flex;flex-direction:column;gap:8px;padding:14px;max-width:1100px;margin:0 auto}
.side{border:1px solid #2a2f3a;border-radius:10px;padding:10px}
.side.act{border-color:#2d5bff;box-shadow:0 0 0 1px #2d5bff inset}
.side h3{margin:0 0 8px;font-size:14px;font-weight:500;display:flex;gap:8px;align-items:center}
.counts{font-size:12px;color:#9aa3b2;display:flex;gap:12px;flex-wrap:wrap}
.row{display:flex;gap:8px;flex-wrap:wrap;margin-top:6px}
.lbl{font-size:11px;color:#7d8595;width:48px;flex:none;align-self:center}
.card{background:#1c2029;border:1px solid #333a47;border-radius:8px;padding:6px 8px;
  min-width:120px;max-width:150px;font-size:12px}
.card.active{border-color:#c9a227;min-width:140px}
.card.empty{color:#5b6373;border-style:dashed;display:flex;align-items:center;justify-content:center}
.card .nm{font-weight:500;font-size:12.5px;line-height:1.25;margin-bottom:4px}
.hpwrap{display:flex;align-items:center;gap:6px}
.hp{height:6px;background:#3a414f;border-radius:3px;flex:1;overflow:hidden}
.hp>div{height:100%;background:#4caf50}
.hp>div.low{background:#e0533d}
.hpt{font-size:11px;color:#9aa3b2}
.tags{margin-top:4px;display:flex;gap:4px;flex-wrap:wrap}
.tag{font-size:10px;background:#2a2f3a;border-radius:4px;padding:1px 5px;color:#c7cdd9}
.tag.en{background:#3a2f15;color:#e7c66b}
.tag.st{background:#4a1f1f;color:#f0a0a0}
.mid{display:flex;gap:14px;flex-wrap:wrap}
.panel{flex:1;min-width:240px;border:1px solid #2a2f3a;border-radius:10px;padding:10px}
.panel h4{margin:0 0 6px;font-size:13px;font-weight:500;color:#9aa3b2}
.logs{font-size:12px;line-height:1.5;color:#c7cdd9;max-height:160px;overflow:auto}
.sel{font-size:13px}
.sel b{color:#7fb0ff}
</style></head>
<body>
<div id="bar">
  <button id="first">|◀</button><button id="prev">◀</button>
  <button id="next">▶</button><button id="last">▶|</button>
  <button id="pturn">前ターン</button><button id="nturn">次ターン</button>
  <button id="play">自動再生</button>
  <input id="slider" type="range" min="0" value="0">
  <span class="meta" id="pos"></span>
  <span class="meta" id="status"></span>
</div>
<div id="board"></div>
<script>
const STEPS = __DATA__;
let i = 0, timer = null;
const $ = s => document.getElementById(s);
const ENERGY_SHORT = {Grass:"草",Fire:"炎",Water:"水",Lightning:"雷",Psychic:"超",
  Fighting:"闘",Darkness:"悪",Metal:"鋼",Dragon:"龍",Colorless:"無",Rainbow:"虹"};

function esc(s){return String(s==null?"":s).replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));}

function energyTags(c){
  const arr=c.energies||[]; if(!arr.length) return "";
  const cnt={}; arr.forEach(e=>{const k=ENERGY_SHORT[e]||e;cnt[k]=(cnt[k]||0)+1;});
  return Object.entries(cnt).map(([k,n])=>`<span class="tag en">${esc(k)}×${n}</span>`).join("");
}
function card(c, isActive){
  if(!c) return '<div class="card empty">―</div>';
  let hp="";
  if(c.hp!=null && c.maxHp){
    const pct=Math.max(0,100*c.hp/c.maxHp), low=pct<34?" low":"";
    hp=`<div class="hpwrap"><div class="hp"><div class="${low}" style="width:${pct}%"></div></div>`
      +`<span class="hpt">${c.hp}/${c.maxHp}</span></div>`;
  }
  let tags=energyTags(c);
  if((c.tools||[]).length) tags+=`<span class="tag">道具×${c.tools.length}</span>`;
  if(c.appearThisTurn) tags+=`<span class="tag">新規</span>`;
  return `<div class="card${isActive?' active':''}"><div class="nm">${esc(c.name||('#'+c.id))}</div>`
    +hp+(tags?`<div class="tags">${tags}</div>`:"")+`</div>`;
}
function statusTags(p){
  const m={poisoned:"どく",burned:"やけど",asleep:"ねむり",paralyzed:"まひ",confused:"こんらん"};
  return Object.entries(m).filter(([k])=>p[k]).map(([,v])=>`<span class="tag st">${v}</span>`).join("");
}
function sidePanel(p, idx, acting){
  const active=(p.active||[])[0];
  const bench=(p.bench||[]).map(b=>card(b,false)).join("")||'<div class="card empty">ベンチなし</div>';
  const prize=(p.prize||[]).length, taken=6-prize;
  return `<div class="side${idx===acting?' act':''}">`
    +`<h3>プレイヤー ${idx} ${idx===acting?'<span class="turnbadge">手番</span>':''} ${statusTags(p)}</h3>`
    +`<div class="counts"><span>手札 ${p.handCount??0}</span><span>山札 ${p.deckCount??0}</span>`
    +`<span>サイド 残${prize}/取${taken}</span><span>トラッシュ ${(p.discard||[]).length}</span></div>`
    +`<div class="row"><span class="lbl">バトル場</span>${card(active,true)}</div>`
    +`<div class="row"><span class="lbl">ベンチ</span>${bench}</div></div>`;
}
function logLine(lg){
  const cid=lg.cardId?` [${lg.cardId}]`:"";
  return `<div>P${lg.playerIndex??"?"} <b>${esc(lg.type)}</b>${esc(cid)}`
    +(lg.attackId?` atk:${lg.attackId}`:"")+(lg.value!=null?` ${lg.value}`:"")+`</div>`;
}
function render(){
  const s=STEPS[i], cur=s.current||{}, P=cur.players||[];
  const acting=cur.yourIndex;
  let html="";
  if(P[1]) html+=sidePanel(P[1],1,acting);
  if(P[0]) html+=sidePanel(P[0],0,acting);
  const sel=s.select;
  const selHtml=sel?`<div class="sel">種別 <b>${esc(sel.type)}</b> / 文脈 <b>${esc(sel.context)}</b>`
    +`<br>選択肢 ${ (sel.option||[]).length } 個（${sel.minCount}〜${sel.maxCount}個選ぶ）</div>`
    :'<div class="sel">―</div>';
  const logs=(s.logs||[]).map(logLine).join("")||"<div>―</div>";
  html+=`<div class="mid"><div class="panel"><h4>この時点の選択</h4>${selHtml}</div>`
    +`<div class="panel"><h4>直近のできごと(logs)</h4><div class="logs">${logs}</div></div></div>`;
  $("board").innerHTML=html;
  $("pos").textContent=`手番 ${i+1}/${STEPS.length}  (turn ${cur.turn??0})`;
  const res=cur.result;
  $("status").innerHTML=(res!=null&&res!==-1)
    ?`<span class="win">決着: 勝者 P${res}</span>`:"";
  $("slider").value=i;
}
function go(n){i=Math.max(0,Math.min(STEPS.length-1,n));render();}
function nextTurn(d){
  const t=STEPS[i].current?.turn;
  let j=i;
  while(j>0&&j<STEPS.length-1){j+=d; if((STEPS[j].current?.turn)!==t)break;}
  go(j);
}
$("first").onclick=()=>go(0); $("last").onclick=()=>go(STEPS.length-1);
$("prev").onclick=()=>go(i-1); $("next").onclick=()=>go(i+1);
$("pturn").onclick=()=>nextTurn(-1); $("nturn").onclick=()=>nextTurn(1);
$("slider").max=STEPS.length-1; $("slider").oninput=e=>go(+e.target.value);
$("play").onclick=()=>{
  if(timer){clearInterval(timer);timer=null;$("play").textContent="自動再生";return;}
  $("play").textContent="停止";
  timer=setInterval(()=>{ if(i>=STEPS.length-1){clearInterval(timer);timer=null;$("play").textContent="自動再生";return;} go(i+1);},400);
};
document.addEventListener("keydown",e=>{if(e.key==="ArrowRight")go(i+1);if(e.key==="ArrowLeft")go(i-1);});
render();
</script></body></html>
"""


def render_html(steps: list, title: str = "PTCG replay") -> str:
    """リプレイのstepリスト -> HTML文字列。"""
    data = json.dumps(steps, ensure_ascii=False)
    return _TEMPLATE.replace("__DATA__", data).replace("__TITLE__", title)


def json_to_html(json_path: str | Path, html_path: str | Path | None = None) -> str:
    """保存済みリプレイJSON -> HTMLファイルを書き出し、そのパスを返す。"""
    jp = Path(json_path)
    steps = json.loads(jp.read_text(encoding="utf-8"))
    out = Path(html_path) if html_path else jp.with_suffix(".html")
    out.write_text(render_html(steps, title=jp.stem), encoding="utf-8")
    return str(out)
