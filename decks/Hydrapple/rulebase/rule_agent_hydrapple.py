"""カミツオロチex×メガニウム ルールベース (hydrapple rulebase v1)

decks/Dragapult/rulebase_v4/rule_agent_enhanced.py の骨格（整数スコアリング＋
要素スイッチ＋deck.csv 3段探索）を移植し、戦略部を Hydrapple 用に書き下ろした。
ドメイン知識の出典: docs/カミツオロチexメガニウム模範プレイブック.md
（§0=エンジン実測の正。§1以降のWeb知識は仮説であり、採否は8,100戦測定で決める）

デッキの骨格（エンジン実測 2026-07-30）:
  主砲   カミツオロチex(150) HP330: 特性じゅくせいチャージ(手札の基本草を任意の
         自ポケモンへ+30回復) / みつあめストーム(195, 無無)=30+自場の草エネ数×30
  倍化   メガニウム(710): 特性おいしげる=自場の基本草エネが草2個分（重複しない）
  加速   オーガポンみどりのめんex(96, tera): 特性みどりのまい(手札の基本草を自身へ
         +1ドロー) / まんようしぐれ(120, 草草草)=30+両バトル場のエネ数×30
  初動   セレビィ(655): ときをめぐる(945, 草)=山から草ポケモン+スタジアム計3枚
  基盤   活力の森(1261)=草ポケモンは出した番でも進化できる（同一ターン多段進化）

中核方針（プレイブック§1〜§7の初版実装）:
  1. 初動: セレビィ立て→ときをめぐる/むしとりセットで 活力の森+進化ラインを収集
  2. 2〜3ターン目: 活力の森下でチコリータ→ベイリーフ→メガニウム、
     カジッチュ→カミッチュ→カミツオロチex を同一ターン多段進化で成立させる
  3. エネ: 毎ターン手貼り＋みどりのまい全機＋じゅくせいチャージで基本草を場に積む。
     おいしげる成立後は基本草5枚で みつあめストーム330（メガex級ワンパン）
  4. 攻撃: みつあめストームを主軸に、KO可能ならボス/プライムキャッチャーで呼ぶ。
     クルーエルアロー(キチキギスex)=ベンチ100狙撃の詰め筋
"""
import json
import os
import sys
from collections import defaultdict

from cg.api import AreaType, CardType, Log, LogType, Observation, SelectContext, OptionType, Card, Pokemon, State, all_card_data, to_observation_class

# ---------------------------------------------------------------------------
# deck.csv 3段探索（Kaggle本番は exec() で __file__ が無い。rulebase_v4 と同じ）
# ---------------------------------------------------------------------------
import pathlib as _pl


def _locate_deck_csv() -> _pl.Path:
    cands = []
    _here = globals().get("__file__")
    if _here:
        cands.append(_pl.Path(_here).resolve().parent / "deck.csv")
    cands.append(_pl.Path("deck.csv"))                            # cwd
    cands.append(_pl.Path("/kaggle_simulations/agent/deck.csv"))  # 本番展開先
    for p in cands:
        if p.exists():
            return p
    raise FileNotFoundError("deck.csv が見つかりません: "
                            + ", ".join(str(c) for c in cands))


_deck_csv = _locate_deck_csv()
my_deck = [int(x) for x in _deck_csv.read_text().split() if x.strip()][:60]

all_card = all_card_data()
card_table = {c.cardId: c for c in all_card}

# ---- 60枚のカードID ----
Applin = 346               # カジッチュ ×2 (SV9a 草。42=SV5aはドラゴンなので不採用)
Dipplin = 347              # カミッチュ ×2 (エネループ481: 草50・自エネ1枚手札戻し)
Hydrapple_ex = 150         # カミツオロチex ×2 (じゅくせいチャージ/みつあめストーム195)
Chikorita = 708            # チコリータ ×2
Bayleef = 709              # ベイリーフ ×2 (つきとばす1027: 草無50・相手入替)
Meganium = 710             # メガニウム ×2 (おいしげる/ソーラービーム1028: 草草無無140)
Ogerpon_ex = 96            # オーガポンみどりのめんex ×4 (みどりのまい/まんようしぐれ120)
Celebi = 655               # セレビィ ×2 (ときをめぐる945/ソーラーカッター946)
Fezandipiti_ex = 140       # キチキギスex ×1 (さかてにとる/クルーエルアロー183)
Meowth_ex = 1071           # ニャースex ×1 (おくのてキャッチ/しっぽをまく1546)
Ultra_Ball = 1121          # ハイパーボール ×3
Bug_Catching_Set = 1094    # むしとりセット ×4 (山上7枚→草ポケモン+基本草 計2枚)
Terastal_Orb = 1127        # テラスタルオーブ ×1 (対象はオーガポンexのみ: 150はtera=False)
Poke_Pad = 1152            # ポケパッド ×1 (非ルールポケモンサーチ)
Night_Stretcher = 1097     # 夜のタンカ ×1
Prime_Catcher = 1088       # プライムキャッチャー ×1 (ACE SPEC: 呼び出し+自入替)
Poke_Gear = 1122           # ポケギア3.0 ×1 (山上7枚からサポート)
Lillie_Determination = 1227  # リーリエの決心 ×4 (手札を戻して6枚/サイド6なら8枚)
Judge = 1213               # ジャッジマン ×2
Boss_Orders = 1182         # ボスの指令 ×2
Dawn = 1231                # ヒカリ ×1 (たね/1進化/2進化を1枚ずつ)
Lana_Aid = 1184            # スイレンのお世話 ×1 (トラッシュから非ルール+基本エネ計3枚)
Vitality_Forest = 1261     # 活力の森 ×3 (草ポケモンは出した番でも進化可)
Basic_Grass = 1            # 基本草エネルギー ×15

# ---- ワザID（エンジン実測） ----
ATK_SYRUP_STORM = 195      # みつあめストーム
ATK_MYRIAD_LEAF = 120      # まんようしぐれ
ATK_TRAVERSE_TIME = 945    # ときをめぐる
ATK_SOLAR_CUTTER = 946     # ソーラーカッター
ATK_ENERGY_LOOP = 481      # エネループ
ATK_PUSH_DOWN = 1027       # つきとばす
ATK_SOLAR_BEAM = 1028      # ソーラービーム
ATK_CRUEL_ARROW = 183      # クルーエルアロー
ATK_TUCK_TAIL = 1546       # しっぽをまく

HYDRAPPLE_LINE = (Applin, Dipplin, Hydrapple_ex)
MEGANIUM_LINE = (Chikorita, Bayleef, Meganium)
GRASS_MONS = (Applin, Dipplin, Hydrapple_ex, Chikorita, Bayleef, Meganium,
              Ogerpon_ex, Celebi)  # energyType=GRASS（むしとりセット/ときをめぐる対象）

UNNECESSARY = -10000000

battle_stats: defaultdict = defaultdict(int)

_DEBUG_PATH = os.environ.get("PTCG_RULE_DEBUG")

# ---------------------------------------------------------------------------
# 新要素スイッチ（規約 HR7: 候補は既定OFFで1個ずつ8,100戦判定。v4と同じ機構）
#   PTCG_ABL_ENABLE="X"  … 候補Xを有効化（未実装キーは SystemExit）
#   PTCG_ABL_DISABLE="X" … 採用済みXを無効化（LOO測定用）
# 要素の定義（実装され次第追記）:
#   A: ex完封壁（イワパレス345等）対応。診断実測: 対bc_mega_kangaskhanで
#      イワパレスにまんようしぐれが hp290→290 のダメージ0のまま毎ターン空振り
#      して敗北。exアタッカーの攻撃が通らない相手には打点0として評価し、
#      非exルート（ソーラービーム/つきとばす）と呼び出し迂回を優先する。
#   B: 主砲昇格。診断実測: 場に草エネ26個（みつあめ810点圏）でもオーガポンが
#      バトル場に居座り、まんようしぐれ（打点半分以下）を連打していた。
#      ベンチの準備済みカミツオロチexのみつあめ期待打点が現アタッカーの
#      期待打点+60を超えるなら、active_ready でも交代して主砲を前に出す。
#   C: エネ分散。敗戦統計（対ionos/lucario 30戦）: 敗戦時の終局自エネ2〜4個
#      vs 勝利時12〜18個。積んだアタッカーごと毎ターン刈られてエネが枯れる。
#      みつあめストームは場全体参照なので、付け先を「コスト充足優先＋
#      過積載回避（積むほど減点）」に変え、1体併殺あたりのエネ損失を最小化する。
#   E: 進化元の温存出し。敗戦統計（対dragapult 30戦）: 敗戦の半数でメガニウムが
#      一度も成立しない（進化前HP40-70がベンチ狙撃で消える）。2ターン目以降の
#      ライン進化元は「その番に進化まで持っていける（森＋進化先あり）」か
#      「場の頭数が枯れている」ときだけベンチに出し、滞留時間を最小化する。
#   S: 後攻選択。現行は先攻固定（ドラパルト要素G+1.40ptに倣った初期値）。
#      このデッキは後攻T1に セレビィ「ときをめぐる」（森+パーツ3枚サーチ）が
#      撃てるため、後攻の価値が上回る可能性を測る。
#   F: キチキギス温存。ルーブリックR9実測: 早出し率67%（目標≤10%）。
#      PLAYゲートが card_score>0 のため pre_ko でない番の常時40点でも展開されていた。
#      pre_ko の番（さかてにとる即発動）以外はベンチに出さない。
#   G: ハイパーボール積極化。現行ゲート negative_hand_count>=2 は発火が稀で、
#      サーチ不足→ライン不成立（対dragapult敗戦の半数でメガニウム不成立）に寄与。
#      山に高価値ターゲット（不足ラインパーツ等 hand_score>=20000）が居れば使う。
#   H: 回復優先。ルーブリックR2実測58%: 手札の草エネが少ない番は みどりのまい
#      (47000)が先に弾を使い切り、じゅくせいチャージ(43000)が不発になる。
#      自分の場に被弾個体がいる番は じゅくせいチャージを48000に引き上げ、
#      「毎ターン30回復でワンパン合算ラインを外し続ける」（対ボム系の定石）を実装。
# --- ユーザーのリプレイ目視レビュー由来（2026-07-31）---
#   I: チコリータ1体制限。おいしげるは重複しないためメガニウムラインは場に1本
#      まで。2体目のチコリータはベンチ圧迫＋進化前狩りの的にしかならない。
#   J: 活力の森の温存。同一ターンに進化へ繋がらない番は置かない（相手ターンに
#      上書きされて1枚損するだけ）。相手スタジアム剥がし目的の設置も廃止。
#   K: セレビィのエネ優先。序盤(自分の番2まで)にセレビィがバトル場のときは
#      最優先で草エネを付け「ときをめぐる」で手札を潤す。それ以外の場面では
#      セレビィにエネを付けない（付け先の最後の選択肢へ降格）。
#   L: キチキギス/ニャースの温存とベンチ猶予。キチキギスexは味方きぜつの返し
#      にのみ出す（=要素Fの再測。単独では-1.12ptだったがI/J/Kと文脈が変わる）。
#      ベンチ最終枠(4体目以降)は3体目以降のオーガポン等の低価値展開で埋めず、
#      キチキギス/ニャースを出す猶予として温存する。
# ---------------------------------------------------------------------------
_NEW_ELEMS: tuple = ("A", "B", "C", "E", "S", "F", "G", "H", "I", "J", "K", "L")
# 採用確定（判定台帳: docs/Hydrappleルールベース要件.md §6）:
#   B: 主砲昇格       2026-07-30 単発+3.69pt p<1e-4 / 複製+2.07pt p=0.0074
#   C: エネ分散(B前提) 2026-07-31 単発+3.02pt p<1e-4 / 複製+2.92pt p<1e-4
#   G: ボール積極化    2026-07-31 単発+2.01pt p=0.003 / 複製+1.69pt p=0.013
#   I/J/K/L: ユーザーのリプレイ目視レビュー4点（2026-07-31）。
#     一括で 単発+1.78pt p=0.0089 / 複製+1.40pt p=0.04（対BCG基準）。
#     内訳: K(セレビィエネ優先)単独でも複製込み有意(+1.49/+1.43)。
#     I(チコリータ1体)±0.00・L(温存+ベンチ猶予)+0.07は勝率中立で方針再現向上。
#     J(森温存)は単独-1.10(n.s.)だがパッケージ内で吸収。
_ADOPTED: tuple = ("B", "C", "G", "I", "J", "K", "L")

# exポケモンのワザダメージを受けない壁（v4の no_damage_dex と同源）
# 345=イワパレス(Crustle, 診断で0ダメ実測) / 158=Drednaw / 207=Milotic ex / 330=Sylveon
EX_IMMUNE_IDS = (345, 158, 207, 330)
EX_ATTACKERS = (150, 96, 140, 1071)  # うちのexアタッカー


def _new_resolve() -> set:
    dis = {t.strip().upper()
           for t in os.environ.get("PTCG_ABL_DISABLE", "").replace(";", ",").split(",")
           if t.strip()}
    on = {e for e in _ADOPTED if e not in dis and "ALL" not in dis}
    raw = os.environ.get("PTCG_ABL_ENABLE", "").strip()
    if raw:
        keep = {t.strip().upper() for t in raw.replace(";", ",").split(",") if t.strip()}
        if "ALL" in keep:
            on |= set(_NEW_ELEMS)
        else:
            unknown = keep - set(_NEW_ELEMS)
            if unknown:
                raise SystemExit(
                    f"[ablation] PTCG_ABL_ENABLE に未実装の要素: {sorted(unknown)}"
                    f" / 実装済み: {list(_NEW_ELEMS)}")
            on |= {e for e in _NEW_ELEMS if e in keep}
    return on - dis


_NEW_ON = _new_resolve()
if _NEW_ON:
    sys.stderr.write("[ablation] 新要素ON: %s\n" % ",".join(sorted(_NEW_ON)))


def _o(key: str) -> bool:
    return key in _NEW_ON


# ---------------------------------------------------------------------------
# グローバル状態（state.turn == 0 で自己リセット）
# ---------------------------------------------------------------------------
class AttackPlan:
    attack: int = 0      # 攻撃/呼び出し対象（0=相手バトル場, 1..=ベンチ index+1）
    counter: list[int] = []


can_switch = False
can_attack = False
can_main_attack = False       # みつあめストームが撃てる
use_support = 0
bench_attacker = False        # ベンチに攻撃準備済みのカミツオロチex/オーガポンex
pre_turn_log: list[Log] = []
current_turn_log: list[Log] = []

prize: list[int] = []
card_counts: defaultdict = defaultdict(int)
serial_set: set[int] = set()
plan_a = AttackPlan()


def prize_count(pokemon: Pokemon, is_attack_damage: bool) -> int:
    """KO時に取れるサイド枚数（修飾カード込み）。"""
    data = card_table[pokemon.id]
    count = 3 if data.megaEx else 2 if data.ex else 1
    if is_attack_damage:
        for card in pokemon.energyCards:
            if card.id == 12:  # Legacy Energy
                count -= 1
        for card in pokemon.tools:
            if card.id == 1172 and "Lillie" in data.name:  # Lillie's Pearl
                count -= 1
    return max(0, count)


def pokemon_score(pokemon: Pokemon, is_attack_damage: bool) -> int:
    """相手ポケモンを狙う価値のヒューリスティック評価。"""
    data = card_table[pokemon.id]
    score = prize_count(pokemon, is_attack_damage) * 1000
    score += len(pokemon.energies) * 150
    score += len(pokemon.tools) * 100
    if data.stage2:
        score += 250
    elif data.stage1:
        score += 130
    id = pokemon.id
    # システム系（倒してもテンポが出ない相手）は減点
    # Noctowl, Fan Rotom, Archaludon ex, Meowth ex
    if id == 173 or id == 174 or id == 190 or id == 1071:
        score -= 200
    score += pokemon.hp
    return score


def dmg_counters(pokemon: Pokemon) -> int:
    return max(0, (pokemon.maxHp - pokemon.hp) // 10)


def add_card_count(card, my_index: int):
    if card == None:
        return
    if isinstance(card, Pokemon) or card.playerIndex == my_index:
        if card.serial not in serial_set:
            card_counts[card.id] -= 1
            serial_set.add(card.serial)
    if isinstance(card, Pokemon):
        for c in card.energyCards:
            add_card_count(c, my_index)
        for c in card.tools:
            add_card_count(c, my_index)
        for c in card.preEvolution:
            add_card_count(c, my_index)


def set_card_counts(obs: Observation, my_index: int):
    card_counts.clear()
    serial_set.clear()
    for id in my_deck:
        card_counts[id] += 1

    state = obs.current
    my_state = state.players[my_index]
    for card in my_state.hand:
        add_card_count(card, my_index)
    for card in my_state.discard:
        add_card_count(card, my_index)
    for card in my_state.bench:
        add_card_count(card, my_index)
    for card in my_state.active:
        add_card_count(card, my_index)
    for card in state.stadium:
        add_card_count(card, my_index)
    if state.looking != None:
        for card in state.looking:
            add_card_count(card, my_index)
    add_card_count(obs.select.effect, my_index)


def get_card(obs: Observation, area: AreaType, index: int, player_index: int):
    ps = obs.current.players[player_index]
    match area:
        case AreaType.DECK:
            return obs.select.deck[index]
        case AreaType.HAND:
            return ps.hand[index]
        case AreaType.DISCARD:
            return ps.discard[index]
        case AreaType.ACTIVE:
            return ps.active[index]
        case AreaType.BENCH:
            return ps.bench[index]
        case AreaType.PRIZE:
            return ps.prize[index]
        case AreaType.STADIUM:
            return obs.current.stadium[index]
        case AreaType.LOOKING:
            return obs.current.looking[index]
        case _:
            return None


def _debug_dump(obs: Observation, scores: list, output: list[int]) -> None:
    if not _DEBUG_PATH:
        return
    try:
        select = obs.select
        effect_id = 0 if select.effect is None else select.effect.id
        interesting = effect_id in (Hydrapple_ex, Ogerpon_ex, Meowth_ex,
                                    Bug_Catching_Set, Dawn, Lana_Aid, Prime_Catcher)
        ctx = int(select.context)
        if ctx in (int(SelectContext.EFFECT_TARGET), int(SelectContext.DAMAGE),
                   int(SelectContext.ATTACH_FROM), int(SelectContext.ATTACH_TO)):
            interesting = True
        if not interesting:
            return
        opts = []
        for o in select.option:
            d = {"t": int(o.type)}
            for k in ("area", "index", "playerIndex", "number", "attackId"):
                v = getattr(o, k, None)
                if v is not None:
                    d[k] = int(v)
            if o.type == OptionType.CARD:
                c = get_card(obs, o.area, o.index, o.playerIndex)
                if c is not None:
                    d["cardId"] = int(c.id)
                    if isinstance(c, Pokemon):
                        d["hp"] = int(c.hp)
            opts.append(d)
        rec = {"turn": int(obs.current.turn), "ctx": ctx, "effect": effect_id,
               "min": int(select.minCount), "max": int(select.maxCount),
               "opts": opts, "scores": [int(s) for s in scores], "chosen": list(output)}
        with open(_DEBUG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


def agent(obs_dict: dict) -> list[int]:
    """メインのエージェント関数。

    戻り値は obs.select.option のインデックス列
    （minCount〜maxCount 個・重複なし・各要素 0 <= i < len(option)）。
    """
    obs = to_observation_class(obs_dict)
    if obs.select == None:
        return my_deck

    global pre_turn_log
    global current_turn_log

    state = obs.current
    select = obs.select
    context = select.context
    my_index = state.yourIndex
    my_state = state.players[my_index]
    op_state = state.players[1 - my_index]

    if state.turn == 0:
        prize.clear()
        pre_turn_log.clear()
        current_turn_log.clear()
    else:
        for log in obs.logs:
            current_turn_log.append(log)
            if log.type == LogType.TURN_END:
                pre_turn_log = current_turn_log
                current_turn_log = []

    pre_ko = False
    no_item = False
    for log in pre_turn_log:
        if log.type == LogType.ATTACK:
            if log.attackId == 323:  # むずむずかふん（グッズロック）
                no_item = True
        elif log.type == LogType.MOVE_CARD:
            if (log.playerIndex == my_index
                and (log.fromArea == AreaType.BENCH or log.fromArea == AreaType.ACTIVE)
                and log.toArea == AreaType.DISCARD):
                pre_ko = True

    # ---- 山札/サイドの内容推定（v4と同じ差分方式） ----
    if select.deck != None:
        set_card_counts(obs, my_index)
        for card in select.deck:
            card_counts[card.id] -= 1
        prize.clear()
        for id in card_counts:
            for _ in range(card_counts[id]):
                prize.append(id)

    set_card_counts(obs, my_index)
    for id in prize:
        card_counts[id] -= 1
    deck_counts = card_counts

    prize_diff = len(my_state.prize) - len(op_state.prize)

    # ---- 盤面の把握 ----
    global bench_attacker

    field_counts = defaultdict(int)
    hand_counts = defaultdict(int)
    discard_counts = defaultdict(int)

    own_mons = [(p, True) for p in my_state.active if p != None]
    own_mons += [(p, False) for p in my_state.bench]
    opp_mons = [(p, True) for p in op_state.active if p != None]
    opp_mons += [(p, False) for p in op_state.bench]

    active_id = 0
    for card in my_state.active:
        if card == None:
            continue
        active_id = card.id
    for p, _ in own_mons:
        field_counts[p.id] += 1
    for card in my_state.discard:
        discard_counts[card.id] += 1

    # 進化可能性（appearThisTurn でも活力の森下なら進化できるので分けて数える）
    stadium_id = 0
    for card in state.stadium:
        stadium_id = card.id
    forest_up = (stadium_id == Vitality_Forest)

    def can_evolve_now(base_id: int) -> bool:
        """base_id が今すぐ進化できる個体を場に持つか（活力の森込み）。"""
        for p, _ in own_mons:
            if p.id != base_id:
                continue
            if not p.appearThisTurn:
                return True
            if forest_up and card_table[p.id].energyType == 1:  # GRASS
                return True
        return False

    # 「手札に進化先 + 場に進化元」の成立数
    hand_ids = [c.id for c in my_state.hand]
    hand_n = len(hand_ids)
    hand_grass = sum(1 for i in hand_ids if i == Basic_Grass)

    # メガニウム（おいしげる）と打点計算
    # 【エンジン実測】おいしげるは energies 配列自体を倍化表現する
    # （基本草1枚→GRASSエントリ2個）。len(energies) がコスト充足・打点・
    # にげる全てに使える正の値。energyCards は実カード枚数のまま。
    meganium_up = field_counts[Meganium] >= 1
    grass_mult = 2 if meganium_up else 1

    def grass_entries(p) -> int:
        """energies中のGRASSエントリ数（おいしげる倍化込み=みつあめの打点単位）。"""
        if not isinstance(p, Pokemon):
            return 0
        n = 0
        for e in p.energies:
            try:
                if int(e) == 1:  # EnergyType.GRASS
                    n += 1
            except (TypeError, ValueError):
                pass
        return n

    def provided_count(p) -> int:
        """供給エネ個数（倍化込み）。無色コスト充足に使う。"""
        if not isinstance(p, Pokemon):
            return 0
        return len(p.energies)

    grass_provided = sum(grass_entries(p) for p, _ in own_mons)
    syrup_damage = 30 + 30 * grass_provided

    def opp_energy_count(p: Pokemon) -> int:
        return len(p.energies)

    # 攻撃準備状態
    def hydrapple_ready(p) -> bool:
        return (isinstance(p, Pokemon) and p.id == Hydrapple_ex
                and provided_count(p) >= 2)

    def ogerpon_ready(p) -> bool:
        # まんようしぐれ=草草草（おいしげる下は基本草2枚で充足）
        return (isinstance(p, Pokemon) and p.id == Ogerpon_ex
                and grass_entries(p) >= 3)

    bench_attacker = any((hydrapple_ready(p) or ogerpon_ready(p))
                         for p in my_state.bench)
    active_ready = any(hydrapple_ready(p) or ogerpon_ready(p)
                       for p in my_state.active if p != None)

    my_turn_no = (state.turn + 1) // 2

    # 相手の弱点（草弱点なら実効打点2倍）・ex完封壁（要素A）
    def effective_damage(base: int, target: Pokemon, attacker_is_ex: bool = True) -> int:
        if base <= 0:
            return 0
        if _o("A") and attacker_is_ex and target.id in EX_IMMUNE_IDS:
            return 0
        data = card_table[target.id]
        if data.weakness == 1:  # GRASS 弱点
            return base * 2
        return base

    opp_active_mon = op_state.active[0] if (op_state.active and op_state.active[0] != None) else None
    opp_active_immune = (_o("A") and opp_active_mon != None
                         and opp_active_mon.id in EX_IMMUNE_IDS)

    # ---- 攻撃計画 ----
    global can_switch, can_attack, can_main_attack

    def main_option_proc():
        """攻撃対象・ボス/プライムキャッチャー呼び出し対象の計画。

        みつあめストームはバトル場にしか届かないため、
        plan_a.attack = KOできる相手（0=バトル場, i+1=ベンチi）を立て、
        ベンチ対象なら呼び出し札の使用価値を引き上げる。
        """
        global can_switch, can_attack, can_main_attack
        can_switch = False
        can_attack = False
        can_main_attack = False
        for o in select.option:
            if o.type == OptionType.RETREAT:
                can_switch = True
            elif o.type == OptionType.ATTACK:
                can_attack = True
                if o.attackId == ATK_SYRUP_STORM:
                    can_main_attack = True

        plan_a.attack = -1
        best = 0
        cards = [op_state.active[0]] if op_state.active and op_state.active[0] != None else []
        cards += list(op_state.bench)
        if not cards:
            return
        remain_prize = len(my_state.prize)
        for i, p in enumerate(cards):
            dmg = effective_damage(syrup_damage, p) if can_main_attack else 0
            if dmg <= 0:
                continue
            if p.hp <= dmg:
                score = 10000 + pokemon_score(p, True)
                if remain_prize <= prize_count(p, True):
                    score = 50000  # 取り切り
            else:
                score = int(pokemon_score(p, True) * min(1.0, dmg / max(1, p.hp))) - 500
            if score > best:
                best = score
                plan_a.attack = i

    # ---- 手札スコア（サーチ選択・捨て札選択の共通評価） ----
    can_ev_applin = can_evolve_now(Applin)
    can_ev_dipplin = can_evolve_now(Dipplin)
    can_ev_chikorita = can_evolve_now(Chikorita)
    can_ev_bayleef = can_evolve_now(Bayleef)

    hydrapple_targets = field_counts[Hydrapple_ex]
    line_basics = field_counts[Applin] + field_counts[Dipplin] + field_counts[Hydrapple_ex]
    meg_basics = field_counts[Chikorita] + field_counts[Bayleef] + field_counts[Meganium]

    support_count = 0
    no_draw = (my_state.deckCount <= 8)

    def hand_score(id: int, ignore_count: bool):
        score = 0
        if id == Applin:
            # カミツオロチexライン: 2ライン目まで展開したい（主砲2枚・中継2枚）
            if line_basics >= 2:
                score = 800
            else:
                score = 18000
        elif id == Dipplin:
            # 「場or手札にカジッチュ」があれば森ターンの連続進化パーツとして先読み確保
            if hydrapple_targets == 0 and (can_ev_applin
                    or field_counts[Applin] + hand_counts[Applin] >= 1):
                score = 21000
            elif can_ev_applin:
                score = 12000
            else:
                score = 3000
        elif id == Hydrapple_ex:
            if hydrapple_targets >= 2:
                score = UNNECESSARY
            elif can_ev_dipplin:
                score = 33000
            elif field_counts[Dipplin] + hand_counts[Dipplin] >= 1:
                score = 30000  # 森ターンの連続進化で即着地できる
            else:
                score = 4000
        elif id == Chikorita:
            if _o("I"):
                # メガニウムライン1本制限（おいしげる非重複・ユーザーレビュー）
                if meganium_up or meg_basics >= 1:
                    score = 500
                else:
                    score = 17000
            elif meg_basics >= 2 or meganium_up:
                score = 600
            else:
                score = 17000
        elif id == Bayleef:
            if meganium_up:
                score = 1500
            elif can_ev_chikorita or field_counts[Chikorita] + hand_counts[Chikorita] >= 1:
                score = 20000
            else:
                score = 2500
        elif id == Meganium:
            if meganium_up:
                score = 1200  # 2体目: おいしげるは重複しないが壁/ソーラービーム
            elif can_ev_bayleef:
                score = 34000  # おいしげる成立は打点の生命線
            elif (field_counts[Bayleef] + hand_counts[Bayleef]
                  + field_counts[Chikorita] + hand_counts[Chikorita] >= 1):
                score = 31000  # 森ターンの連続進化で即着地できる
            else:
                score = 5000
        elif id == Ogerpon_ex:
            # みどりのまい機体: 2体まで積極確保、3体目は状況次第
            if field_counts[Ogerpon_ex] == 0:
                score = 22000
            elif field_counts[Ogerpon_ex] == 1:
                score = 16000
            elif field_counts[Ogerpon_ex] == 2:
                score = 2000
            else:
                score = 100
        elif id == Celebi:
            # 初動サーチ要員。序盤のみ価値
            if field_counts[Celebi] == 0 and my_turn_no <= 2:
                score = 15000
            else:
                score = 50
        elif id == Fezandipiti_ex:
            if pre_ko:
                score = 50000
            elif prize_diff <= -2:
                score = 5
            elif len(op_state.prize) == 1:
                score = UNNECESSARY
            else:
                score = 40
        elif id == Meowth_ex:
            if support_count > hand_counts[Boss_Orders]:
                score = 5
            elif state.supporterPlayed:
                score = 40
            else:
                score = 30000
        elif id == Basic_Grass:
            # エネは常に価値がある（場の草エネ数=打点）。加速の弾が切れている時ほど高評価
            if hand_grass == 0:
                score = 14000
            elif hand_grass <= 2:
                score = 9000
            else:
                score = 4000
        elif id == Bug_Catching_Set:
            score = 100  # PLAY側で評価。手札保持価値は低め
        elif id == Ultra_Ball:
            score = 70
        elif id == Terastal_Orb:
            if field_counts[Ogerpon_ex] >= 2 or deck_counts[Ogerpon_ex] == 0:
                score = 10
            else:
                score = 90
        elif id == Poke_Pad:
            score = 80
        elif id == Night_Stretcher:
            best = 0
            for i in discard_counts:
                if discard_counts[i] >= 1:
                    ct = card_table[i].cardType
                    if ct == CardType.POKEMON or ct == CardType.BASIC_ENERGY:
                        best = max(best, hand_score(i, ignore_count))
            score = min(best, 20000) // 200
        elif id == Prime_Catcher:
            score = 120
        elif id == Poke_Gear:
            score = 60
        elif id == Boss_Orders:
            if plan_a.attack > 0:
                score = 60000
            else:
                score = 400
        elif id == Lillie_Determination:
            if not ignore_count or support_count == 0:
                score = 45000
        elif id == Judge:
            if not ignore_count or support_count == 0:
                if prize_diff >= 2:
                    score = 20000
                else:
                    score = 3000
        elif id == Dawn:
            # ヒカリ: たね/1進化/2進化を1枚ずつ = 欠けた進化ラインの一括補充
            if not ignore_count or support_count == 0:
                missing_line = ((deck_counts[Meganium] >= 1 and not meganium_up
                                 and field_counts[Bayleef] + hand_counts[Bayleef] == 0)
                                or (deck_counts[Hydrapple_ex] >= 1 and hydrapple_targets == 0
                                    and field_counts[Dipplin] + hand_counts[Dipplin] == 0))
                if missing_line:
                    score = 46000
                else:
                    score = 300
        elif id == Lana_Aid:
            if not ignore_count or support_count == 0:
                targets = 0
                for i in discard_counts:
                    if discard_counts[i] >= 1:
                        ct = card_table[i].cardType
                        if ct == CardType.BASIC_ENERGY:
                            targets += discard_counts[i]
                        elif ct == CardType.POKEMON and not card_table[i].ex:
                            targets += discard_counts[i]
                if targets >= 3 and my_turn_no >= 4:
                    score = 21000
                else:
                    score = 200
        elif id == Vitality_Forest:
            # ときをめぐる/サーチでの確保価値。場に無く手札にも無ければ生命線
            if not forest_up and hand_counts[Vitality_Forest] == 0:
                score = 25000
            else:
                score = 150

        if not ignore_count and hand_counts[id] > 0:
            if id == Basic_Grass:
                score -= 200  # 2枚目以降のエネはわずかに減点（サーチ枠を空ける）
            else:
                score -= 100000
        return score

    # ---- エネルギー装着先スコア ----
    def attach_score(attach_id: int, pokemon: Pokemon, active: bool) -> int:
        """基本草の付け先（手貼り/じゅくせいチャージ共通）。

        方針: 場の草エネ総数=打点なので「毎ターン必ずどこかへ貼る」。
        付け先は 主砲(カミツオロチex) > オーガポンex > メガニウム >
        カミッチュ(進化先が主砲) > その他。倒されそうな個体・セレビィには貼らない。
        """
        if card_table[attach_id].cardType == CardType.TOOL:
            return 60000 + (1000 if active else 0)
        pid = pokemon.id
        pv = provided_count(pokemon)
        if _o("C"):
            # 要素C: コスト充足優先＋過積載回避。
            # 攻撃コスト（みつあめ2/まんよう草3/ソーラービーム4）を満たすまでは
            # 最優先で埋め、充足後は「積むほど減点」で場全体へ分散する。
            # 全スコアをリーリエ(10500)より上に保ち「貼ってから撃つ」順序は維持。
            need = {Hydrapple_ex: 2, Ogerpon_ex: 3, Meganium: 4, Dipplin: 1}.get(pid)
            if pid == Celebi:
                if _o("K"):
                    # 序盤バトル場のセレビィには最優先で付け「ときをめぐる」を撃つ。
                    # それ以外では付けない（ユーザーレビュー）
                    if active and my_turn_no <= 2 and pv == 0:
                        return 35000
                    return 11000
                return 11200 if (my_turn_no <= 1 and pv == 0) else 11050
            if need is not None and pv < need:
                score = 33000 if pid == Hydrapple_ex else 30000 if pid == Ogerpon_ex else 24000
                if opp_active_immune and pid == Meganium:
                    score = 31000
                return score
            # コスト充足済み or コスト不要: 分散バンク（少ないほど高評価）
            score = 14000 - min(pv, 5) * 600
            if pid == Ogerpon_ex:
                score += 400   # tera=ベンチ被弾なしのバンク
            elif pid == Hydrapple_ex and active:
                score -= 800   # バトル場の主砲への過積載は最も危険
            elif pid in (Applin, Chikorita):
                score -= 1500  # 低HPたねは狙撃で消えやすい
            return max(score, 11100)
        if pid == Hydrapple_ex:
            score = 30000
            if pv < 2:
                score += 3000  # みつあめストーム起動を最優先
        elif pid == Ogerpon_ex:
            score = 26000
            if grass_entries(pokemon) < 3:
                score += 1000  # まんようしぐれ圏へ
        elif pid == Meganium:
            # 完封壁対面では非exのソーラービーム(草草無無140)が唯一級の打点
            if opp_active_immune and pv < 4:
                score = 28000
            else:
                score = 20000  # ソーラービーム140の予備砲
        elif pid == Dipplin:
            score = 18000  # 進化すれば主砲のエネになる
        elif pid == Applin:
            score = 12000
        elif pid == Bayleef:
            # 完封壁対面では非exのつきとばす(草無50+強制入替)で壁をどかす
            if opp_active_immune and pv < 2:
                score = 27000
            else:
                score = 11000
        elif pid == Chikorita:
            score = 11000
        elif pid == Meowth_ex or pid == Fezandipiti_ex:
            # 無色ワザ持ち。縛られ時の脱出/クルーエルアロー用は控えめに許可
            score = 8000
        elif pid == Celebi:
            if _o("K") and active and my_turn_no <= 2 and pv == 0:
                score = 25000
            else:
                score = 4000 if my_turn_no <= 1 and pv == 0 else 1000
        else:
            score = 2000
        return score

    # ---- 特性スコア ----
    def ability_score(card_id: int) -> int:
        if card_id == Ogerpon_ex:
            # みどりのまい: ドローが付くので毎ターン全機使う。手貼り判断より先。
            # ドローは強制のためLO安全弁（山残3以下は使わない）
            if my_state.deckCount <= 3:
                return -1
            return 47000 if hand_grass >= 1 else -1
        if card_id == Hydrapple_ex:
            # じゅくせいチャージ: 毎ターン使う（エネ加速+回復30・ドロー無し=LO無関係）
            if hand_grass < 1:
                return -1
            if _o("H") and any(dmg_counters(p) >= 1 for p, _ in own_mons):
                return 48000  # 被弾個体がいる番は みどりのまい(47000)より先に回復
            return 43000
        if card_id == Fezandipiti_ex:
            if my_state.deckCount <= 3:
                return -1
            return 49000 if pre_ko else -1
        if card_id == Meowth_ex:
            return 42000  # おくのてキャッチ（出た時のみ提示される想定）
        if no_draw:
            return -1
        return 20000

    global use_support
    if context == SelectContext.MAIN:
        main_option_proc()
        use_support = 0
        if not state.supporterPlayed:
            support_score = 0
            for o in select.option:
                if o.type == OptionType.PLAY:
                    card = get_card(obs, AreaType.HAND, o.index, state.yourIndex)
                    if card_table[card.id].cardType == CardType.SUPPORTER:
                        score = hand_score(card.id, True)
                        if support_score < score:
                            support_score = score
                            use_support = card.id

    hand_scores = []
    negative_hand_count = 0
    for card in my_state.hand:
        score = hand_score(card.id, False)
        hand_scores.append(score)
        if score < 0:
            negative_hand_count += 1
        hand_counts[card.id] += 1
        if card_table[card.id].cardType == CardType.SUPPORTER and card.id != Boss_Orders:
            support_count += 1

    effect_card_id = 0 if select.effect == None else select.effect.id
    context_card_id = 0 if select.contextCard == None else select.contextCard.id

    # ---- スタジアム設置スコア ----
    # 活力の森: 「出した番の進化」を解禁してから進化させる順序が肝。
    # 場に無く、今ターン進化させたい草がいる（or 手札に進化ラインがある）なら
    # たね出し(50000台)より先に張る。
    fresh_evolvable = False
    for p, _ in own_mons:
        if p.appearThisTurn and card_table[p.id].energyType == 1:
            nid = {Applin: Dipplin, Dipplin: Hydrapple_ex,
                   Chikorita: Bayleef, Bayleef: Meganium}.get(p.id)
            if nid and (hand_counts[nid] >= 1):
                fresh_evolvable = True
    hand_has_chain = ((hand_counts[Applin] >= 1 and hand_counts[Dipplin] >= 1)
                      or (hand_counts[Chikorita] >= 1 and hand_counts[Bayleef] >= 1)
                      or (hand_counts[Dipplin] >= 1 and hand_counts[Hydrapple_ex] >= 1)
                      or (hand_counts[Bayleef] >= 1 and hand_counts[Meganium] >= 1))
    # 要素J用の厳密判定: 「この番、森を張れば実際に進化まで繋がるか」
    #   a) 出したばかりの草の進化先が手札にある（fresh_evolvable）
    #   b) 手札に「たね+その進化先」のペアがあり、ベンチに置く枠もある
    #      （ベイリーフ+メガニウム等の中間ペアは進化元が場に居なければ繋がらないので数えない）
    chain_strict = (fresh_evolvable
                    or (len(my_state.bench) < 5
                        and ((hand_counts[Applin] >= 1 and hand_counts[Dipplin] >= 1)
                             or (hand_counts[Chikorita] >= 1 and hand_counts[Bayleef] >= 1
                                 and not (_o("I") and (meganium_up or meg_basics >= 1))))))
    if forest_up:
        forest_play_score = -1
    elif chain_strict if _o("J") else (fresh_evolvable or hand_has_chain):
        forest_play_score = 56000  # たね出しより先に張って同一ターン進化を通す
    elif _o("J"):
        # 進化に繋がらない番は温存（相手に上書きされて1枚損するだけ=ユーザーレビュー）
        forest_play_score = -1
    elif stadium_id != 0:
        forest_play_score = 41000  # 相手スタジアム剥がし
    elif deck_counts[Vitality_Forest] + hand_counts[Vitality_Forest] >= 2:
        forest_play_score = 6000   # replace可能なら軽く置く
    else:
        forest_play_score = 2000

    scores = []
    _setup_dup = defaultdict(int)  # 要素I: 初期ベンチの同名重複制御
    for o in select.option:
        score = 0
        if o.type == OptionType.NUMBER:
            score = o.number
        elif o.type == OptionType.YES:
            if context == SelectContext.IS_FIRST:
                # 既定=先攻（ドラパルト要素Gの実測+1.40ptに倣う）。
                # 要素S: 後攻を選ぶ（後攻T1の ときをめぐる 価値を測る）
                score = -1 if _o("S") else 1
            else:
                score = 1
        elif o.type == OptionType.CARD:
            card = get_card(obs, o.area, o.index, o.playerIndex)
            if card != None:
                energy_count = 0
                hp = 0
                if isinstance(card, Pokemon):
                    energy_count = len(card.energies)
                    hp = card.hp
                if (context == SelectContext.SWITCH
                        or context == SelectContext.TO_ACTIVE
                        or context == SelectContext.SETUP_ACTIVE_POKEMON):
                    if o.playerIndex == my_index:
                        if context == SelectContext.SETUP_ACTIVE_POKEMON:
                            # 初手バトル場: 非ex優先（序盤の1枚献上プラン）。
                            # セレビィ（T1ときをめぐる・逃1）> チコリータ > カジッチュ
                            if card.id == Celebi:
                                score += 30000
                            elif card.id == Chikorita:
                                score += 14000
                            elif card.id == Applin:
                                score += 9000
                            elif card.id == Ogerpon_ex:
                                score += 8000   # exは2枚献上リスク・エンジン喪失
                            elif card.id == Meowth_ex or card.id == Fezandipiti_ex:
                                score += 2000
                            else:
                                score += 5000
                        else:
                            # 交代/きぜつ後: 準備済みアタッカー最優先
                            # （相手バトル場が完封壁ならexは打点0なので降格）
                            if hydrapple_ready(card):
                                score += 7000 if opp_active_immune else 50000
                            elif ogerpon_ready(card):
                                score += 6000 if opp_active_immune else 40000
                            elif card.id == Hydrapple_ex:
                                score += 20000
                            elif card.id == Ogerpon_ex:
                                score += 15000
                            elif card.id == Celebi and my_turn_no <= 2:
                                score += 12000
                            elif card.id == Meganium:
                                # 完封壁が前なら非exのソーラービーム(140)要員として前へ
                                if opp_active_immune and provided_count(card) >= 4:
                                    score += 18000
                                else:
                                    score -= 8000   # おいしげるはベンチで守る
                            elif card.id == Bayleef:
                                if opp_active_immune and provided_count(card) >= 2:
                                    score += 9500   # 非exのつきとばすで壁をどかす
                                else:
                                    score += 6000   # つきとばす繋ぎ
                            else:
                                score += 1000
                            score -= card_table[card.id].retreatCost * 500
                    else:
                        # 相手側（ボス/プライムキャッチャーの対象）
                        if plan_a.attack == o.index + 1:
                            score += 100000
                        else:
                            score += pokemon_score(card, False) // 10
                    score += energy_count * 800
                    score += hp
                elif context == SelectContext.SETUP_BENCH_POKEMON:
                    # 初期ベンチ: 進化元とセレビィ/オーガポンを展開。
                    # ニャースex(おくのてキャッチが消える)/キチキギスexは出さない
                    if card.id in (Applin, Chikorita, Celebi, Ogerpon_ex):
                        score = 1000 + hand_score(card.id, True) // 10
                        if _o("I") and card.id == Chikorita:
                            _setup_dup[Chikorita] += 1
                            # 場（初手バトル場含む）+この選択で1体まで
                            if _setup_dup[Chikorita] >= 2 or field_counts[Chikorita] >= 1:
                                score = -1
                    else:
                        score = -1
                elif context == SelectContext.TO_BENCH or context == SelectContext.TO_HAND:
                    score = hand_score(card.id, False)
                    hand_counts[card.id] += 1
                elif context == SelectContext.ATTACH_TO:
                    # 「どのカードを付けるか」の選択（選択肢=手札側のカード。
                    # v4のアカマツ実測と同じ向き）。うちの装着カードは基本草のみ
                    score = 100 if card.id == Basic_Grass else 10
                elif context == SelectContext.DISCARD:
                    hand_counts[card.id] -= 1
                    if card_table[card.id].cardType == CardType.SUPPORTER:
                        support_count -= 1
                    score = -hand_score(card.id, False)
                elif context == SelectContext.ATTACH_FROM:
                    score = attach_score(context_card_id if context_card_id else Basic_Grass,
                                         card, o.area == AreaType.ACTIVE)
                    # じゅくせいチャージ: ダメージを負った個体への回復シナジー
                    if (effect_card_id == Hydrapple_ex and isinstance(card, Pokemon)
                            and dmg_counters(card) >= 1):
                        score += 2500
                elif context in (SelectContext.DAMAGE, SelectContext.EFFECT_TARGET,
                                 SelectContext.DAMAGE_COUNTER,
                                 SelectContext.DAMAGE_COUNTER_ANY):
                    # クルーエルアロー等の対象: KOできる相手 > 高価値
                    if o.playerIndex != my_index and hp > 0:
                        if hp <= 100:
                            score = 100000 + pokemon_score(card, False)
                        else:
                            score = pokemon_score(card, False)
                    elif hp > 0:
                        score = 10  # 自分側が対象の効果（想定外）は最小限
        elif o.type == OptionType.ENERGY_CARD or o.type == OptionType.ENERGY:
            if o.playerIndex != state.yourIndex:
                if o.area == AreaType.BENCH:
                    score = 20
                else:
                    score = 10
                card = get_card(obs, o.area, o.index, o.playerIndex)
                if card != None and card_table[card.id].cardType == CardType.SPECIAL_ENERGY:
                    score += 1
            else:
                # 自分のエネ選択（にげる支払い等）: count最大を選ぶと
                # 捨てるカード枚数が最少（おいしげる下 count=2 が1個で2個分）
                score = 10 + int(getattr(o, "count", 1) or 1)
        elif o.type == OptionType.PLAY:
            card = get_card(obs, AreaType.HAND, o.index, my_index)
            card_score = hand_scores[o.index]
            if card.id == Applin or card.id == Chikorita:
                score = 51000 if card_score > 5000 else 2000
                if _o("I") and card.id == Chikorita and card_score <= 500:
                    score = -1  # 2体目のチコリータは出さない（PLAY経路の漏れ対策）
                if _o("E") and my_turn_no >= 2 and score > 5000:
                    # 進化まで持っていけない番は手札で温存（狙撃の的にしない）
                    next_id = Dipplin if card.id == Applin else Bayleef
                    can_chain = ((forest_up or hand_counts[Vitality_Forest] >= 1)
                                 and hand_counts[next_id] >= 1)
                    starving = (len(my_state.bench) <= 1 or len(own_mons) <= 2)
                    if not can_chain and not starving:
                        score = 800
            elif card.id == Celebi:
                score = 49000 if card_score > 5000 else -1
            elif card.id == Ogerpon_ex:
                if card_score > 5000:
                    score = 48000
                elif card_score >= 1000:
                    # 要素L: ベンチ最終枠は3体目以降のオーガポンで埋めず、
                    # キチキギス/ニャースを出す猶予として温存（ユーザーレビュー）
                    if _o("L") and len(my_state.bench) >= 4:
                        score = -1
                    else:
                        score = 3000
                else:
                    score = -1
            elif card.id == Fezandipiti_ex:
                if _o("F") or _o("L"):
                    # 味方きぜつの返し（さかてにとる即発動）だけベンチへ。
                    # 温存中は2枚献上リスクもベンチ枠消費も発生しない
                    score = 30000 if card_score >= 50000 else -1
                else:
                    score = 30000 if card_score > 0 else -1
            elif card.id == Meowth_ex:
                # おくのてキャッチ: サポート未使用の番に出して価値最大化
                if state.supporterPlayed:
                    score = -1
                elif support_count == 0:
                    score = 47000
                elif support_count == hand_counts[Boss_Orders] and plan_a.attack > 0:
                    score = 47000
                else:
                    score = -1
            elif card.id == Vitality_Forest:
                score = forest_play_score
            elif card.id == Boss_Orders:
                score = 35000 if card.id == use_support else -1
            elif card.id == Lillie_Determination:
                # 手貼り(ATTACH>=11000)・グッズ・展開を全て使い切ってから撃つ
                # （手札のエネ/進化パーツを山に戻さないための順序制約）
                score = 10500 if card.id == use_support else -1
            elif card.id == Judge:
                score = 10400 if card.id == use_support else -1
            elif card.id == Dawn or card.id == Lana_Aid:
                score = 35000 if card.id == use_support else -1
            elif no_item:
                score = -1
            elif no_draw and card.id in (Ultra_Ball, Bug_Catching_Set, Poke_Gear,
                                         Terastal_Orb, Poke_Pad):
                score = -1
            elif card.id == Bug_Catching_Set:
                # 山上7枚から草ポケ+基本草2枚: 序盤の最強展開札
                if deck_counts[Basic_Grass] + sum(deck_counts[i] for i in GRASS_MONS) > 0:
                    score = 46000
                else:
                    score = -1
            elif card.id == Ultra_Ball:
                if _o("G"):
                    # 山に高価値ターゲットが居るなら手札コスト2を払っても使う
                    best_t = 0
                    for tid in (Hydrapple_ex, Meganium, Dipplin, Bayleef,
                                Ogerpon_ex, Applin, Chikorita, Celebi,
                                Fezandipiti_ex, Meowth_ex):
                        if deck_counts[tid] >= 1:
                            best_t = max(best_t, hand_score(tid, True))
                    if best_t >= 20000 and hand_n >= 3:
                        score = 44000
                    elif negative_hand_count >= 2:
                        score = 44000
                    else:
                        score = -1
                elif negative_hand_count >= 2:
                    score = 44000
                else:
                    score = -1
            elif card.id == Terastal_Orb:
                if field_counts[Ogerpon_ex] < 2 and deck_counts[Ogerpon_ex] >= 1:
                    score = 43000
                else:
                    score = -1
            elif card.id == Poke_Pad:
                pad_best = max(hand_score(Applin, True), hand_score(Dipplin, True),
                               hand_score(Chikorita, True), hand_score(Bayleef, True),
                               hand_score(Meganium, True), hand_score(Celebi, True))
                score = 45000 if pad_best >= 15000 else -1
            elif card.id == Night_Stretcher:
                score = 42000 if card_score >= 60 else -1
            elif card.id == Poke_Gear:
                if support_count == 0 and not state.supporterPlayed:
                    score = 41000
                else:
                    score = -1
            elif card.id == Prime_Catcher:
                # ACE SPEC: KOが成立する時だけ切る
                if plan_a.attack > 0 and can_main_attack:
                    score = 61000
                else:
                    score = -1
            else:
                score = -1
        elif o.type == OptionType.ATTACH:
            card = get_card(obs, o.area, o.index, my_index)
            pokemon = get_card(obs, o.inPlayArea, o.inPlayIndex, my_index)
            score = attach_score(card.id, pokemon, o.inPlayArea == AreaType.ACTIVE)
        elif o.type == OptionType.EVOLVE:
            pokemon = get_card(obs, o.inPlayArea, o.inPlayIndex, my_index)
            evo = get_card(obs, o.area, o.index, my_index)
            score = 70000
            if evo != None:
                if evo.id == Meganium and meganium_up:
                    score = 2000  # 2体目のおいしげるは重複しない
                elif evo.id == Hydrapple_ex and hydrapple_targets >= 2:
                    score = -1
            score += len(pokemon.energies) if pokemon != None else 0
        elif o.type == OptionType.ABILITY:
            card = get_card(obs, o.area, o.index, my_index)
            score = ability_score(card.id) if card != None else -1
        elif o.type == OptionType.RETREAT:
            if _o("A") and opp_active_immune:
                # 要素A: 壁に打点0のexが前に居座り続けるのを防ぐ。
                # ベンチに壁割り（エネ付きベイリーフ/ソーラービーム圏メガニウム）か
                # 呼び出しプランがあるなら前を空ける
                active_mon = my_state.active[0] if (my_state.active and my_state.active[0] != None) else None
                active_is_blocked = (active_mon != None and active_mon.id in EX_ATTACKERS)
                breaker_ready = any(
                    (p.id == Bayleef and provided_count(p) >= 2)
                    or (p.id == Meganium and provided_count(p) >= 4)
                    for p in my_state.bench)
                if active_is_blocked and breaker_ready:
                    score = 11000
                    scores.append(score)
                    continue
            if _o("B"):
                # 要素B: 期待打点比較で主砲を前に出す。
                # みつあめは場全体参照なので、ベンチのカミツオロチexが準備済みなら
                # 交代後も syrup_damage がそのまま出る。
                active_mon = my_state.active[0] if (my_state.active and my_state.active[0] != None) else None
                active_dmg = 0
                if active_mon != None and opp_active_mon != None:
                    if hydrapple_ready(active_mon):
                        active_dmg = effective_damage(syrup_damage, opp_active_mon)
                    elif ogerpon_ready(active_mon):
                        active_dmg = effective_damage(
                            30 + 30 * (provided_count(active_mon)
                                       + opp_energy_count(opp_active_mon)),
                            opp_active_mon)
                bench_syrup = 0
                if any(hydrapple_ready(p) for p in my_state.bench) and opp_active_mon != None:
                    bench_syrup = effective_damage(syrup_damage, opp_active_mon)
                if bench_syrup > active_dmg + 60:
                    score = 12000  # 主砲昇格（リーリエ10500より先・攻撃より先）
                elif bench_attacker and not active_ready:
                    score = 9000
                else:
                    score = -1
            elif bench_attacker and not active_ready and not no_draw:
                score = 9000
            else:
                score = -1
        elif o.type == OptionType.ATTACK:
            # 攻撃は全ての展開・特性の後（PLAY/ABILITY はすべて900以上）
            if o.attackId == ATK_SYRUP_STORM:
                target = opp_active_mon
                dmg = effective_damage(syrup_damage, target) if target != None else syrup_damage
                if _o("A") and target != None and dmg <= 0:
                    score = 60  # 完封壁: 空振り。非exルートがあればそちらを使う
                elif target != None and target.hp <= dmg:
                    score = 850
                else:
                    score = 800
            elif o.attackId == ATK_MYRIAD_LEAF:
                target = opp_active_mon
                me = my_state.active[0] if my_state.active else None
                dmg = 30 + 30 * ((provided_count(me) if me != None else 0)
                                 + (opp_energy_count(target) if target != None else 0))
                if target != None:
                    dmg = effective_damage(dmg, target)
                if _o("A") and target != None and dmg <= 0:
                    score = 55
                elif target != None and target.hp <= dmg:
                    score = 840
                else:
                    score = 700
            elif o.attackId == ATK_CRUEL_ARROW:
                # ベンチ100狙撃: KOできる対象がいれば高評価（キチキギスexもexなので壁は対象外）
                best = 0
                for p, _ in opp_mons:
                    if effective_damage(100, p) <= 0:
                        continue
                    if p.hp <= 100:
                        best = max(best, 300 + prize_count(p, False) * 100)
                score = 500 + best
            elif o.attackId == ATK_TRAVERSE_TIME:
                # ときをめぐる: 序盤の設営。中盤以降は打点優先
                score = 750 if my_turn_no <= 2 else 300
            elif o.attackId == ATK_PUSH_DOWN:
                # 非ex。相手バトル場が完封壁なら強制入替でどかす価値が跳ね上がる
                score = 620 if opp_active_immune else 400
            elif o.attackId == ATK_SOLAR_BEAM:
                # メガニウム=非exなので完封壁にも通る
                target = opp_active_mon
                dmg = effective_damage(140, target, attacker_is_ex=False) if target != None else 140
                if opp_active_immune:
                    score = 830 if (target != None and target.hp <= dmg) else 640
                else:
                    score = 650 if (target != None and target.hp <= dmg) else 350
            elif o.attackId == ATK_ENERGY_LOOP:
                score = 610 if opp_active_immune else 380
            elif o.attackId == ATK_SOLAR_CUTTER:
                score = 360
            elif o.attackId == ATK_TUCK_TAIL:
                score = 200
            else:
                score = 250

        scores.append(score)

    output = []
    if len(scores) >= 1:
        sorted_scores = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        for i in range(select.maxCount):
            if (sorted_scores[i][1] >= 0
                or select.minCount > i
                or (context != SelectContext.TO_BENCH
                    and context != SelectContext.SETUP_BENCH_POKEMON)):
                output.append(sorted_scores[i][0])

    # ---- 統計（方針再現ルーブリック測定用） ----
    if context == SelectContext.MAIN:
        for idx in output:
            o = select.option[idx]
            if o.type == OptionType.ATTACK:
                if o.attackId == ATK_SYRUP_STORM:
                    battle_stats["syrup_storms"] += 1
                    battle_stats["syrup_damage_total"] += syrup_damage
                    if meganium_up:
                        battle_stats["syrup_with_meganium"] += 1
                elif o.attackId == ATK_TRAVERSE_TIME:
                    battle_stats["traverse_uses"] += 1
            elif o.type == OptionType.ABILITY:
                c = get_card(obs, o.area, o.index, my_index)
                if c != None and c.id == Ogerpon_ex:
                    battle_stats["teal_dance_uses"] += 1
                elif c != None and c.id == Hydrapple_ex:
                    battle_stats["ripening_uses"] += 1

    _debug_dump(obs, scores, output)
    return output
