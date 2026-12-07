# -*- coding: utf-8 -*-
"""自动点击（默认关闭）：把读屏给出的建议变成游戏里的鼠标点击。

安全设计（全部默认最保守）：
  * 总开关 mode：off（默认，不点）/ dry（演练：只记录、画出要点哪里，不动鼠标）/ confirm（每一步弹出确认，你点「执行」才点）/ auto（自动点）。
  * 每类动作单独开关 allow：买线索 buy_clue、线索竞拍 bid_clue、最终出价 final_bid、提前竞拍 preempt（提前竞拍默认不允许）。
  * 紧急停止：全局热键（默认 F8，游戏在前台也有效）、或把鼠标甩到屏幕左上角、或点击过程中你动了鼠标 → 立刻停，之后所有点击都拒绝，
    直到在面板里点「恢复」。
  * 点之前重新抓一帧核对：阶段对得上、要点的那张线索卡还是建议里的那张（画面没换）；最终出价按完加减按钮后用 OCR 读「我的出价」，
    和目标一致才按「确认出价」，不一致就停。
  * 每局花费上限（线索），同一个动作同一个局面只执行一次；每次点击和结果都写进 实测日志\\actions_<日期>.jsonl。
坐标：按 1280×720 基准写（从 2K 实测截图量取），运行时按游戏客户区 16:9 有效区域等比换算成屏幕坐标（layout.fit_169），
可在 catalog\\auto_config.json 的 targets 里改。
输入方式 input_backend：mouse（默认，切前台点鼠标）/ gamepad（手柄后台：假激活 + 虚拟手柄，游戏留在后台、不动鼠标，见 gamepad_input.py）。
  手柄模式下你照常用鼠标不算打断；紧急停止仍是热键或鼠标甩到左上角。没有（已验证）手柄键的动作按 pad.fallback_mouse 改用鼠标。
"""
from __future__ import annotations

import ctypes
import json
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from layout import fit_169, crop, card_rois, ROI          # noqa: E402

LOG_DIR = HERE.parent / "实测日志"
SHOT_DIR = HERE.parent / "实测截图" / "自动操作"
CONFIG_FILE = HERE / "auto_config.json"
STOP_FILE = LOG_DIR / "紧急停止.flag"     # 跨进程：助手窗口和 MCP 服务谁按了紧急停止，两边都停

# 1280×720 基准坐标（按钮中心），量自 实测截图\大众\第1局（2K 窗口）
TARGETS = {
    "card_btn_0": (1125, 277),      # 第 1 张线索卡右下「购买」/「竞价」按钮；第 i 张 y += 145×i
    "card_btn_1": (1125, 422),
    "card_btn_2": (1125, 567),
    "continue": (1098, 666),        # 线索购买 / 线索公示阶段右下「继续」（处理完本界面就点，不用等倒计时）
    "preempt": (635, 678),          # 「提前竞拍」（第 2 回合起可用；确认弹窗位置未标定）
    "final_minus": (848, 535),      # 最终拍卖 −2 万（富豪场是 −50 万）
    "final_plus": (990, 535),       # +2 万
    "final_plus_big": (1132, 535),  # +10 万
    "final_min": (880, 665),        # 「最低出价」
    "final_confirm": (1098, 665),   # 「确认出价」
    # 自动循环（autoloop.py）
    "lobby_大众": (326, 395),       # 选场卡片
    "lobby_新贵": (639, 395),
    "lobby_富豪": (952, 395),
    "lobby_match": (1153, 685),     # 右下「匹配」
    "match_ready": (756, 528),      # 匹配成功弹窗「准备」
    "settle_next": (638, 589),      # 结算弹窗「下一步」
    "stash_next": (742, 554),       # 拍下盲盒后「选择物品，放入研究站仓库」弹窗「下一步」（不选 = 全部换竞拍硬币）
    "dismiss": (300, 40),           # 关弹窗：点弹窗外面（顶栏「拍卖大亨」和中间之间的空处；大厅 / 线索 / 最终拍卖界面这里都是空的）
    "settle_skip": (795, 363),      # 结算弹窗中间藏品框：点一下跳过逐个揭示动画，直接出盲盒价值
    "role_open": (1194, 575),       # 大厅右下当前角色头像：打开「角色选择」
    "role_confirm": (897, 546),     # 角色选择「确定」
    "role_close": (1018, 162),      # 角色选择右上「×」
    "role_cell": (294, 287),        # 角色格子：运行时按识别结果改写
    # 「已有线索」记录面板（卡芙卡/艾莲技能给的件数、叶瞬光等告知的品类、薇薇安偷到的线索都只在这里）
    "clue_log": (880, 665),         # 线索购买 / 公示界面左下「已有线索」（和最终拍卖的「最低出价」同一位置！只在 round 阶段点）
    "clue_log_bid": (987, 665),     # 线索拍卖界面「已有线索」（居中）
    "clue_log_final": (635, 677),   # 最终拍卖「线索」（和回合里的「提前竞拍」同一位置！只在 final 阶段点）
    "clue_log_close": (1183, 43),   # 面板右上红色 ×
    "clue_log_rec_tab": (770, 43),  # 面板左上「记录」页签（面板停在「表格」页时点它切回来）
}
ROLE_COLS = (294, 408, 523, 637)    # 角色选择 4 列格子中心 x（1280×720 基准）
ROLE_TOPS = (232, 367, 501)         # 3 行格子顶边 y（第 3 行只露出上半截）
ROLE_NAME_ROI = (735, 228, 905, 258)    # 右侧选中角色名字

DEFAULT_CONFIG = {
    "mode": "off",                  # off / dry / confirm / auto
    "allow": {"buy_clue": True, "bid_clue": True, "final_bid": True, "preempt": False, "loop": True,
              "continue": True,            # 「继续」/ 跳过结算动画：处理完当前界面就点，不等倒计时
              "takeover": True,            # MCP agent 接手卡住的界面：点任意坐标（出价/买线索/抢拍按钮附近一律拒绝）
              "peek": True},               # 每回合公示后点开「已有线索」读技能给的信息再关掉（卡芙卡/艾莲/薇薇安/叶瞬光/妮可/南宫羽）
    "stop_hotkey": "F8",
    "clue_budget": {"大众": 10000, "新贵": 40000, "富豪": 120000},   # 每局线索最多自动花多少（不含你手动买的）
    "click_hold_ms": 70,
    "between_clicks_ms": 260,
    "decider": "rule",              # 决策点由谁定：rule 规则 / llm 直接调大模型 API / agent 外部 agent（经 MCP 的 do_action）
    "agent_timeout": 20,            # agent 模式：决策点出现后这么多秒内 agent 没动作，就按规则
    "llm": {"enabled": False, "model": "",   # 空 = 用项目根 .env 的 MODEL
            "provider": "",                  # 空 = 按 .env 的 PROVIDER / 模型名自动判断；anthropic / openai（OpenAI 兼容接口）
            "effort": "low", "timeout": 12,
            "points": {"clue": True, "preempt": True, "final": True},
            "wait_llm_in_auto": True},   # auto 模式下等 LLM 结果（超时则按规则）再点
    "loop": {"session": "大众", "max_games": 10, "rematch_after": 180, "learn": True,
             "other_timeout": 25, "other_timeout_ingame": 90,
             "settle_timeout": 75,
             "role": ""},               # 自动循环开始时选的角色：空 = 不换；角色名；「推荐」= 按 role_rank.json 该场第 1     # 结算的盲盒价值是滚动动画（20 秒以上），等读数稳定再记录、再点下一步
    "targets": {},
    "input_backend": "mouse",       # mouse 鼠标（游戏切到前台再点）/ gamepad 手柄后台（假激活 + 虚拟手柄，不切前台、不动鼠标）
    "pad": {"fallback_mouse": True,     # 手柄模式下，没对应手柄键的动作（选角色等）改用鼠标；关掉则直接不做
            "guessed": "mouse",         # 还没验证的手柄键（匹配「准备」、研究站「下一步」、结算跳过、提前竞拍）：mouse 用鼠标 / try 用手柄试
            "hold_ms": 100, "gap_ms": 350},
}

MODES = ("off", "dry", "confirm", "auto")
BACKENDS = ("mouse", "gamepad")
BACKEND_NAME = {"mouse": "鼠标（游戏切到前台）", "gamepad": "手柄（后台，不动鼠标）"}
DECIDERS = ("rule", "llm", "agent")
DECIDER_NAME = {"rule": "规则", "llm": "大模型 API", "agent": "外部 agent（MCP）"}
MODE_NAME = {"off": "关闭", "dry": "演练（不点）", "confirm": "确认后点", "auto": "自动点"}
KIND_NAME = {"buy_clue": "买线索", "bid_clue": "线索竞拍", "final_bid": "最终出价", "preempt": "提前竞拍", "loop": "自动循环（匹配/准备/下一步）",
             "continue": "跳过等待（继续 / 结算动画）", "takeover": "MCP 接手点击（卡住的界面）",
             "peek": "看线索记录（技能信息）"}


def target_xy(targets: dict, name: str):
    """按钮名 → 1280×720 基准坐标。「@x,y」= 直接给坐标（MCP 接手点击用）。"""
    if isinstance(name, str) and name.startswith("@"):
        x, y = name[1:].split(",")
        return int(float(x)), int(float(y))
    return targets[name]


# 接手点击的禁区：这些按钮花钱或改出价，只能走 do_action 的对应 kind（有核对和上限）
TAKEOVER_NOGO = ("card_btn_0", "card_btn_1", "card_btn_2", "preempt", "final_minus", "final_plus", "final_plus_big",
                 "final_min", "final_confirm")
# 和花钱按钮同一位置、只在某个阶段才安全的按钮：接手点击按名字点时也要核对阶段
TAKEOVER_PHASE = {"clue_log": "round", "clue_log_final": "final", "continue": "round"}
TAKEOVER_NOGO_R = (90, 32)          # 半宽、半高（基准像素）


def load_config() -> dict:
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    try:
        user = json.loads(CONFIG_FILE.read_text("utf-8"))
    except FileNotFoundError:
        save_config(cfg)
        return cfg
    except Exception:
        return cfg
    for k, v in user.items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k] = {**cfg[k], **v}
        else:
            cfg[k] = v
    if cfg.get("mode") not in MODES:
        cfg["mode"] = "off"
    if "decider" not in user:                 # 旧配置：只有 llm.enabled
        cfg["decider"] = "llm" if (cfg.get("llm") or {}).get("enabled") else "rule"
    if cfg.get("decider") not in DECIDERS:
        cfg["decider"] = "rule"
    if cfg.get("input_backend") not in BACKENDS:
        cfg["input_backend"] = "mouse"
    return cfg


def save_config(cfg: dict):
    tmp = CONFIG_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), "utf-8")
    tmp.replace(CONFIG_FILE)


# ---------------------------------------------------------------------------
# Win32：窗口、坐标、鼠标
# ---------------------------------------------------------------------------
if sys.platform == "win32":
    from ctypes import wintypes
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    _H = wintypes.HANDLE
    for _f, _res, _args in (("OpenProcess", _H, [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]),
                            ("CreateMutexW", _H, [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]),
                            ("WaitForSingleObject", wintypes.DWORD, [_H, wintypes.DWORD]),
                            ("ReleaseMutex", wintypes.BOOL, [_H]),
                            ("CloseHandle", wintypes.BOOL, [_H])):
        getattr(kernel32, _f).restype = _res
        getattr(kernel32, _f).argtypes = _args
    advapi32.OpenProcessToken.argtypes = [_H, wintypes.DWORD, ctypes.POINTER(_H)]
    advapi32.GetTokenInformation.argtypes = [_H, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
    user32.GetForegroundWindow.restype = wintypes.HWND

    class _MI(ctypes.Structure):
        _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                    ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]

    class _KI(ctypes.Structure):
        _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                    ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]

    class _U(ctypes.Union):
        _fields_ = [("mi", _MI), ("ki", _KI), ("pad", ctypes.c_byte * 32)]

    class _INPUT(ctypes.Structure):
        _fields_ = [("type", wintypes.DWORD), ("u", _U)]

MOUSEEVENTF_MOVE, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP = 0x0001, 0x0002, 0x0004
VK = {f"F{i}": 0x6F + i for i in range(1, 13)}
VK.update({"PAUSE": 0x13, "SCROLL": 0x91, "END": 0x23})


def _send_mouse(flags, dx=0, dy=0):
    inp = _INPUT(type=0, u=_U(mi=_MI(dx, dy, 0, flags, 0, 0)))
    return user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(inp))


def cursor_pos():
    pt = wintypes.POINT()
    user32.GetCursorPos(ctypes.byref(pt))
    return pt.x, pt.y


def client_rect(hwnd):
    """客户区在屏幕上的 (left, top, w, h)（物理像素，进程已设 DPI 感知）。"""
    rc = wintypes.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(rc))
    pt = wintypes.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(pt))
    return pt.x, pt.y, rc.right - rc.left, rc.bottom - rc.top


def to_screen(hwnd, bx, by):
    """1280×720 基准坐标 → 屏幕坐标。"""
    l, t, w, h = client_rect(hwnd)
    x0, y0, gw, gh = fit_169(w, h)
    return int(round(l + x0 + bx * gw / 1280)), int(round(t + y0 + by * gh / 720))


def is_admin():
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def game_is_elevated(hwnd):
    """游戏进程是否以管理员身份运行（返回 True/False/None=不确定）。助手不是管理员而游戏是时，系统会拦掉模拟点击（UIPI）。"""
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    h = kernel32.OpenProcess(0x1000, False, pid.value)          # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return None
    try:
        tok = wintypes.HANDLE()
        if not advapi32.OpenProcessToken(h, 0x0008, ctypes.byref(tok)):   # TOKEN_QUERY
            return True if ctypes.get_last_error() == 5 else None     # 拒绝访问：多半是管理员进程
        try:
            elev, n = wintypes.DWORD(), wintypes.DWORD()
            ok = advapi32.GetTokenInformation(tok, 20, ctypes.byref(elev), 4, ctypes.byref(n))  # TokenElevation
            return bool(elev.value) if ok else None
        finally:
            kernel32.CloseHandle(tok)
    finally:
        kernel32.CloseHandle(h)


def _global_lock():
    """跨进程互斥：返回句柄（拿到了）、False（别人占着）、None（不支持）。"""
    if sys.platform != "win32":
        return None
    h = kernel32.CreateMutexW(None, False, r"Local\zzz_auction_click")
    if not h:
        return None
    r = kernel32.WaitForSingleObject(h, 3000)
    if r in (0, 0x80):          # WAIT_OBJECT_0 / WAIT_ABANDONED
        return h
    kernel32.CloseHandle(h)
    return False


def bring_to_front(hwnd):
    if user32.GetForegroundWindow() == hwnd:
        return True
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, 9)              # SW_RESTORE
    # 前台锁：先按一下 Alt（系统允许刚有输入的进程切前台）
    user32.keybd_event(0x12, 0, 0, 0)
    user32.keybd_event(0x12, 0, 2, 0)
    user32.SetForegroundWindow(hwnd)
    time.sleep(0.12)
    return user32.GetForegroundWindow() == hwnd


# ---------------------------------------------------------------------------
# 动作计划
# ---------------------------------------------------------------------------
@dataclass
class Step:
    op: str                  # click / verify_bid / set_bid / wait
    target: str | None = None
    value: int | None = None
    note: str = ""
    hi: int | None = None    # set_bid：输入框最终值允许的上限（被别人抬价后最多跟到这里）
    steps: tuple | None = None   # set_bid：加价步长（小, 大）
    known: int | None = None     # set_bid：决策那一帧读到的输入框现值（有就不再按前重读，省约 0.5 秒）


@dataclass
class Plan:
    kind: str                # buy_clue / bid_clue / final_bid / preempt
    key: str                 # 同一局面只执行一次
    desc: str                # 给人看的一句话
    steps: list = field(default_factory=list)
    cost: int = 0            # 线索花费（最终出价不计入线索预算）
    phase: str | None = "round"   # None = 不核对阶段（自动循环自己核对）
    card: int | None = None  # 线索卡序号 0..2（核对用）
    source: str = "规则"     # 规则 / LLM
    created: float = field(default_factory=time.time)
    entered: int | None = None   # set_bid 读到的输入框最终值（确认前核对用）

    def brief(self):
        return {"kind": self.kind, "desc": self.desc, "source": self.source, "cost": self.cost,
                "steps": [s.__dict__ for s in self.steps]}


def _card_by_text(rep, text, channel=None):
    for c in rep.get("cards") or []:
        if c.get("status") == "offer" and c.get("text") == text and (channel is None or c.get("channel") == channel):
            return c
    return None


def plan_clue(rep, decision: dict, source="规则", game_tag="") -> Plan | None:
    """decision 形如 clue_plan 的输出：{"action": buy/bid/skip/hold/done, "pick": 线索正文, "max_bid": ..}
    或 LLM 的 {"action", "card"(1..3), "max_bid"}。"""
    if rep.get("phase") != "round" or not decision:
        return None
    act = decision.get("action")
    if act not in ("buy", "bid"):
        return None
    card = None
    if decision.get("card"):
        idx = int(decision["card"]) - 1
        card = next((c for c in rep.get("cards") or [] if c.get("i") == idx and c.get("status") == "offer"), None)
    elif decision.get("pick"):
        card = _card_by_text(rep, decision["pick"])
    if card is None:
        return None
    rnd = (rep.get("reason") or {}).get("round")
    price = card.get("price") or 0
    if act == "buy":
        if card.get("channel") != "BUY":
            return None
        return Plan("buy_clue", f"{game_tag}|r{rnd}|buy", f"第 {rnd} 回合买线索「{card.get('text')}」（{price:,}）",
                    [Step("click", f"card_btn_{card['i']}", note="购买")], cost=price, card=card["i"], source=source)
    # BID：我已经领先就不点；当前价超过最多出价就不点
    if card.get("channel") != "BID" or card.get("leader") == "me":
        return None
    mx = decision.get("max_bid")
    if not price or (mx is not None and price > mx):
        return None
    return Plan("bid_clue", f"{game_tag}|r{rnd}|bid|{card['i']}|{price}",
                f"第 {rnd} 回合竞拍线索「{card.get('text')}」，出 {price:,}（最多到 {mx:,}）" if mx else
                f"第 {rnd} 回合竞拍线索「{card.get('text')}」，出 {price:,}",
                [Step("click", f"card_btn_{card['i']}", note="竞价")], cost=price, card=card["i"], source=source)


def press_plan(current: int, target: int, small: int, big: int):
    """把输入框从 current 调到 target 需要按哪些按钮（按次数最少）。返回 [(按钮, 次数)] 或 None（凑不出来）。"""
    d = target - current
    if d % small:
        return None
    best = None
    for nb in {d // big, d // big + 1, -((-d) // big)}:
        rest = d - nb * big
        if rest % small:
            continue
        ns = rest // small
        cost = abs(nb) + abs(ns)
        if nb < 0:
            continue          # 没有 −10 万按钮
        if best is None or cost < best[0]:
            best = (cost, nb, ns)
    if best is None:
        return None
    _, nb, ns = best
    out = []
    if nb:
        out.append(("final_plus_big", nb))
    if ns > 0:
        out.append(("final_plus", ns))
    elif ns < 0:
        out.append(("final_minus", -ns))
    return out


MIN_BID_HEADROOM = 100_000   # 用「最低出价」的条件：最低价 + 这么多 仍不超过放手价


def plan_final(rep, decision: dict, steps_pair, hard_max: int | None, source="规则", game_tag="") -> Plan | None:
    """decision：{"action": bid/push/hold/stop, "target": 金额}。hard_max：绝对不能超过的价（放手价）。"""
    if rep.get("phase") != "final" or not decision or decision.get("action") not in ("bid", "push"):
        return None
    f = rep.get("final") or {}
    if f.get("bids_left", 0) <= 0 or f.get("my_row") == 0 and max(f.get("bids") or [0]) > 0:
        return None
    tgt = decision.get("target")
    if not isinstance(tgt, (int, float)) or tgt <= 0:
        return None
    small, big = steps_pair
    tgt = int(tgt) // small * small               # 只能按小步对齐（向下取整，不多出）
    if hard_max is not None and tgt > hard_max:
        tgt = int(hard_max) // small * small
    cur = max(f.get("bids") or [0])
    mb = f.get("min_bid") or 0
    if tgt <= cur or (mb and tgt < mb):
        return None
    # 「最低出价」按钮一按就直接出价（= 此刻最高价 + 小步；没人出价时 = 起拍价），不用再按确认
    # （12-06 第 1 局实测：按了它、我们中止没按确认，表里照样多了我们一手；再按确认就弹「不要重复加价」）。
    # 所以：小步跟价 = 只按一下「最低出价」，按之前用最新一帧核对「最高价 + 小步」不超过上限；
    #       大跳价 = 不碰「最低出价」，从输入框现在的数按 ± 到目标，核对后再按「确认出价」。
    nxt = cur + small if cur > 0 else (mb or small)
    lim = tgt + small if hard_max is None else min(tgt + small, int(hard_max) // small * small)
    lim = max(lim, tgt)
    # 「最低出价」= 按下那一刻的最高价 + 小步，一下就出价，快，但金额不受我们控制
    # （12-06 01:17：按前读到最高 12 万、上限 16 万，1 秒内对手按了 +10 万，按下去出成 24 万）。
    # 折中：离放手价还远（至少留出对手一次 +10 万的余量，MIN_BID_HEADROOM）时小步跟价用它抢速度；
    # 接近上限时一律在输入框按 ±（大跳价用 +10 万）到目标价，核对后再确认，金额精确。
    # 价已被别人超过时游戏弹「出价过低」，自动循环会点弹窗外面关掉，下一帧重新决定。
    ceiling = int(hard_max) if hard_max is not None else lim
    small_step = tgt <= nxt and nxt + max(MIN_BID_HEADROOM, big) <= ceiling
    mine = f.get("my_bid")
    # 12-06 18:33 新贵：没人出价、我们按「最低出价」起拍 25 万的同一瞬间对手跳到 250 万，按下去出成 275 万（放手价才 129 万）。
    # 没人出价时输入框本来就是起拍价：直接按「确认出价」一样只点一下，但金额是输入框里的数，
    # 别人抢先出得更高时游戏会拒绝（弹「出价过低」），不会被带着出天价。
    if small_step and cur == 0 and isinstance(mine, int) and mine == tgt:
        small_step = False
    if small_step:
        st = [Step("click", "final_min", hi=lim, steps=(small, big),
                   note=f"点「最低出价」= 直接出价（按前核对最高价 + {small:,} 不超过 {lim:,}）")]
    else:
        st = [Step("set_bid", None, value=tgt, hi=lim, steps=(small, big), note=f"从输入框现值按 ± 到 {tgt:,}",
                   known=mine if isinstance(mine, int) and mine > 0 and mine % small == 0 else None),
              Step("click", "final_confirm", note="确认出价")]
    key = f"{game_tag}|final|{tuple(f.get('bids') or [])}|{f.get('bids_left')}"
    how = f"点最低出价直接出 {nxt:,}" if small_step else f"输入框按到 {tgt:,} 再确认"
    return Plan("final_bid", key, f"最终拍卖出价 {tgt:,}：{how}，最多跟到 {lim:,}，第 {6 - f.get('bids_left', 5)} 次出价",
                st, cost=0, phase="final", source=source)


def plan_preempt(rep, decision: dict, source="规则", game_tag="") -> Plan | None:
    if rep.get("phase") != "round" or not decision or not decision.get("preempt"):
        return None
    rnd = (rep.get("reason") or {}).get("round")
    if not isinstance(rnd, int) or rnd < 2:
        return None
    return Plan("preempt", f"{game_tag}|r{rnd}|preempt", f"第 {rnd} 回合提前竞拍（{decision.get('reason', '')}）",
                [Step("click", "preempt", note="提前竞拍")], cost=int(decision.get("cost") or 0), source=source)


PREEMPT_COST = {"大众": {2: 30_000, 3: 20_000, 4: 10_000}, "新贵": {2: 150_000, 3: 100_000, 4: 50_000}}


def plan_takeover(x=None, y=None, name=None, why="", phase=None, source="MCP"):
    """MCP agent 接手卡住的界面：点一个按钮名（TARGETS 里的）或基准坐标 (x, y)。返回 (Plan, None) 或 (None, 原因)。
    除大厅/结算外，花钱、改出价的按钮附近一律拒绝（用按钮名点 continue 等可以）：那些只能走 buy_clue / bid_clue / final_bid / preempt。"""
    targets = {**TARGETS, **{k: tuple(v) for k, v in (load_config().get("targets") or {}).items()}}
    if name:
        if name not in targets:
            return None, f"没有叫 {name} 的按钮（可用：{', '.join(sorted(targets))}）"
        if name in TAKEOVER_NOGO:
            return None, f"{name} 会花钱或改出价，请用 do_action 对应的 kind（有核对和上限）"
        need = TAKEOVER_PHASE.get(name)
        if need and phase != need:
            return None, f"{name} 只能在 {need} 阶段点（现在是 {phase}，同一位置在别的阶段是花钱/出价按钮）"
        xy, tname = targets[name], name
    else:
        if x is None or y is None:
            return None, "要给按钮名 name，或基准坐标 x、y（1280×720，和 screenshot 一致）"
        x, y = int(x), int(y)
        if not (0 <= x < 1280 and 0 <= y < 720):
            return None, f"坐标 ({x}, {y}) 不在 1280×720 画面里"
        if phase not in ("lobby", "settle"):        # 局内弹窗盖着时阶段可能认成 other：照样避开出价按钮
            for n in TAKEOVER_NOGO:
                bx, by = targets[n]
                if abs(x - bx) <= TAKEOVER_NOGO_R[0] and abs(y - by) <= TAKEOVER_NOGO_R[1]:
                    return None, f"({x}, {y}) 离「{n}」太近：局内花钱/出价的按钮只能用 do_action 对应的 kind"
        if 1040 <= x and 640 <= y and phase == "final":
            return None, "最终拍卖右下是出价区，不接受接手点击"
        xy, tname = (x, y), f"@{x},{y}"
    desc = f"{source} 接手点击 {tname if name else xy}" + (f"：{why}" if why else "")
    return Plan("takeover", f"{source}|takeover|{time.time():.2f}", desc, [Step("click", tname, note=why or "接手")],
                phase=TAKEOVER_PHASE.get(name) if name else None, source=source), None    # 点之前执行器再核对一次阶段


def plan_request(rep, kind, card=None, target=None, max_bid=None, loop_session="大众", source="MCP", game_tag=""):
    """外部（MCP agent）请求一个动作 → Plan；做不了返回 (None, 原因)。"""
    if kind in ("match", "ready", "next"):
        steps = {"match": [Step("click", f"lobby_{loop_session}"), Step("click", "lobby_match")],
                 "ready": [Step("click", "match_ready")], "next": [Step("click", "settle_next")]}[kind]
        return Plan("loop", f"{source}|{kind}|{time.time():.1f}", f"{source}：{kind}", steps, phase=None, source=source), None
    if not rep:
        return None, "没有读屏局面"
    if kind in ("buy_clue", "bid_clue"):
        p = plan_clue(rep, {"action": "buy" if kind == "buy_clue" else "bid", "card": card, "max_bid": max_bid},
                      source=source, game_tag=game_tag)
    elif kind == "final_bid":
        from decision import STEPS
        steps = STEPS.get(rep.get("session") or "大众")
        if not steps:
            return None, f"{rep.get('session')}场加价步长没标定"
        p = plan_final(rep, {"action": "bid", "target": target}, steps, (rep.get("advice") or {}).get("walkaway"),
                       source=source, game_tag=game_tag)
    elif kind == "preempt":
        rnd = (rep.get("reason") or {}).get("round")
        cost = (PREEMPT_COST.get(rep.get("session") or "大众") or {}).get(rnd, 0)
        p = plan_preempt(rep, {"preempt": True, "reason": f"{source} 请求", "cost": cost}, source=source, game_tag=game_tag)
    else:
        return None, f"不认识的 kind：{kind}"
    if p is None:
        return None, (f"按当前局面（{rep.get('phase')}）做不了：卡不可买 / 我已领先 / 出价不高于当前最高价或超过放手价 / 阶段不对")
    return p, None


ACTION_PORT = 47321
TOKEN_FILE = LOG_DIR / ".action_token"
MONITOR_FILE = LOG_DIR / "monitor_latest.json"     # 助手窗口每秒写：自动循环 / 读屏 / 开关 / 最近操作日志（MCP monitor 读）


def forward_to_gui(req: dict, timeout=25.0):
    """把动作请求交给（以管理员身份运行的）助手窗口执行。返回结果 dict；连不上返回 None。"""
    import socket
    try:
        token = TOKEN_FILE.read_text("utf-8").strip()
    except Exception:
        return None
    try:
        with socket.create_connection(("127.0.0.1", ACTION_PORT), timeout=2) as s:
            s.settimeout(timeout)
            s.sendall((json.dumps({**req, "token": token}, ensure_ascii=False) + "\n").encode("utf-8"))
            buf = b""
            while not buf.endswith(b"\n"):
                chunk = s.recv(65536)
                if not chunk:
                    break
                buf += chunk
        return json.loads(buf.decode("utf-8"))
    except Exception:
        return None


def need_elevation():
    """游戏是管理员进程而本进程不是 → 本进程点不动，要交给助手窗口。"""
    try:
        from capture import find_game_hwnd
        h = find_game_hwnd()
        return bool(h and game_is_elevated(h) and not is_admin())
    except Exception:
        return False


# ---------------------------------------------------------------------------
# 执行器
# ---------------------------------------------------------------------------
class StopHotkey:
    """全局热键线程：按下就紧急停止（RegisterHotKey，游戏在前台也收得到）。"""

    def __init__(self, key, on_press):
        self.key, self.on_press = key, on_press
        self.ok, self.error = False, None
        self.mode = None
        self.tid = None
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        vk = VK.get(str(self.key).upper())
        if vk is None:
            self.error = f"不认识的热键 {self.key}"
            return
        self.tid = kernel32.GetCurrentThreadId()
        if not user32.RegisterHotKey(None, 0xA11, 0x4000, vk):     # MOD_NOREPEAT
            # 被别的程序（常见：Claude 开的 MCP 服务旧进程）注册了：改成每 50 ms 查一次按键状态，照样能紧急停止
            self.mode = "poll"
            self.ok = True
            self.error = None
            down = False
            while True:
                now = bool(user32.GetAsyncKeyState(vk) & 0x8000)
                if now and not down:
                    try:
                        self.on_press()
                    except Exception:
                        pass
                down = now
                time.sleep(0.05)
        self.mode = "hotkey"
        self.ok = True
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == 0x0312:      # WM_HOTKEY
                try:
                    self.on_press()
                except Exception:
                    pass
        user32.UnregisterHotKey(None, 0xA11)


class _PadError(Exception):
    """手柄模式下某一步没按成（认不出焦点框 / 按了没反应）。"""


class Executor:
    """frame_fn() -> (BGR 客户区图, 时间戳)；没给就自己开一个 capture.Grabber。
    ocr_fn({name: crop}) -> {name: text}：最终出价前核对「我的出价」用；没给就不核对（那样不会按「确认出价」）。"""

    def __init__(self, frame_fn=None, ocr_fn=None, log=None, hotkey=True):
        self.cfg = load_config()
        self.frame_fn = frame_fn
        self.ocr_fn = ocr_fn
        self.stopped = threading.Event()
        self.stop_reason = ""
        self.lock = threading.Lock()          # 同一时间只执行一个计划
        self.done_keys = set()
        self.spent = {}                       # game_tag -> 已自动花在线索上的钱
        self.log_cb = log
        self.still_valid = None               # still_valid(plan) -> None 或 不再成立的原因（最终出价按确认前调用）
        self.on_dry = None                    # 演练时回调 on_dry([(屏幕x, 屏幕y, 序号)], plan)：助手窗口在游戏画面上画圈
        self._grabber = None
        self._pad = None                      # 手柄后台输入（input_backend = gamepad 时第一次用到才建）
        # MCP 服务不注册热键（助手窗口注册；紧急停止靠 紧急停止.flag 跨进程生效）。原来 MCP 服务也注册，
        # Claude 每开一个会话就多一个占着 F8 的进程，助手窗口就「F8 注册失败」
        self.hotkey = StopHotkey(self.cfg.get("stop_hotkey", "F8"), lambda: self.emergency_stop("热键")) if hotkey else \
            type("NoHotkey", (), {"ok": False, "error": "MCP 服务不注册热键（由助手窗口负责）", "mode": None})()
        LOG_DIR.mkdir(exist_ok=True)

    # ---------------- 开关 ----------------
    def reload(self):
        self.cfg = load_config()

    def _sync(self):
        """别的进程（MCP 服务）改了 auto_config.json（比如把总开关调低）：原地更新，助手窗口的 cfg 是同一个 dict。"""
        try:
            m = CONFIG_FILE.stat().st_mtime
        except Exception:
            return
        if m != getattr(self, "_cfg_mtime", None):
            if getattr(self, "_cfg_mtime", None) is not None:
                self.cfg.update(load_config())
            self._cfg_mtime = m

    def set_mode(self, mode):
        if mode not in MODES:
            raise ValueError(mode)
        self.cfg["mode"] = mode
        save_config(self.cfg)

    def emergency_stop(self, why="手动"):
        self.stop_reason = f"{why} {time.strftime('%H:%M:%S')}"
        self.stopped.set()
        try:
            LOG_DIR.mkdir(exist_ok=True)
            STOP_FILE.write_text(self.stop_reason, "utf-8")
        except Exception:
            pass
        self._log({"event": "emergency_stop", "why": why})

    def resume(self):
        self.stopped.clear()
        self.stop_reason = ""
        try:
            STOP_FILE.unlink()
        except FileNotFoundError:
            pass
        self._log({"event": "resume"})

    def is_stopped(self):
        if not self.stopped.is_set() and STOP_FILE.exists():
            try:
                self.stop_reason = STOP_FILE.read_text("utf-8") + "（另一个程序）"
            except Exception:
                self.stop_reason = "另一个程序"
            self.stopped.set()
        return self.stopped.is_set()

    def status(self):
        return {"mode": self.cfg.get("mode"), "mode_name": MODE_NAME.get(self.cfg.get("mode")),
                "allow": self.cfg.get("allow"), "stopped": self.is_stopped(), "stop_reason": self.stop_reason,
                "hotkey": self.cfg.get("stop_hotkey"), "hotkey_ok": self.hotkey.ok, "hotkey_error": self.hotkey.error,
                "spent": self.spent, "decider": self.cfg.get("decider", "rule"),
                "decider_name": DECIDER_NAME.get(self.cfg.get("decider", "rule")),
                "input_backend": self.cfg.get("input_backend", "mouse"),
                "input_name": BACKEND_NAME.get(self.cfg.get("input_backend", "mouse"))}

    # ---------------- 日志 ----------------
    def _log(self, d):
        d = {"time": time.strftime("%H:%M:%S"), **d}
        try:
            with open(LOG_DIR / f"actions_{time.strftime('%Y%m%d')}.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(d, ensure_ascii=False, default=str) + "\n")
        except Exception:
            pass
        if self.log_cb:
            try:
                self.log_cb(d)
            except Exception:
                pass

    # ---------------- 帧 ----------------
    def _frame(self, newer_than=0.0, wait=1.5):
        t0 = time.time()
        while True:
            if self.frame_fn:
                img, ts = self.frame_fn()
            else:
                if self._grabber is None:
                    from capture import Grabber
                    self._grabber = Grabber()
                img, _ = self._grabber.grab(refind=True)
                ts = time.time()
            if img is not None and ts >= newer_than:
                return img
            if time.time() - t0 > wait:
                return img
            time.sleep(0.05)

    # ---------------- 检查 ----------------
    def check(self, plan: Plan, game_tag: str, session: str | None):
        """返回 None = 可以执行；否则返回拒绝原因。"""
        self._sync()
        mode = self.cfg.get("mode", "off")
        if mode == "off":
            return "自动操作总开关是关的"
        if self.is_stopped():
            return f"已紧急停止（{self.stop_reason}），在面板点「恢复」后才能再点"
        if not (self.cfg.get("allow") or {}).get(plan.kind, DEFAULT_CONFIG["allow"].get(plan.kind)):
            return f"没有允许自动「{KIND_NAME.get(plan.kind, plan.kind)}」"
        if plan.key in self.done_keys:
            return "这个局面已经执行过"
        if plan.cost:
            cap = (self.cfg.get("clue_budget") or {}).get(session or "大众")
            if cap is not None and self.spent.get(game_tag, 0) + plan.cost > cap:
                return f"超过每局线索预算 {cap:,}（本局已自动花 {self.spent.get(game_tag, 0):,}）"
        if time.time() - plan.created > 8:
            return "建议已过期（超过 8 秒），等下一帧"
        return None

    def _verify_screen(self, plan: Plan, rep_frame):
        """重新抓一帧：阶段一致、要点的线索卡没变。"""
        from phase import detect
        img = self._frame(newer_than=time.time() - 0.6)
        if img is None:
            return None, "抓不到游戏画面"
        ph = detect(img)[0]
        if plan.phase is not None and ph != plan.phase:
            return None, f"画面阶段已变（现在是 {ph}，计划是 {plan.phase}）"
        if plan.card is not None:
            from live import card_present, dhash, moved
            r = card_rois(plan.card)
            now = crop(img, r["text"])
            if not card_present(crop(img, r["card"])):
                return None, f"第 {plan.card + 1} 张线索卡不见了"
            if rep_frame is not None:
                was = crop(rep_frame, r["text"])
                if moved(dhash(now), dhash(was)) > 0.12:
                    return None, f"第 {plan.card + 1} 张线索卡的内容变了"
        return img, None

    def _read_my_bid(self, img):
        if self.ocr_fn is None:
            return None
        from live import num_ok
        t = self.ocr_fn({"my_bid": crop(img, ROI["my_bid"])}).get("my_bid", "")
        return num_ok(t.split(":")[-1].split("：")[-1])

    # ---------------- 执行 ----------------
    def execute(self, plan: Plan, game_tag="", session=None, rep_frame=None, confirmed=False):
        """返回 {"ok": bool, "msg": str}。confirm 模式下调用方要先拿到人的确认再传 confirmed=True。"""
        why = self.check(plan, game_tag, session)
        if why:
            return {"ok": False, "msg": why}
        mode = self.cfg["mode"]
        if mode == "confirm" and not confirmed:
            return {"ok": False, "msg": "确认模式：等你点「执行」", "need_confirm": True}
        if not self.lock.acquire(blocking=False):
            return {"ok": False, "msg": "上一个动作还在执行"}
        mutex = _global_lock()          # 助手窗口和 MCP 服务可能同时开着：跨进程也只允许一个在点
        if mutex is False:
            self.lock.release()
            return {"ok": False, "msg": "另一个程序（助手窗口或 MCP 服务）正在点击"}
        try:
            return self._run(plan, game_tag, mode, rep_frame)
        finally:
            if mutex:
                kernel32.ReleaseMutex(mutex)
                kernel32.CloseHandle(mutex)
            self.lock.release()

    def _run(self, plan, game_tag, mode, rep_frame):
        from capture import find_game_hwnd
        targets = {**TARGETS, **{k: tuple(v) for k, v in (self.cfg.get("targets") or {}).items()}}
        img, why = self._verify_screen(plan, rep_frame)
        if why:
            return self._fail(plan, why)
        hwnd = find_game_hwnd()
        if mode == "dry":
            path = self._snapshot(img, plan, targets)
            self.done_keys.add(plan.key)
            if self.on_dry and hwnd:
                try:
                    pts = [(*to_screen(hwnd, *target_xy(targets, s.target)), i + 1) for i, s in enumerate(plan.steps)
                           if s.op in ("click", "set_bid") and s.target and (s.target in targets or s.target.startswith("@"))]
                    self.on_dry(pts, plan, path)
                except Exception:
                    pass
            self._log({"event": "dry_run", **plan.brief(), "shot": str(path)})
            return {"ok": True, "msg": f"演练：没有点击，要点的位置画在 {path.name}", "shot": str(path)}
        if not hwnd:
            return self._fail(plan, "没找到「绝区零」窗口")
        if game_is_elevated(hwnd) and not is_admin():
            return self._fail(plan, "游戏以管理员身份运行而助手不是：系统会拦下模拟点击。请用「以管理员身份运行」启动助手")
        hold = self.cfg.get("click_hold_ms", 70) / 1000
        gap = self.cfg.get("between_clicks_ms", 260) / 1000
        use_pad, why_not = self._want_pad(plan)
        if use_pad is None:
            return self._fail(plan, why_not)
        if why_not:
            self._log({"event": "pad_fallback", **plan.brief(), "msg": why_not})
        pad = self._pad if use_pad else None
        home = cursor_pos()
        if pad is None and not bring_to_front(hwnd):
            return self._fail(plan, "没能把游戏窗口切到前台")
        last = None
        clicks = 0

        def press(target):
            """一次「点击」：鼠标模式点坐标；手柄模式按对应的键（要换焦点的先按焦点框移过去）。"""
            nonlocal last, clicks
            if pad is not None:
                ok, why = pad.run_target(target)
                if not ok:
                    raise _PadError(why)
            else:
                last = self._click(hwnd, target_xy(targets, target), hold, gap)
            clicks += 1

        try:
            for s in plan.steps:
                if self.is_stopped():
                    return self._fail(plan, f"已紧急停止（{self.stop_reason}）", clicks)
                cur = cursor_pos()
                if cur[0] <= 2 and cur[1] <= 2:
                    self.emergency_stop("鼠标甩到左上角")
                    return self._fail(plan, "鼠标在屏幕左上角：紧急停止", clicks)
                if pad is None:
                    if last is not None and abs(cur[0] - last[0]) + abs(cur[1] - last[1]) > 25:
                        self.emergency_stop("点击过程中鼠标被移动")
                        return self._fail(plan, "点击过程中你动了鼠标：已停止", clicks)
                    if user32.GetForegroundWindow() != hwnd:
                        return self._fail(plan, "游戏窗口不在前台了：已停止", clicks)
                else:
                    pad.activate(hwnd)          # 手柄模式：你照常用鼠标，不算打断；每步前重新假激活（你点别的窗口时系统会发「失去激活」）
                if (s.op == "click" and s.target in ("final_confirm", "final_min") and plan.kind == "final_bid"
                        and self.still_valid is not None):
                    # 按确认 / 最低出价（一按就出价）前再看一眼最新局面：别人是不是已经出到上限以上了
                    try:
                        why = self.still_valid(plan, s)
                    except TypeError:
                        why = self.still_valid(plan)
                    if why:
                        return self._fail(plan, why, clicks)
                if s.op == "click":
                    press(s.target)
                elif s.op == "set_bid":
                    small, big = s.steps or (20_000, 100_000)
                    if s.target:                       # 旧写法：先按某个键（现在不再先按「最低出价」，它会直接出价）
                        press(s.target)
                    # 12-06 新贵：从看到对手出价到按下第一下要 2.5~3 秒，按前「连读两次一样」占约 0.5 秒。
                    # 输入框只有我们按 ± 才会变：决策那一帧读到的值可信就直接用（按完后仍会读稳定值核对再确认）
                    v0 = s.known if (not s.target and s.known and s.known != s.value) else self._read_stable(small)
                    if v0 is None:
                        return self._fail(plan, "读不出「我的出价」输入框：没有按确认", clicks)
                    if s.target and s.hi is not None and v0 > s.hi:
                        return self._fail(plan, f"输入框已经是 {v0:,}，超过这一手最多跟到的 {s.hi:,}：没有按确认", clicks)
                    v = v0
                    if s.value and v0 != s.value:
                        presses = press_plan(v0, s.value, small, big)
                        if presses is None:
                            return self._fail(plan, f"从 {v0:,} 凑不到 {s.value:,}：没有按确认", clicks)
                        for btn, n in presses:
                            for _ in range(n):
                                if self.is_stopped():
                                    return self._fail(plan, f"已紧急停止（{self.stop_reason}）", clicks)
                                press(btn)
                        v = self._read_stable(small, want=s.value)
                        if v is None or v < s.value or (s.hi is not None and v > s.hi):
                            self._snapshot(self._frame(newer_than=time.time() - 0.05), plan, targets, tag="核对失败")
                            return self._fail(plan, f"「我的出价」读到 {v}，不是目标 {s.value:,}：没有按确认", clicks)
                    plan.entered = v
                elif s.op == "verify_bid":
                    # 「我的出价」按完 ± 后是滚动动画（80,000 → 113,458 → 120,000），最多等 2.5 秒读到目标
                    t_end = time.time() + 2.5
                    v = now = None
                    while True:
                        time.sleep(0.25)
                        now = self._frame(newer_than=time.time() - 0.05)
                        v = self._read_my_bid(now) if now is not None else None
                        if v == s.value or time.time() > t_end:
                            break
                    if v != s.value:
                        self._snapshot(now, plan, targets, tag="核对失败")
                        return self._fail(plan, f"「我的出价」读到 {v}，不是目标 {s.value:,}：没有按确认出价", clicks)
                elif s.op == "wait":
                    time.sleep((s.value or 300) / 1000)
        except _PadError as e:
            self._snapshot(self._frame(newer_than=time.time() - 0.05), plan, targets, tag="手柄失败")
            return self._fail(plan, f"手柄操作没成功：{e}", clicks)
        finally:
            try:
                if pad is not None:
                    pad.deactivate(hwnd)
                elif cursor_pos() == last:           # 你没动过鼠标才放回原处
                    user32.SetCursorPos(*home)
            except Exception:
                pass
        self.done_keys.add(plan.key)
        if plan.cost:
            self.spent[game_tag] = self.spent.get(game_tag, 0) + plan.cost
        msg = f"已执行：{plan.desc}"
        if plan.kind == "preempt":
            time.sleep(0.8)
            after = self._frame(newer_than=time.time() - 0.05)
            p = self._snapshot(after, plan, targets, tag="提前竞拍后")
            msg += f"。如果弹出了确认框请自己点确认（还没标定）；画面存在 {p.name}"
        self._log({"event": "executed", **plan.brief(), "clicks": clicks})
        return {"ok": True, "msg": msg}

    def _want_pad(self, plan):
        """input_backend = gamepad 时这一组动作能不能全用手柄。返回 (True, "") 用手柄；(False, 原因) 改用鼠标；(None, 原因) 不做。
        一组动作里只要有一步没有（已验证的）手柄键，整组用鼠标，免得一半前台一半后台。"""
        if self.cfg.get("input_backend") != "gamepad":
            return False, ""
        from gamepad_input import FINAL_BTNS, GamepadInput, pad_ok_for
        pc = self.cfg.get("pad") or {}
        tg = []
        for s in plan.steps:
            if s.op == "click":
                tg.append(s.target)
            elif s.op == "set_bid":
                tg += ([s.target] if s.target else []) + list(FINAL_BTNS)
        bad = [t for t in tg if not pad_ok_for(t, self.cfg)]
        if bad:
            why = f"「{'、'.join(dict.fromkeys(bad))}」还没有验证过的手柄键"
        else:
            if self._pad is None:
                self._pad = GamepadInput(lambda: self._frame(newer_than=time.time() - 0.05))
            self._pad.hold = pc.get("hold_ms", 100) / 1000
            self._pad.gap = pc.get("gap_ms", 350) / 1000
            ok, why = self._pad.available()
            if ok:
                return True, ""
        if pc.get("fallback_mouse", True):
            return False, f"{why}：这一步改用鼠标（会把游戏切到前台）"
        return None, f"{why}；没开「鼠标兜底」，所以不做"

    def _click(self, hwnd, xy, hold, gap):
        x, y = to_screen(hwnd, *xy)
        user32.SetCursorPos(x, y)
        _send_mouse(MOUSEEVENTF_MOVE, 0, 0)       # 让游戏刷新悬停
        time.sleep(0.05)
        _send_mouse(MOUSEEVENTF_LEFTDOWN)
        time.sleep(hold)
        _send_mouse(MOUSEEVENTF_LEFTUP)
        time.sleep(gap)
        return (x, y)

    def _read_stable(self, small, want=None, timeout=2.5):
        """读「我的出价」。按钮后数字有滚动动画（80,000 → 113,458 → 120,000）：要连续两次一样、且是步长整数倍才算数；
        读到 want 立即返回。读不出返回 None。"""
        t_end = time.time() + timeout
        prev = None
        while time.time() < t_end:
            time.sleep(0.2)
            img = self._frame(newer_than=time.time() - 0.05)
            v = self._read_my_bid(img) if img is not None else None
            if v is not None and v == want:
                return v
            if v is not None and v % small == 0 and v == prev:
                return v
            prev = v
        return prev if prev is not None and prev % small == 0 else None

    def _fail(self, plan, msg, clicks=0):
        self._log({"event": "refused" if not clicks else "aborted", **plan.brief(), "msg": msg, "clicks": clicks})
        return {"ok": False, "msg": msg}

    def _snapshot(self, img, plan, targets, tag="演练"):
        """把要点的位置画在当前帧上存图（演练 / 核对失败时看）。"""
        import cv2
        SHOT_DIR.mkdir(parents=True, exist_ok=True)
        p = SHOT_DIR / f"{time.strftime('%Y%m%d_%H%M%S')}{int(time.time() * 1000) % 1000:03d}_{tag}_{plan.kind}.png"
        if img is None:
            return p
        im = img.copy()
        H, W = im.shape[:2]
        x0, y0, gw, gh = fit_169(W, H)
        for i, s in enumerate(plan.steps):
            if s.op != "click":
                continue
            try:
                bx, by = target_xy(targets, s.target)
            except (KeyError, ValueError):
                continue
            x, y = int(x0 + bx * gw / 1280), int(y0 + by * gh / 720)
            cv2.circle(im, (x, y), max(8, gw // 90), (0, 0, 255), 3)
            cv2.putText(im, str(i + 1), (x + 12, y - 12), cv2.FONT_HERSHEY_SIMPLEX, gw / 1500, (0, 0, 255), 2)
        ok, buf = cv2.imencode(".png", im)
        if ok:
            buf.tofile(str(p))
        return p


def overlay_targets(img):
    """标定用：把全部按钮位置画在一张截图上。"""
    import cv2
    im = img.copy()
    H, W = im.shape[:2]
    x0, y0, gw, gh = fit_169(W, H)
    for name, (bx, by) in {**TARGETS, **{k: tuple(v) for k, v in (load_config().get("targets") or {}).items()}}.items():
        x, y = int(x0 + bx * gw / 1280), int(y0 + by * gh / 720)
        cv2.drawMarker(im, (x, y), (0, 0, 255), cv2.MARKER_CROSS, max(16, gw // 50), 3)
        cv2.putText(im, name, (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, gw / 2200, (0, 255, 255), 2)
    return im


if __name__ == "__main__":
    # python actions.py 截图.png ... → 在 实测截图\自动操作\ 生成标定图（按钮位置画十字），核对坐标用
    import cv2
    import numpy as np
    SHOT_DIR.mkdir(parents=True, exist_ok=True)
    for p in sys.argv[1:]:
        im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
        out = SHOT_DIR / f"标定_{Path(p).stem}.png"
        cv2.imencode(".png", overlay_targets(im))[1].tofile(str(out))
        print(out)
