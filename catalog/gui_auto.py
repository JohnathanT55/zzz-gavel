# -*- coding: utf-8 -*-
"""拍卖大亨助手 + 自动操作 / LLM 控制台。
功能分三块，互不冲突（12-07 用户要求）：
  ① 本地读屏分析（必开）：gui.py 原来的读屏 + 本地模型估值 / 规则建议
  ② LLM 辅助分析（可选）：三个决策点（选线索、提前竞拍、最终出价）勾了哪个，哪个就再让大模型判断一次，
     结论显示在「当前建议」蓝字行；自动点击关着时只给建议、你自己操作。大模型的决定都夹过硬约束；超时或失败用规则。
     （高级：也可以交给外部 agent，经 MCP 的 do_action）
  ③ 自动操作（可选）：自动点击 关闭 / 演练（不点，只把要点的位置画成截图）/ 自动点；
     每类动作开关：买线索、线索竞拍、最终出价、提前竞拍、自动循环（匹配/准备/下一步）
  可以 ①、①+③、①+②、①+②+③；没有 ① 的话 ② ③ 都没有输入。
  * 演练：不点，在游戏画面上要点的位置闪一个红圈（带序号），同时存一张画了圈的截图
  * 自动循环：选场 → 匹配 → 准备 → 对局中按建议操作 → 结算自动记录并学习 → 下一步 → 再匹配，打满 N 局停
  * 紧急停止：大红按钮 / 全局热键（默认 F8）/ 鼠标甩到屏幕左上角
启动：双击根目录「启动助手_自动.bat」。原来的 启动助手.bat 不受影响（仍然只读屏）。
"""
import json
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gui                        # noqa: E402
import live                       # noqa: E402
import actions                    # noqa: E402
from actions import Executor, plan_clue, plan_final, plan_preempt, MODE_NAME, KIND_NAME, DECIDERS, DECIDER_NAME   # noqa: E402
from autoloop import AutoLoop     # noqa: E402

STATE_FILE = HERE.parent / "实测日志" / "state_latest.json"
PREEMPT_COST = {"大众": {2: 30_000, 3: 20_000, 4: 10_000}, "新贵": {2: 150_000, 3: 100_000, 4: 50_000}}
FINAL_WAIT_SECS = 10      # 最终拍卖倒计时剩这么多秒以内才出价（auto_config 可用 final_wait_secs 改）
PROVIDER_NAME = {"": "自动", "anthropic": "Anthropic 接口", "openai": "OpenAI 兼容"}
REQ_POINTS = {"buy_clue": ("clue", "preempt"), "bid_clue": ("clue", "preempt"), "preempt": ("preempt", "clue"),
              "final_bid": ("final",)}
EFFORTS = ["low", "medium", "high"]

# ---------------------------------------------------------------------------
# 读屏循环里每一帧都留一份（执行前核对画面、自动循环判断界面用）
# ---------------------------------------------------------------------------
FRAME = {"img": None, "t": 0.0}
_orig_safe_step = live.safe_step


def _safe_step(pl, img, force=False):
    FRAME["img"], FRAME["t"] = img, time.time()
    rep = _orig_safe_step(pl, img, force)
    if rep is not None:
        rep["_frame"] = img
    return rep


live.safe_step = _safe_step       # gui.watch_loop 每次开始时 `from live import safe_step`，拿到的是这个


class AutoPanel:
    def __init__(self, app):
        self.app = app
        self.root = app.root
        self._grab = None
        self.ex = Executor(frame_fn=self.frame_fn, ocr_fn=self.ocr_fn, log=lambda d: self.post(("log", d)))
        self.cfg = self.ex.cfg
        self.llm = None
        self._sess_before = None          # 开始自动循环时把 ① 区场次改成循环场次，这里记原来的选项，停了改回
        self.loop = AutoLoop(self.ex, self.frame_fn, settle_cb=self.settle_cb, on_event=lambda s: self.post(("loop", s)))
        self.events = []
        self.pending = None           # 确认模式下等你点「执行」的计划
        self.last_rep = None
        self.game_no, self.in_game = 0, False
        self.settle_done_game = None
        self.running_plan = False
        self.inbox = __import__("queue").Queue()
        self._last_refusal = None
        self.last_settle = None
        self.agent_seen = {}          # 决策点 -> (局面 key, 第一次出现的时间)
        self.agent_acted = {}         # 决策点 -> agent 最近一次成功动作 / 明确表示不动的时间
        self.last_dry_shot = None
        self.stage_seen, self.continued, self.last_exec_t = {}, set(), 0.0
        self.peeked, self.peeking = set(), False
        self.ex.on_dry = lambda pts, plan, path: self.post(("dry", (pts, plan.desc, path)))
        self.ex.still_valid = self._still_valid
        from autosave import KeySaver
        self.saver = KeySaver()
        self._build()
        self._cfg_seen = self._cfg_mtime()
        import hotreload
        hotreload.snapshot()
        self.last_rep_t = 0.0
        self._start_action_server()
        if self.ex.is_stopped():        # 上次按的紧急停止只管那一次运行；重开助手就清掉，不用你再点「恢复」
            self.say(f"已清除上次的紧急停止（{self.ex.stop_reason or '上次运行'}）")
            self.ex.resume()
        orig_show = app.show

        def show(rep):
            orig_show(rep)
            try:
                self.on_rep(rep)
            except Exception as e:      # noqa: BLE001
                self.say(f"自动操作出错：{e!r}")
        app.show = show
        self.root.after(300, self.tick)

    # ------------------------------------------------------------------ 帧 / OCR
    def frame_fn(self):
        if time.time() - FRAME["t"] < 1.0 and FRAME["img"] is not None:
            return FRAME["img"], FRAME["t"]
        if self._grab is None:
            from capture import Grabber
            self._grab = Grabber()
        img, _ = self._grab.grab(refind=True)
        return img, time.time()

    def ocr_fn(self, crops):
        pl = self.app.make_pipeline()
        return pl.ocr.read_many(crops)

    # ------------------------------------------------------------------ 界面
    def _build(self):
        app = self.app
        Flow, Wrap = gui.Flow, gui.WrapLabel
        if self.cfg.get("embed", True) and getattr(app, "auto_bar", None) is not None:
            # 和读屏助手合成一个窗口：常用开关 + 当前自动决策放在「对局设置」下面一条，
            # 不常动的设置和操作日志放进下方分页
            self.win = self.root
            # 12-07 用户要求：功能切成三块，互不冲突 —— ① 本地读屏分析（必开）② LLM 辅助分析（可选）③ 自动操作（可选）
            app.header.config(text="① 本地读屏分析（必开：场次、角色、开始读屏）")
            llmbar, bar = app.llm_bar, app.auto_bar
            app.ctl.pack(fill="x", padx=6, pady=(0, 4), after=app.header)
            sett = app.add_tab("设置", padding=6, scroll=True)
            logtab = app.add_tab("操作日志", padding=4)
            self.root.title("拍卖大亨助手（读屏 + AI 决策 + 自动操作）")
        else:
            w = self.win = tk.Toplevel(self.root)
            w.title("自动操作 / AI 决策")
            w.attributes("-topmost", True)
            w.protocol("WM_DELETE_WINDOW", lambda: None)      # 不让误关；关主窗口一起退出
            llmbar, bar, sett, logtab = (ttk.Frame(w, padding=6) for _ in range(4))
            for x in (llmbar, bar, sett):
                x.pack(fill="x")
            logtab.pack(fill="both", expand=True)

        # ---- ② LLM 辅助分析条：开关 + 交给它判断的点。API 设置在「设置」分页
        llm = self.cfg.get("llm") or {}
        dec0 = self.cfg.get("decider", "rule")
        fl = Flow(llmbar)
        fl.pack(fill="x")
        self.v_llm_on = tk.BooleanVar(value=dec0 == "llm" or (dec0 == "agent" and bool(llm.get("enabled"))))
        fl.add(ttk.Checkbutton(fl, text="开启", variable=self.v_llm_on, command=self.on_llm))
        g = fl.group(gap=12)
        ttk.Label(g, text="让它判断").pack(side="left")
        self.v_llm_pts = {}
        for k, t in (("clue", "选线索"), ("preempt", "抢拍"), ("final", "最终出价")):
            v = tk.BooleanVar(value=bool((llm.get("points") or {}).get(k, True)))
            ttk.Checkbutton(g, text=t, variable=v, command=self.on_llm).pack(side="left", padx=(4, 0))
            self.v_llm_pts[k] = v
        self.v_llm_stat = tk.StringVar()
        Wrap(llmbar, textvariable=self.v_llm_stat, foreground="#888").pack(fill="x")

        # ---- ③ 自动操作条：总开关 / 紧急停止 / 自动循环 / 执行
        fl = Flow(bar)
        fl.pack(fill="x")
        g = fl.group()
        ttk.Label(g, text="自动点击").pack(side="left")
        if self.cfg.get("mode") == "confirm":        # 「确认后点」界面上去掉了（用户 12-06：没意义）：旧配置当成关闭
            self.cfg["mode"] = "off"
        self.v_mode = tk.StringVar(value=self.cfg.get("mode", "off"))
        for m in ("off", "dry", "auto"):
            ttk.Radiobutton(g, text=MODE_NAME[m], value=m, variable=self.v_mode, command=self.on_mode).pack(side="left", padx=(4, 0))
        fl.add(tk.Button(fl, text=f"紧急停止（{self.cfg.get('stop_hotkey', 'F8')}）", bg="#c0392b", fg="white",
                         font=(gui.FONT, 11, "bold"), command=lambda: self.ex.emergency_stop("按钮")), gap=12)
        fl.add(ttk.Button(fl, text="恢复", command=self.on_resume))
        lp = self.cfg.get("loop") or {}
        g = fl.group(gap=12)                       # 自动循环：场次 + 局数 + 开始按钮放一组，不会被拆开
        ttk.Label(g, text="循环").pack(side="left")
        self.v_lsess = tk.StringVar(value=lp.get("session", "大众"))
        ttk.Combobox(g, textvariable=self.v_lsess, values=["大众", "新贵", "富豪"], width=5, state="readonly").pack(side="left", padx=(4, 0))
        self.v_games = tk.IntVar(value=int(lp.get("max_games", 10)))
        ttk.Spinbox(g, from_=1, to=500, textvariable=self.v_games, width=4).pack(side="left", padx=(4, 0))
        ttk.Label(g, text="局").pack(side="left", padx=(2, 0))
        import json as _json
        try:
            names = sorted(x["name"] for x in _json.loads((HERE / "skills.json").read_text("utf-8")))
        except Exception:       # noqa: BLE001
            names = []
        ttk.Label(g, text="角色").pack(side="left", padx=(8, 0))
        self.v_lrole = tk.StringVar(value=lp.get("role") or "不换")
        cb = ttk.Combobox(g, textvariable=self.v_lrole, values=["不换", "推荐"] + names, width=7, state="readonly")
        cb.pack(side="left", padx=(4, 0)); cb.bind("<<ComboboxSelected>>", lambda e: self.save())
        self.btn_loop = ttk.Button(g, text="开始自动循环", command=self.toggle_loop, width=12)
        self.btn_loop.pack(side="left", padx=(6, 0))
        self.btn_exec = fl.add(ttk.Button(fl, text="执行", command=self.on_exec, state="disabled"), gap=12)
        self.btn_shot = fl.add(ttk.Button(fl, text="看演练截图", command=self.open_dry_shot, state="disabled"))
        self.v_stat = tk.StringVar()
        self.lb_stat = Wrap(bar, textvariable=self.v_stat, foreground="#c0392b")      # 只在紧急停止 / 热键失效时出现
        self.v_loop = tk.StringVar(value="自动循环：未运行")
        self.lb_loop = Wrap(bar, textvariable=self.v_loop, foreground="#1f618d")
        self.lb_loop.pack(fill="x")
        # 每个决策点「谁定的（规则 / LLM）、定了什么、会不会点」：放进「当前建议」里（LLM 开着、你自己操作时就看这一行）。
        # LLM 和自动操作都关着时它和上面的规则建议重复，藏起来（见 refresh_status）
        self.v_dec = tk.StringVar(value="（等待读屏）")
        self.lb_dec = Wrap(app.advice, textvariable=self.v_dec, font=(gui.FONT, 10, "bold"), foreground="#1f4e79")

        # ---- 自动设置分页
        def section(title):
            lf = ttk.LabelFrame(sett, text=title, style="Sec.TLabelframe", padding=(6, 2, 6, 4))
            lf.pack(fill="x", pady=(0, 6))
            f = Flow(lf)
            f.pack(fill="x")
            return lf, f

        lf, f = section("② LLM 辅助分析：大模型 API")
        from llm_advisor import default_model, load_key, load_env
        env = load_env()
        g = f.group()
        ttk.Label(g, text="服务商").pack(side="left")
        self.v_prov = tk.StringVar(value=PROVIDER_NAME.get(llm.get("provider") or "", "自动"))
        cb = ttk.Combobox(g, textvariable=self.v_prov, values=list(PROVIDER_NAME.values()), width=16, state="readonly")
        cb.pack(side="left", padx=(4, 0)); cb.bind("<<ComboboxSelected>>", lambda e: self.on_llm())
        g = f.group(gap=12)
        ttk.Label(g, text="接口地址").pack(side="left")
        self.v_base = tk.StringVar(value=llm.get("base_url") or "")
        e = ttk.Entry(g, textvariable=self.v_base, width=34)
        e.pack(side="left", padx=(4, 0)); e.bind("<FocusOut>", lambda ev: self.on_llm()); e.bind("<Return>", lambda ev: self.on_llm())
        g = f.group(gap=12)
        ttk.Label(g, text="API Key").pack(side="left")
        self.v_key = tk.StringVar(value=load_key())          # 存在根目录 .llm_key（不进 auto_config.json、不进日志）
        e = ttk.Entry(g, textvariable=self.v_key, width=24, show="•")
        e.pack(side="left", padx=(4, 0)); e.bind("<FocusOut>", lambda ev: self.on_key()); e.bind("<Return>", lambda ev: self.on_key())
        g = f.group(gap=12)
        ttk.Label(g, text="模型").pack(side="left")
        dm = llm.get("model") or env.get("MODEL") or ""     # 都没填就空着，等「从接口获取模型列表」
        self.v_model = tk.StringVar(value=dm)
        # 下拉不预置任何模型：只放当前在用的，其余点「从接口获取模型列表」从服务商接口拉（12-07 用户要求）
        self.cb_model = cb = ttk.Combobox(g, textvariable=self.v_model, width=24, values=[dm] if dm else [])
        cb.pack(side="left", padx=(4, 0)); cb.bind("<<ComboboxSelected>>", lambda e: self.on_llm())
        cb.bind("<FocusOut>", lambda e: self.on_llm()); cb.bind("<Return>", lambda e: self.on_llm())
        ttk.Button(g, text="从接口获取模型列表", command=self.fetch_models).pack(side="left", padx=(4, 0))
        g = f.group(gap=12)
        ttk.Label(g, text="思考").pack(side="left")
        self.v_effort = tk.StringVar(value=llm.get("effort", "low"))
        cb = ttk.Combobox(g, textvariable=self.v_effort, values=EFFORTS, width=7, state="readonly")
        cb.pack(side="left", padx=(4, 0)); cb.bind("<<ComboboxSelected>>", lambda e: self.on_llm())
        self.v_llm_note = tk.StringVar(value=(
            "接口地址、Key、模型留空就用根目录 .env 里的（现在 .env " + ("有" if env.get("API_KEY") else "没有") + " Key）。"
            "服务商选「自动」时：模型名以 claude 开头走 Anthropic 接口，其它（deepseek、qwen、gpt……）走 OpenAI 兼容接口。"
            "接口地址填到 /v1 为止（比如 https://api.deepseek.com/v1）。"))
        gui.WrapLabel(lf, textvariable=self.v_llm_note, foreground="#888").pack(fill="x")

        _, f = section("③ 自动操作：允许自动点哪些（只管点不点，不影响 LLM 给不给建议）")
        self.v_allow = {}
        for k in ("buy_clue", "bid_clue", "final_bid", "preempt", "loop", "continue", "peek", "takeover"):
            v = tk.BooleanVar(value=bool((self.cfg.get("allow") or {}).get(k)))
            f.add(ttk.Checkbutton(f, text=KIND_NAME[k].split("（")[0], variable=v, command=self.on_allow))
            self.v_allow[k] = v
        self.v_keep = tk.BooleanVar(value=bool(self.cfg.get("save_frames", True)))
        f.add(ttk.Checkbutton(f, text="存关键帧", variable=self.v_keep, command=self.on_allow), gap=12)

        pc = self.cfg.get("pad") or {}
        lf, f = section("③ 自动操作：输入方式")
        g = f.group()
        ttk.Label(g, text="怎么操作游戏").pack(side="left")
        self.v_backend = tk.StringVar(value=actions.BACKEND_NAME[self.cfg.get("input_backend", "mouse")])
        cb = ttk.Combobox(g, textvariable=self.v_backend, values=[actions.BACKEND_NAME[k] for k in actions.BACKENDS],
                          width=20, state="readonly")
        cb.pack(side="left", padx=(4, 0)); cb.bind("<<ComboboxSelected>>", lambda e: self.save())
        self.v_pad_fb = tk.BooleanVar(value=bool(pc.get("fallback_mouse", True)))
        f.add(ttk.Checkbutton(f, text="没有手柄键的动作用鼠标兜底", variable=self.v_pad_fb, command=self.save), gap=12)
        self.v_pad_try = tk.BooleanVar(value=pc.get("guessed", "mouse") == "try")
        f.add(ttk.Checkbutton(f, text="试用未验证的手柄键", variable=self.v_pad_try, command=self.save), gap=12)
        gui.WrapLabel(lf, text="手柄模式：游戏留在后台，用虚拟手柄按键，不动你的鼠标（要先运行过 测试虚拟手柄.bat 装驱动，助手要以管理员身份运行）。"
                               "未验证的键：匹配「准备」、研究站「下一步」、结算跳过、提前竞拍，默认仍用鼠标。",
                      foreground="#888").pack(fill="x")

        lp = self.cfg.get("loop") or {}
        _, f = section("③ 自动操作：自动循环（场次、局数、角色在上方「开始自动循环」旁边）")
        self.v_learn = tk.BooleanVar(value=bool(lp.get("learn", True)))
        f.add(ttk.Checkbutton(f, text="结算自动学习", variable=self.v_learn, command=self.save), gap=12)

        lf, f = section("高级：外部 agent（MCP）")
        self.v_agent = tk.BooleanVar(value=dec0 == "agent")
        f.add(ttk.Checkbutton(f, text="决策点交给外部 agent（Agent 通过 MCP 接管）", variable=self.v_agent, command=self.on_llm))
        gui.WrapLabel(lf, text="勾上后，上面 ② 勾了的点改由外部 agent 决定（优先于大模型 API），约 20 秒没动静就按本地规则。"
                               "不管谁定，出价都会被硬约束夹住（不超过放手价、不低于参考估值下限）。",
                      foreground="#888").pack(fill="x")

        # ---- 操作日志分页
        self.logbox = tk.Listbox(logtab, height=6, font=(gui.FONT, 9), activestyle="none")
        lsb = ttk.Scrollbar(logtab, orient="vertical", command=self.logbox.yview)
        lxs = ttk.Scrollbar(logtab, orient="horizontal", command=self.logbox.xview)
        self.logbox.configure(yscrollcommand=lsb.set, xscrollcommand=lxs.set)
        lsb.pack(side="right", fill="y")
        lxs.pack(side="bottom", fill="x")
        self.logbox.pack(fill="both", expand=True)
        self.refresh_status()

    def post(self, item):
        """其它线程 → Tk 线程（在 tick 里取出处理）。"""
        self.inbox.put(item)

    def _handle(self, item):
        kind, x = item
        if kind == "log":
            ev = x.get("event", "")
            if ev in ("executed", "dry_run", "aborted", "refused", "emergency_stop", "resume", "pad_fallback"):
                self.say(f"{x.get('time')} {ev} {x.get('desc', '')} {x.get('msg', '') or x.get('why', '')}")
        elif kind == "loop":
            self.v_loop.set("自动循环：" + x)
            self.say("循环：" + x)
            if not self.loop.running.is_set():
                self.btn_loop.config(text="开始自动循环")
                self._restore_session()
        elif kind == "msg":
            self.say(x)
        elif kind == "call":            # 别的线程（MCP 转发）要在界面线程里做的事
            x()
        elif kind == "dry":
            pts, desc, path = x
            self.last_dry_shot = path
            self.btn_shot.config(state="normal")
            self.show_marks(pts)
        self.refresh_status()

    def show_marks(self, pts, ms=4000):
        """演练：在游戏画面上要点的地方闪红圈（带第几下），几秒后消失；圈是透明穿透的，不挡你点。"""
        import ctypes
        size = 96
        key = "#010203"
        for x, y, n in pts:
            w = tk.Toplevel(self.root)
            w.overrideredirect(True)
            w.attributes("-topmost", True)
            w.configure(bg=key)
            w.attributes("-transparentcolor", key)
            w.geometry(f"{size}x{size}+{int(x) - size // 2}+{int(y) - size // 2}")
            c = tk.Canvas(w, width=size, height=size, bg=key, highlightthickness=0)
            c.pack()
            c.create_oval(10, 10, size - 10, size - 10, outline="#ff2a2a", width=6)
            c.create_text(size // 2, size // 2, text=str(n), fill="#ff2a2a", font=(gui.FONT, 20, "bold"))
            try:
                w.update_idletasks()
                h = ctypes.windll.user32.GetParent(w.winfo_id())
                ex = ctypes.windll.user32.GetWindowLongW(h, -20)
                ctypes.windll.user32.SetWindowLongW(h, -20, ex | 0x80000 | 0x20)     # WS_EX_LAYERED | WS_EX_TRANSPARENT：鼠标穿透
            except Exception:
                pass
            w.after(ms, w.destroy)

    def open_dry_shot(self):
        import os
        if self.last_dry_shot and Path(self.last_dry_shot).exists():
            os.startfile(str(self.last_dry_shot))

    def say(self, s):
        self.logbox.insert(0, s)
        if self.logbox.size() > 200:
            self.logbox.delete(200, "end")

    def refresh_status(self):
        st = self.ex.status()
        parts = []
        if st["stopped"]:
            parts.append(f"⛔ 已紧急停止 {st['stop_reason']}（点「恢复」继续）")
        if st["hotkey_error"]:
            parts.append(f"热键不可用：{st['hotkey_error']}")
        s = " ｜ ".join(parts)
        if s != self.v_stat.get():
            self.v_stat.set(s)
            if s and not self.lb_stat.winfo_ismapped():
                self.lb_stat.pack(fill="x", before=self.lb_loop)
            elif not s:
                self.lb_stat.pack_forget()
        # ② LLM 条的状态行 + 「当前建议」里的决策行
        llm_on, agent = bool(self.v_llm_on.get()), bool(self.v_agent.get())
        mode = self.cfg.get("mode", "off")
        reading = bool(self.app.worker and self.app.worker.is_alive())
        if agent:
            t = "决策点交给外部 agent（MCP）（在「设置」→ 高级）。"
        elif not llm_on:
            t = "关：只用本地模型的建议。打开后大模型在本地读屏分析的结果上再判断一次，结论显示在「当前建议」蓝字行。"
        else:
            m = (self.cfg.get("llm") or {}).get("model") or "默认模型"
            t = f"开：{m}（API 在「设置」分页）。勾了的点由它判断，没勾的用本地规则；出价都被硬约束夹住。"
        if (llm_on or agent) and not reading:
            t += " 还没开始读屏：LLM 只在本地读屏分析的结果上工作，先点「开始读屏」。"
        elif (llm_on or agent) and mode == "off":
            t += " 自动点击关着：只给建议，你自己在游戏里操作。"
        if t != self.v_llm_stat.get():
            self.v_llm_stat.set(t)
        show = llm_on or agent or mode != "off"
        if show and not self.lb_dec.winfo_manager():
            self.lb_dec.pack(fill="x", pady=(4, 0), before=self.app.settle_bar)
        elif not show and self.lb_dec.winfo_manager():
            self.lb_dec.pack_forget()

    # ------------------------------------------------------------------ 开关
    def save(self):
        self.cfg["allow"] = {k: v.get() for k, v in self.v_allow.items()}
        self.cfg["save_frames"] = bool(self.v_keep.get())
        # 三块互不冲突：LLM 开关只管「谁给建议」，自动点击只管「点不点」；decider 由开关推出来（旧配置字段照旧写，MCP / 日志在用）
        dec = "agent" if self.v_agent.get() else "llm" if self.v_llm_on.get() else "rule"
        self.cfg["decider"] = dec
        self.cfg["input_backend"] = {v: k for k, v in actions.BACKEND_NAME.items()}.get(self.v_backend.get(), "mouse")
        self.cfg.setdefault("pad", {}).update(fallback_mouse=bool(self.v_pad_fb.get()),
                                             guessed="try" if self.v_pad_try.get() else "mouse")
        prov = {v: k for k, v in PROVIDER_NAME.items()}.get(self.v_prov.get(), "")
        self.cfg.setdefault("llm", {}).update(enabled=bool(self.v_llm_on.get()), provider=prov, model=self.v_model.get().strip(),
                                             base_url=self.v_base.get().strip(),
                                             effort=self.v_effort.get(), points={k: v.get() for k, v in self.v_llm_pts.items()})
        self.cfg.setdefault("loop", {}).update(session=self.v_lsess.get(), max_games=int(self.v_games.get()),
                                              learn=self.v_learn.get(),
                                              role="" if self.v_lrole.get() == "不换" else self.v_lrole.get())
        actions.save_config(self.cfg)
        self._cfg_seen = self._cfg_mtime()        # 自己存的不算「外部修改」

    # ------------------------------------------------------------------ 热更新（12-07 用户要求：改设置 / 改代码不用每次重启）
    @staticmethod
    def _cfg_mtime():
        try:
            return actions.CONFIG_FILE.stat().st_mtime
        except OSError:
            return None

    def _cfg_to_vars(self):
        """auto_config.json 被外部改了：把界面上的开关同步成文件里的值（不然下次你点任何开关，save() 会把外部改动写回去）。"""
        c = self.cfg
        for k, v in self.v_allow.items():
            v.set(bool((c.get("allow") or {}).get(k)))
        self.v_keep.set(bool(c.get("save_frames", True)))
        dec = c.get("decider", "rule")
        self.v_agent.set(dec == "agent")
        self.v_llm_on.set(dec == "llm" or (dec == "agent" and bool((c.get("llm") or {}).get("enabled"))))
        self.v_backend.set(actions.BACKEND_NAME.get(c.get("input_backend", "mouse"), self.v_backend.get()))
        pc = c.get("pad") or {}
        self.v_pad_fb.set(bool(pc.get("fallback_mouse", True)))
        self.v_pad_try.set(pc.get("guessed", "mouse") == "try")
        llm = c.get("llm") or {}
        self.v_prov.set(PROVIDER_NAME.get(llm.get("provider") or "", "自动"))
        if llm.get("model"):
            self.v_model.set(llm["model"])
        self.v_base.set(llm.get("base_url") or "")
        self.v_effort.set(llm.get("effort", "low"))
        for k, v in self.v_llm_pts.items():
            v.set(bool((llm.get("points") or {}).get(k, True)))
        lp = c.get("loop") or {}
        self.v_lsess.set(lp.get("session", self.v_lsess.get()))
        self.v_games.set(int(lp.get("max_games", self.v_games.get())))
        self.v_learn.set(bool(lp.get("learn", True)))
        self.v_lrole.set(lp.get("role") or "不换")

    def _hot_tick(self):
        now = time.time()
        if now - getattr(self, "_hot_t", 0.0) < 1.5:
            return
        self._hot_t = now
        # 1) 设置：auto_config.json 被别的程序（Claude / 手动编辑）改了 → 读进来，界面开关跟着变
        m = self._cfg_mtime()
        if m is not None and m != getattr(self, "_cfg_seen", None):
            first = getattr(self, "_cfg_seen", None) is None
            self._cfg_seen = m
            if not first:
                try:
                    new = actions.load_config()
                except Exception as e:      # noqa: BLE001  写到一半 / JSON 坏了：下次再读
                    self._cfg_seen = None
                    self.say(f"auto_config.json 读不了（{e!r}），先用原来的设置")
                    new = None
                if new:
                    old_llm = json.dumps(self.cfg.get("llm"), sort_keys=True, default=str)
                    self.cfg.update(new)
                    self._cfg_to_vars()
                    if json.dumps(self.cfg.get("llm"), sort_keys=True, default=str) != old_llm:
                        self.llm = None
                    self.say(f"{time.strftime('%H:%M:%S')} auto_config.json 有外部修改：已载入，界面开关已同步")
        # 2) 代码：catalog 里的 .py 改了 → 两局之间重新加载（对局中先记着，打完再换）
        import hotreload
        ch = hotreload.changed()
        if not ch:
            return
        if self.in_game or self.running_plan:
            if getattr(self, "_hot_wait", None) != tuple(ch):
                self._hot_wait = tuple(ch)
                self.say(f"检测到代码更新（{'、'.join(ch)}），这局打完再加载")
            return
        ok, bad = hotreload.reload_changed([self, self.app], ch)
        self._hot_wait = None
        if "llm_advisor" in ch:
            self.llm = None
        for s in ok:
            self.say(f"{time.strftime('%H:%M:%S')} 热更新：{s}")
        for s in bad:
            self.say(f"{time.strftime('%H:%M:%S')} 热更新失败：{s}")

    def on_mode(self):
        m = self.v_mode.get()
        if m in ("confirm", "auto"):
            from capture import find_game_hwnd
            hwnd = find_game_hwnd()
            warn = ""
            if hwnd and actions.game_is_elevated(hwnd) and not actions.is_admin():
                warn = "\n\n⚠ 游戏是以管理员身份运行的，助手不是：系统会拦下模拟点击。请关掉助手，右键「启动助手_自动.bat」→ 以管理员身份运行。"
            ok = messagebox.askyesno(
                "打开自动点击", f"切到「{MODE_NAME[m]}」后，助手会在游戏里点击鼠标。\n"
                f"随时按 {self.cfg.get('stop_hotkey', 'F8')}、点红色「紧急停止」、或把鼠标甩到屏幕左上角来停。\n"
                "游戏运营方一般不允许自动化操作，有账号风险，请自行判断。" + warn + "\n\n确定打开？", parent=self.win)
            if not ok:
                self.v_mode.set(self.cfg.get("mode", "off"))
                return
        self.cfg["mode"] = m
        self.save()
        if m == "off" and self.loop.running.is_set():
            self.loop.stop("总开关不是「自动点」或「演练」")
        self.refresh_status()

    def on_allow(self):
        self.save()

    def on_llm(self):
        self.save()
        self.llm = None            # 下次用新设置重建

    def on_key(self):
        from llm_advisor import save_key
        save_key(self.v_key.get().strip())
        self.llm = None

    def fetch_models(self):
        """按当前服务商 / 接口地址 / Key 拉模型列表（OpenAI 兼容：GET {地址}/models；Anthropic：GET /v1/models）。"""
        from llm_advisor import list_models
        self.on_key()
        self.on_llm()
        llm = self.cfg.get("llm") or {}
        self.v_llm_note.set("正在从接口获取模型列表……")

        def job():
            try:
                ids = list_models(llm.get("provider") or None, llm.get("base_url") or None, llm.get("model") or None)
                msg = f"接口返回 {len(ids)} 个模型，在「模型」下拉里选。"

                def apply():
                    self.cb_model.config(values=ids or [self.v_model.get()])
                    self.v_llm_note.set(msg)
                self.post(("call", apply))
            except Exception as e:      # noqa: BLE001
                self.post(("call", lambda e=e: self.v_llm_note.set(f"获取模型列表失败：{e}")))
        threading.Thread(target=job, daemon=True).start()

    def on_resume(self):
        self.ex.resume()
        self.refresh_status()

    def toggle_loop(self):
        if self.loop.running.is_set():
            self.loop.stop("手动停止")
            self.btn_loop.config(text="开始自动循环")
            if self.app.pl is not None:
                self.app.pl.auto_log = True
            self._restore_session()
            return
        if self.cfg.get("mode") not in ("auto", "dry"):
            messagebox.showinfo("自动循环", "先把 ③ 自动操作的「自动点击」切到「自动点」（或「演练」看看会点哪里）。", parent=self.win)
            return
        self.save()
        if self.ex.is_stopped():        # 点「开始自动循环」就表示要继续：顺便解除紧急停止
            self.say(f"开始自动循环：解除紧急停止（{self.ex.stop_reason}）")
            self.ex.resume()
        # 读屏的「场次」要和循环打的场次一致（12-06：上方场次停在「大众」、循环打新贵 → 整局按大众估值和步长，
        # 新贵估值算成 30 万、出价目标 34 万）。12-07 用户要求：上方是「自动」也改成循环场次——循环自己选场，
        # 场次是确定的，不用等大厅/线索价去认（认出来之前会按大众算）。循环停了再改回原来的选项。
        sess = self.v_lsess.get()
        vs = getattr(self.app, "v_session", None)
        if vs is not None and vs.get() != sess:
            self.say(f"开始自动循环：读屏场次从 {vs.get()} 改成 {sess}（和循环一致，停止循环后改回）")
            if self._sess_before is None:
                self._sess_before = vs.get()
            vs.set(sess)
        if not (self.app.worker and self.app.worker.is_alive()):
            self.app.toggle()           # 顺便开始读屏
        try:
            self.app.on_session()
        except Exception:               # noqa: BLE001
            pass
        self.loop.start()
        self.btn_loop.config(text="停止自动循环")

    def _restore_session(self):
        """自动循环停了：① 区场次改回开始循环前的选项（比如「自动」）。"""
        old, self._sess_before = self._sess_before, None
        vs = getattr(self.app, "v_session", None)
        if old is None or vs is None or vs.get() == old:
            return
        self.say(f"自动循环已停：读屏场次改回 {old}")
        vs.set(old)
        try:
            self.app.on_session()
        except Exception:               # noqa: BLE001
            pass

    # ------------------------------------------------------------------ 对局中：每帧
    def _game_tag(self, rep):
        ph = rep.get("phase")
        if ph in ("round", "final") and not self.in_game:
            self.in_game = True
            self.game_no += 1
            self.ex.done_keys = {k for k in self.ex.done_keys if not k.startswith(f"g{self.game_no - 1}|")}
        elif ph in ("settle", "lobby"):
            self.in_game = False
        return f"g{self.game_no}"

    def _advisor(self):
        if self.llm is None:
            from llm_advisor import AsyncAdvisor
            self.llm = AsyncAdvisor(self.cfg.get("llm") or {})
        return self.llm

    def _decide(self, point, key, rep, rule, extra=None):
        """返回 (决定, 来源, 说明)。决定为 None 表示还在等 LLM。"""
        llm = self.cfg.get("llm") or {}
        dec = self.cfg.get("decider", "rule")
        if dec == "rule" or not (llm.get("points") or {}).get(point, True):
            return rule, "规则", ""
        if dec == "agent":
            seen = self.agent_seen.get(point)
            if not seen or seen[0] != key:
                seen = self.agent_seen[point] = (key, time.time())
            if self.agent_acted.get(point, 0) >= seen[1]:
                return None, "agent", "外部 agent 已处理这一步"
            left = float(self.cfg.get("agent_timeout", 20)) - (time.time() - seen[1])
            if left > 0:
                return None, "agent", f"等外部 agent（MCP）决定，{left:.0f} 秒后没动静就按规则。规则建议：{(rule or {}).get('reason', '')}"
            return rule, "规则", "外部 agent 没回应，按规则"
        a = self._advisor()
        a.submit(point, key, rep, extra)
        st, r = a.result(point, key)
        if st == "done":
            d = r["decision"]
            g = f"（硬约束：{'；'.join(d['guard'])}）" if d.get("guard") else ""
            return d, "LLM", f"LLM {r['ms']:,} ms：{d.get('reason', '')}{g}"
        if st in ("pending", "none") and point == "final":
            reuse = self._reuse_final(a, key, rep, extra)
            if reuse:
                return reuse
        if st == "pending":
            if self.cfg.get("mode") == "auto" and llm.get("wait_llm_in_auto", True):
                return None, "LLM", "等 LLM 回复……"
            return rule, "规则", "LLM 还没回复，先显示规则建议"
        why = (r or {}).get("error") or a.error or st
        return rule, "规则", f"LLM 不可用（{why}），用规则"

    def _reuse_final(self, a, key, rep, extra):
        """最终拍卖里对手 1~2 秒就加一次价，LLM 要 3~5 秒：等它答完局面早变了。上一手的回答仍然成立就直接用：
        要出的价仍高于现在的最高价（再过一遍硬约束）就照出；上一手说停手、现在价更高，那也继续停手。"""
        prev = a.last_done.get("final")
        if not prev or prev[0][0] != key[0]:          # 不是本局的
            return None
        from llm_advisor import guard
        pd = prev[1]["decision"]
        f = rep.get("final") or {}
        cur = max((f.get("bids") or [0]) + [0])
        prev_cur = max(list(prev[0][1] or [0]) + [0])
        if pd.get("action") == "bid" and isinstance(pd.get("target"), int) and pd["target"] > cur and f.get("my_row") != 0:
            d = guard("final", {k: v for k, v in pd.items() if k != "guard"}, rep, extra)
            if d.get("action") == "bid":
                return d, "LLM", f"沿用 LLM 上一手的决定（当时最高 {prev_cur:,}，现在 {cur:,}）：{d.get('reason', '')}"
        # LLM 给了「这局最多跟到」max_bid：没轮到它重新回答前，价格还没到这条线就直接点「最低出价」跟一手（不等 3~5 秒）
        mx = pd.get("max_bid")
        steps = (extra or {}).get("steps") or (20_000, 100_000)
        if (pd.get("action") in ("bid", "hold") and isinstance(mx, int) and f.get("my_row") != 0
                and (f.get("bids_left") or 0) > 0 and cur + steps[0] <= mx):
            from decision import bid_jump
            left = f.get("bids_left") or 0
            tgt = bid_jump(cur, mx, left, steps[0], f.get("min_bid") or 0)   # 只有 5 次：按剩余次数摊开，最后一次直接到 max_bid
            d = guard("final", {"action": "bid", "target": tgt, "max_bid": mx, "confidence": pd.get("confidence"),
                                "reason": f"LLM 说这局最多跟到 {mx:,}，现在最高 {cur:,}，剩 {left} 次：跟到 {tgt:,}"}, rep, extra)
            if d.get("action") == "bid":
                return d, "LLM", d["reason"]
        if pd.get("action") == "stop" and cur >= prev_cur:
            return pd, "LLM", f"LLM 在最高价 {prev_cur:,} 时已决定停手，现在 {cur:,} 更高，继续停手"
        return None

    def on_rep(self, rep):
        # 读屏算出的参考估值和游戏显示的对不上：多半是揭示动画 / 技能横幅那一两帧，板面还没读稳。
        # 先等（最多 3 帧 ≈ 1.5 秒），稳了再决定；一直对不上就照常决定（可能是我们读错了一块，等也没用）。
        rc = rep.get("ref_check") or {}
        if rep.get("phase") in ("round", "final") and rc.get("ok") is False:
            self.ref_bad = getattr(self, "ref_bad", 0) + 1
            if self.ref_bad <= 3:
                rep["unstable"] = (f"读屏算的参考估值 {rc['ours'][0]:,}~{rc['ours'][1]:,} 和游戏显示的 "
                                   f"{rc['game'][0]:,}~{rc['game'][1]:,} 对不上，多半是动画帧，等下一帧")
        else:
            self.ref_bad = 0
        fin = rep.get("final") or {}
        if rep.get("phase") == "final" and not rep.get("unstable") and fin.get("my_row") is None:
            # 出价表没读全（12-06 有一帧读成 [0, 72000, 0, 0]、找不到我那行）：按这种读数出价会出错，等下一帧
            self.ref_bad = getattr(self, "ref_bad", 0) + 1
            rep["unstable"] = "最终拍卖出价表没读全（找不到我那一行），多半是动画帧，等下一帧"
        self.publish(rep)
        self.last_rep = rep
        self.last_rep_t = time.time()
        ph = rep.get("phase")
        tag = self._game_tag(rep)
        if self.cfg.get("save_frames", True):
            try:
                for f in self.saver.on_rep(rep, self.game_no, self.in_game):
                    if f.parent.name in ("头像待标注", "未整理图片") and not f.stem.endswith("_整帧"):
                        self.say(f"{time.strftime('%H:%M:%S')} 存了待你确认的{'头像' if f.parent.name == '头像待标注' else '新线索卡'}：{f.name}")
            except Exception as e:      # noqa: BLE001
                self.say(f"存截图出错：{e!r}")
        if self.loop.running.is_set() and self.app.pl is not None:
            self.app.pl.auto_log = False          # 自动循环自己记结算（带学习），不要重复记
        if ph == "settle":
            self.last_settle = rep
            if not rep.get("pending"):
                self.v_dec.set(f"结算：盲盒 {rep.get('box_value')}，成交 {rep.get('paid')}")
        if ph in ("round", "final") and rep.get("skipped") == "「已有线索」面板开着":
            self._watch_log_panel(rep)
            ph = None
        if ph not in ("round", "final") or self.peeking:
            self.pending = None
            self.btn_exec.config(state="disabled")
            return
        if rep.get("unstable"):
            self.v_dec.set(f"先不动：{rep['unstable']}（第 {self.ref_bad} 帧）")
            self.pending = None
            self.btn_exec.config(state="disabled")
            return
        session = rep.get("session") or "大众"
        rnd = (rep.get("reason") or {}).get("round")
        lines, plan = [], None
        resolved = True               # 本界面的决定都已经有了（没有在等 LLM / agent）
        if ph == "round":
            # 提前竞拍（第 2 回合起，每回合问一次）
            pre = self._preempt_rule(rep)
            if pre is not None:
                d, src, note = self._decide("preempt", (tag, rnd), rep, pre, {"rule_preempt": pre, "preempt_cost": pre.get("cost")})
                lines.append(f"提前竞拍［{src}］：{'抢' if d and d.get('preempt') else '不抢' if d else '…'}  {note or pre.get('reason') or '；'.join(pre.get('reasons', []))}")
                resolved = resolved and d is not None
                if d and d.get("preempt") and (self.cfg.get("allow") or {}).get("preempt"):
                    plan = plan_preempt(rep, {**d, "cost": pre.get("cost")}, source=src, game_tag=tag)
            wait0 = self.__dict__.setdefault("_role_wait", {}).setdefault((tag, rnd), time.time())
            if plan is None and rep.get("clue_plan") and rep.get("role_src") == "未识别" and time.time() - wait0 < 4:
                # 最多等 4 秒（12-06 佩洛伊斯整局没认出角色，一直等、一条免费线索都没拿）
                # 每局开头 1~2 秒头像还没认出我的角色：这时问 LLM 会按「角色未识别」回答，而且同一局面只问一次（12-05 五局第 1 回合都这样）
                lines.append("选线索：等头像认出我的角色（1~2 秒）再决定")
                resolved = False
            elif plan is None and rep.get("clue_plan"):
                cards = tuple((c.get("i"), c.get("text"), c.get("price"), c.get("leader"), c.get("status")) for c in rep.get("cards") or [])
                rule = rep["clue_plan"]
                d, src, note = self._decide("clue", (tag, rnd, cards), rep, rule)
                resolved = resolved and d is not None
                lines.append(f"选线索［{src}］：{(d or {}).get('action', '…')} {('卡' + str(d['card'])) if d and d.get('card') else ''} "
                             f"{note or rule.get('reason', '')}")
                if d:
                    plan = plan_clue(rep, d, source=src, game_tag=tag)
        else:
            from decision import STEPS
            f = rep.get("final") or {}
            rule = rep.get("advice") or {}
            steps = STEPS.get(session) or (tuple(f["steps"]) if f.get("steps") else None)   # 新贵场：读屏从加价按钮上读的
            key = (tag, tuple(f.get("bids") or []), f.get("bids_left"), f.get("my_row"))
            # 本局最终拍卖的出价过程（给 AI 看对手加价的速度和幅度）
            hist = self.bid_hist if getattr(self, "bid_hist_tag", None) == tag else []
            self.bid_hist_tag, self.bid_hist = tag, hist
            if not hist or hist[-1]["bids"] != list(f.get("bids") or []):
                t0 = hist[0]["_t"] if hist else time.time()
                hist.append({"_t": time.time(), "t": round(time.time() - t0, 1), "bids": list(f.get("bids") or []),
                             "my_row": f.get("my_row"), "my_bids_left": f.get("bids_left")})
            bh = [{k: v for k, v in h.items() if k != "_t"} for h in hist[-12:]]
            d, src, note = self._decide("final", key, rep, rule, {"steps": steps, "bid_history": bh})
            tgt = d.get("target") if d else None
            lines.append(f"最终出价［{src}］：{(d or {}).get('action', '…')} {tgt:,} " if isinstance(tgt, int) else
                         f"最终出价［{src}］：{(d or {}).get('action', '…')} ")
            lines[-1] += note or rule.get("reason", "")
            secs = f.get("secs")
            wait_s = int(self.cfg.get("final_wait_secs", FINAL_WAIT_SECS))
            if (d and d.get("action") in ("bid", "push") and isinstance(secs, int) and secs > wait_s
                    and not (f.get("bids_left") == 1)):
                # 倒计时 30 秒、最后几秒有人出价会拉回约 5 秒：早出价只会抬价、白用次数。
                # 前期先看对手，剩 ≤ wait_s 秒再出手（留出我们 1~5 秒的反应时间）。决定保留，到点直接用。
                lines.append(f"倒计时还剩 {secs} 秒：先看对手，剩 {wait_s} 秒内再出手")
            elif d and steps and self._just_bid(tag, f):
                # 12-06 19:44/20:10：刚出的价还没进出价表（出价次数先减了）那几帧又规划了一手，同样的价出两次
                lines.append("刚出过价，等它进出价表再决定下一手")
            elif d and steps:
                plan = plan_final(rep, d, steps, rule.get("walkaway"), source=src, game_tag=tag)
                if plan is not None:
                    plan._pre_bids = tuple(f.get("bids") or [])
            elif d and not steps:
                lines.append(f"{session}场加价按钮步长没标定，不自动出价")
        mode = self.cfg.get("mode", "off")
        if plan:
            lines.append(f"→ {'将执行' if mode in ('auto', 'dry') else '可执行' if mode == 'confirm' else '（自动点击关着：只给建议，你自己点）'}：{plan.desc}")
        self.v_dec.set("\n".join(lines))
        self.pending = plan if mode == "confirm" else None
        self.btn_exec.config(state="normal" if self.pending and plan.key not in self.ex.done_keys else "disabled")
        if (plan and mode in ("auto", "dry") and plan.key not in self.ex.done_keys and not self.running_plan
                and (self.cfg.get("allow") or {}).get(plan.kind)):
            self.run_plan(plan, tag, session, rep.get("_frame"), confirmed=True)
        elif ph == "round" and resolved and (plan is None or plan.key in self.ex.done_keys):
            self._maybe_continue(rep, tag, rnd, session, mode)

    @staticmethod
    def _stage(rep):
        ch = [c.get("channel") for c in rep.get("cards") or [] if c.get("status") != "hidden"]
        if not ch:
            return None
        if "BID" in ch:
            return "bid"
        if "BUY" in ch:
            return "buy"
        if all(c == "GIVEN" for c in ch):
            return "given"
        return None

    def _maybe_continue(self, rep, tag, rnd, session, mode):
        """线索购买 / 线索公示界面：该做的都做完了就点右下「继续」，不等倒计时。每个界面只点一次。"""
        st = self._stage(rep)
        if st not in ("buy", "given") or mode not in ("auto", "dry") or self.running_plan:
            return
        if not isinstance(rnd, int):        # 最终拍卖前一两帧回合号读成 final：别点「继续」（12-06 点过两次，被阶段核对拦下）
            return
        ck = (tag, rnd, st)
        now = time.time()
        if self.stage_seen.get("k") != ck:
            self.stage_seen = {"k": ck, "t": now}
        if now - self.stage_seen["t"] < 1.2 or now - self.last_exec_t < 1.5:
            return
        # 公示界面：先点开「已有线索」读技能给的信息（只在记录里的：卡芙卡 Z 件数、艾莲收藏纪念件数、薇薇安偷到的线索……）
        if mode == "auto" and (self.cfg.get("allow") or {}).get("peek", True):
            if st == "given" and (tag, rnd) not in self.peeked and self._want_peek():
                self.peeked.add((tag, rnd))
                self._peek_log(tag, rnd, session)
                return
            # 薇薇安：第 2、3 回合个人线索选购结束后偷，偷到的和公共线索一起出现（用户 12-06 确认），上面公示界面这次就能读到
        if not (self.cfg.get("allow") or {}).get("continue", True):
            return
        if ck in self.continued:
            return
        self.continued.add(ck)
        from actions import Plan, Step
        p = Plan("continue", f"{tag}|r{rnd}|{st}|continue", f"第 {rnd} 回合{'线索购买' if st == 'buy' else '线索公示'}：处理完了，点「继续」",
                 [Step("click", "continue", note="继续")], phase="round", source="规则")
        self.run_plan(p, tag, session, rep.get("_frame"), confirmed=True)

    PEEK_ROLES = ("卡芙卡", "艾莲", "薇薇安", "叶瞬光", "妮可", "南宫羽")

    def _role(self):
        pl = self.app.pl
        return getattr(pl, "role", None) if pl is not None else None

    def _want_peek(self):
        return self._role() in self.PEEK_ROLES or bool(self.cfg.get("peek_all_roles"))

    def _close_log_panel(self, tag, session, why):
        """关「已有线索」面板：点面板外的空白处（用户 12-06：点面板以外任意处就关；比点右上 × 安全，× 旁边是退出按钮）。"""
        from actions import Plan, Step
        from live import clue_log_open
        for i in range(3):
            c = Plan("peek", f"{tag}|close|{time.time():.1f}", f"关掉「已有线索」面板（{why}）",
                     [Step("click", "dismiss", note="面板外空白处")], phase=None, source="规则")
            self.ex.execute(c, game_tag=tag, session=session, confirmed=True)
            time.sleep(0.5)
            now = self.ex._frame(newer_than=time.time() - 0.05, wait=0.5)
            if now is not None and not clue_log_open(now):
                return True
        return False

    def _watch_log_panel(self, rep):
        """兜底：读屏发现「已有线索」面板开着、又不是我们正在看 → 关掉（12-06 薇薇安：面板晾了 2 分钟，后面的线索卡都没读到）。"""
        if self.peeking or self.running_plan or self.cfg.get("mode") != "auto":
            return
        if time.time() - getattr(self, "_last_panel_close", 0) < 3:
            return
        self._last_panel_close = time.time()
        tag, session = self._game_tag(rep), rep.get("session") or "大众"
        self.running_plan = True

        def job():
            try:
                ok = self._close_log_panel(tag, session, "兜底")
                self.post(("msg", f"{time.strftime('%H:%M:%S')} 「已有线索」面板开着挡住画面，{'已关掉' if ok else '没关掉'}"))
            finally:
                self.last_exec_t = time.time()
                self.running_plan = False
        threading.Thread(target=job, daemon=True).start()

    def _peek_log(self, tag, rnd, session, when="公示"):
        """点开「已有线索」→ 等面板出来抓一帧交给读屏线程解析 → 点面板外关掉。读屏线程看到面板开着会跳过这几帧。"""
        from actions import Plan, Step
        pl = self.app.pl
        self.running_plan = True
        self.peeking = True
        final = rnd == "final"

        def job():
            msg = ""
            try:
                p = Plan("peek", f"{tag}|r{rnd}|{when}|peek",
                         f"{'最终拍卖' if final else f'第 {rnd} 回合{when}'}：点开「已有线索」看技能信息",
                         [Step("click", "clue_log_final" if final else "clue_log", note="已有线索")],
                         phase="final" if final else "round", source="规则")
                r = self.ex.execute(p, game_tag=tag, session=session, confirmed=True)
                if not r.get("ok"):
                    msg = f"没点开：{r.get('msg')}"
                    return
                t_click = time.time()
                from live import clue_log_open
                img = None
                while time.time() - t_click < 2.5:
                    img = self.ex._frame(newer_than=time.time() - 0.05, wait=0.5)
                    if img is not None and clue_log_open(img):
                        time.sleep(0.25)            # 条目是逐条滑入的：再等一下抓稳定的一帧
                        img2 = self.ex._frame(newer_than=time.time() - 0.05, wait=0.5)
                        if img2 is not None and clue_log_open(img2):
                            img = img2              # 第二帧没认出来（页签颜色在闪）就用第一帧，别当成没打开、把面板晾着
                        break
                    time.sleep(0.15)
                if img is None or not clue_log_open(img):
                    msg = "面板没出来"
                    time.sleep(0.4)                 # 慢一拍才出来的话也要关掉，别晾着
                    late = self.ex._frame(newer_than=time.time() - 0.05, wait=0.5)
                    if late is not None and clue_log_open(late):
                        msg = "面板出来晚了，没读，已关掉" if self._close_log_panel(tag, session, "出来晚了") else "面板出来晚了，没关掉"
                    return
                from live import clue_log_tab
                if clue_log_tab(img) == "表格":
                    # 面板停在「表格」页（12-06 新贵）：点「记录」页签切过去再读
                    sw = Plan("peek", f"{tag}|r{rnd}|{when}|rectab", "「已有线索」面板在「表格」页：切到「记录」",
                              [Step("click", "clue_log_rec_tab", note="记录页签")], phase="final" if final else "round", source="规则")
                    self.ex.execute(sw, game_tag=tag, session=session, confirmed=True)
                    t_sw = time.time()
                    while time.time() - t_sw < 2.0:
                        time.sleep(0.3)
                        img3 = self.ex._frame(newer_than=time.time() - 0.05, wait=0.5)
                        if img3 is not None and clue_log_tab(img3) == "记录":
                            time.sleep(0.25)
                            img4 = self.ex._frame(newer_than=time.time() - 0.05, wait=0.5)
                            img = img4 if img4 is not None and clue_log_tab(img4) == "记录" else img3
                            break
                if pl is not None:
                    pl.pending_log = img
                try:                                # 存一张面板截图，方便核对技能信息（如薇薇安偷到的线索）读得对不对
                    import cv2
                    from pathlib import Path
                    d = Path(__file__).resolve().parent.parent / "实测截图" / "线索记录" / time.strftime("%Y%m%d")
                    d.mkdir(parents=True, exist_ok=True)
                    role = (pl.role if pl is not None else None) or "未知"
                    cv2.imencode(".jpg", img)[1].tofile(str(d / f"{time.strftime('%H%M%S')}_{role}_r{rnd}.jpg"))
                except Exception:           # noqa: BLE001
                    pass
                msg = "已读线索记录" if self._close_log_panel(tag, session, "看完") else "已读线索记录，但面板没关掉"
            except Exception as e:      # noqa: BLE001
                msg = f"出错：{e!r}"
            finally:
                self.last_exec_t = time.time()
                self.running_plan = False
                self.peeking = False
                self.post(("msg", f"{time.strftime('%H:%M:%S')} {'最终拍卖' if final else f'第 {rnd} 回合{when}'}线索记录：{msg}"))
        threading.Thread(target=job, daemon=True).start()

    def _preempt_rule(self, rep):
        rnd = (rep.get("reason") or {}).get("round")
        if not isinstance(rnd, int) or rnd < 2 or rnd > 4:
            return None
        pl = self.app.pl
        if pl is None or pl.trk.last_res is None:
            return None
        cost = (PREEMPT_COST.get(rep.get("session") or "大众") or {}).get(rnd)
        if cost is None:
            return {"preempt": False, "reason": "这个场次的抢拍费没标定", "cost": None}
        from decision import preempt_advice
        opp = [o for o in (pl.trk.opponents or []) if o != "?"]
        r = preempt_advice(pl.trk.last_res, rnd, opp, pl.role, cost, getattr(pl.trk, "min_bid", None) or 0, 0.3)
        return {**r, "cost": cost}

    def _still_valid(self, plan, step=None):
        """最终出价按「确认出价」前：别人这会儿已经出到目标价或更高，游戏会拒绝（上一局第 2 次出价就是这样白按了）。
        按「最低出价」前（它一按就直接出价 = 最高价 + 小步）：要一帧 1.2 秒内的、读全了的出价表，
        且「最高价 + 小步」不超过这一手的上限，不然不按。"""
        if plan.kind != "final_bid":
            return None
        if step is not None and step.target == "final_min":
            small = (step.steps or (20_000,))[0]
            t_end = time.time() + 2.0
            while time.time() - self.last_rep_t > 1.2 and time.time() < t_end:
                time.sleep(0.1)
            rep = self.last_rep
            if not rep or rep.get("phase") != "final" or time.time() - self.last_rep_t > 1.2:
                return "按「最低出价」前没拿到最新的出价表：没有按"
            f = rep.get("final") or {}
            bids = f.get("bids") or []
            if f.get("my_row") is None or not bids:
                return "出价表没读全（找不到我那一行）：没有按「最低出价」"
            cur = max(bids + [0])
            if f.get("my_row") == 0 and cur > 0:
                return "我已经领先：不用再出价"
            nxt = cur + small if cur > 0 else (f.get("min_bid") or small)
            if step.hi is not None and nxt > step.hi:
                return f"现在最高价 {cur:,}，按「最低出价」会出 {nxt:,}，超过这一手上限 {step.hi:,}：没有按"
            return None
        rep = self.last_rep
        if not rep or rep.get("phase") != "final" or time.time() - self.last_rep_t > 3:
            return None
        tgt = getattr(plan, "entered", None) or next((s.value for s in plan.steps if s.op == "verify_bid"), None)
        cur = max(((rep.get("final") or {}).get("bids") or [0]) + [0])
        if (rep.get("final") or {}).get("my_row") == 0 and cur > 0 and time.time() - self.last_rep_t <= 1.5:
            # 12-06 18:44 挽昼：刚出的 250 万还没进出价表（出价次数先减了）的那一帧又做了一手 275 万，按确认时我们已经领先
            return f"按确认前看到我已经领先（最高价 {cur:,}）：不再出价"
        if tgt and cur >= tgt:
            return f"按确认前有人已出到 {cur:,}，不低于目标 {tgt:,}：没有按确认（等下一手重新决定）"
        return None

    def _just_bid(self, tag, f):
        """刚成功出过一手（3 秒内），而出价表还是出价前那张：我们的价还没显示出来，先别规划下一手。"""
        sent = getattr(self, "_fin_sent", None)
        if not sent or sent[0] != tag or sent[1] is None or time.time() - sent[2] > 3:
            return False
        return tuple(f.get("bids") or []) == sent[1]

    def run_plan(self, plan, tag, session, frame, confirmed):
        self.running_plan = True

        def job():
            try:
                r = self.ex.execute(plan, game_tag=tag, session=session, rep_frame=frame, confirmed=confirmed)
                if r.get("ok"):
                    self.last_exec_t = time.time()
                    if plan.kind == "final_bid":
                        self._fin_sent = (tag, getattr(plan, "_pre_bids", None), time.time())
                if not r.get("ok") and not r.get("need_confirm") and self._last_refusal != (plan.key, r.get("msg")):
                    self._last_refusal = (plan.key, r.get("msg"))
                    self.post(("msg", f"{time.strftime('%H:%M:%S')} 没执行：{plan.desc}（{r.get('msg')}）"))
            finally:
                self.running_plan = False
        threading.Thread(target=job, daemon=True).start()

    def on_exec(self):
        p = self.pending
        if p is None:
            return
        self.btn_exec.config(state="disabled")
        p.created = time.time()
        self.run_plan(p, f"g{self.game_no}", (self.last_rep or {}).get("session"),
                      (self.last_rep or {}).get("_frame"), confirmed=True)

    # ------------------------------------------------------------------ 结算（自动循环）
    def settle_cb(self):
        """自动循环在结算界面反复调用：读到确认过的结算数字就记录（并学习），返回 True。"""
        rep = getattr(self, "last_settle", None)
        if not rep or rep.get("pending") or not rep.get("box_value"):
            return False
        if self.settle_done_game == self.game_no:
            return True
        self.settle_done_game = self.game_no
        try:
            from settle_log import log_settlement
            pl = self.app.pl
            counts = self.app.last_board_q or None
            full = getattr(self.app, "last_board_complete", None)
            if counts and full is not None:
                # 只学「板面数 = 全场总数」的品质（星见雅的 C/B/A、线索核对过的）。没揭示完的品质板面数偏少，
                # 原来照学会把件数越学越低（12-06 那局 B 只读到 7 件）
                counts = {q: (counts.get(q, 0)) for q in full} or None
            if counts and sum(counts.values()) < 10:       # 板面读数太少，不拿来学习
                counts = None
            learn = bool(self.v_learn.get() and counts)
            le = rep.get("last_estimate") or {}
            log_settlement((pl.trk.session if pl else None) or self.v_lsess.get(), rep.get("box_value"), price=rep.get("paid"),
                           counts=counts, my_role=pl.role if pl else None,
                           est={**le, "truth_q": rep.get("truth_quantile")}, note="自动循环", learn=learn)
            if learn:
                from clue_rate import calibrate
                calibrate()
            self.post(("msg", f"已记录第 {self.game_no} 局：盲盒 {rep.get('box_value'):,}，成交 {rep.get('paid')}，"
                              f"{'已学习' if learn else '未学习（板面件数不可靠）'}"))
        except Exception as e:      # noqa: BLE001
            self.post(("msg", f"记录结算失败：{e!r}"))
        return True

    # ------------------------------------------------------------------ 状态桥（给 MCP 服务读）
    def publish(self, rep):
        try:
            d = {k: v for k, v in rep.items() if k != "_frame"}
            d["_t"] = time.time()
            tmp = STATE_FILE.with_suffix(".tmp")
            tmp.write_text(json.dumps(d, ensure_ascii=False, default=str), "utf-8")
            tmp.replace(STATE_FILE)
        except Exception:
            pass

    # ------------------------------------------------------------------ 替 MCP 服务点击
    def _start_action_server(self):
        """Claude 桌面版启动的 MCP 服务不是管理员进程，点不动游戏：它把动作请求发到这里（127.0.0.1，带随机口令），
        由本窗口（管理员）按同一套开关和核对执行。"""
        import secrets
        import socketserver
        token = secrets.token_hex(16)
        try:
            actions.TOKEN_FILE.parent.mkdir(exist_ok=True)
            actions.TOKEN_FILE.write_text(token, "utf-8")
        except Exception as e:      # noqa: BLE001
            self.say(f"MCP 转发口令写入失败：{e!r}")
            return
        panel = self

        class H(socketserver.StreamRequestHandler):
            def handle(self):
                try:
                    req = json.loads(self.rfile.readline().decode("utf-8"))
                    if req.get("token") != token:
                        out = {"ok": False, "msg": "口令不对"}
                    else:
                        out = panel.mcp_request(req)
                except Exception as e:      # noqa: BLE001
                    out = {"ok": False, "msg": f"出错：{e!r}"}
                self.wfile.write((json.dumps(out, ensure_ascii=False, default=str) + "\n").encode("utf-8"))

        class S(socketserver.ThreadingTCPServer):
            daemon_threads = True
            allow_reuse_address = False

        try:
            self._srv = S(("127.0.0.1", actions.ACTION_PORT), H)
        except OSError as e:
            self.say(f"MCP 转发端口 {actions.ACTION_PORT} 被占用（{e}）：MCP 点击不会经过本窗口")
            return
        threading.Thread(target=self._srv.serve_forever, daemon=True).start()

    def mcp_request(self, req):
        kind = req.get("kind")
        rep = self.last_rep
        if kind == "pass":           # agent 明确表示这一步不操作：别再等它，也别按规则替它点
            ph = (rep or {}).get("phase")
            pts = (req.get("point"),) if req.get("point") in ("clue", "preempt", "final") else \
                (("clue", "preempt") if ph == "round" else ("final",) if ph == "final" else ())
            now = time.time()
            for pt in pts:
                self.agent_acted[pt] = now
            self.post(("msg", f"{time.strftime('%H:%M:%S')} MCP：这一步不操作（{'、'.join(pts) or '当前不在决策点'}）"))
            return {"ok": True, "msg": f"已记下：{'、'.join(pts) or '当前不在决策点'} 这一步不操作"}
        if kind == "click":          # 接手卡住的界面（未知画面、弹窗没关掉……）
            return self._mcp_click(req)
        if kind == "loop":           # 自动循环：stop 随时可以；start 只在你已开「自动点」、没紧急停止时
            return self._mcp_loop(req)
        if kind not in ("match", "ready", "next") and (rep is None or time.time() - self.last_rep_t > 2.5):
            return {"ok": False, "msg": "助手窗口没在读屏（或局面超过 2.5 秒没更新），先点「开始读屏」"}
        tag = f"g{self.game_no}"
        p, why = actions.plan_request(rep, kind, req.get("card"), req.get("target"), req.get("max_bid"),
                                      (self.cfg.get("loop") or {}).get("session", "大众"), game_tag=tag)
        if p is None:
            return {"ok": False, "msg": why}
        r = self.ex.execute(p, game_tag=tag, session=(rep or {}).get("session"), rep_frame=(rep or {}).get("_frame"),
                            confirmed=bool(req.get("confirm")))
        if r.get("ok"):
            now = time.time()
            for pt in REQ_POINTS.get(kind, ()):
                self.agent_acted[pt] = now
        self.post(("msg", f"{time.strftime('%H:%M:%S')} MCP 请求 {kind}：{r.get('msg')}"))
        return {**r, "plan": p.brief()}

    def _mcp_click(self, req):
        from phase import detect
        img, _ = self.frame_fn()
        ph = detect(img)[0] if img is not None else None
        p, why = actions.plan_takeover(req.get("x"), req.get("y"), req.get("name"), req.get("why") or "", phase=ph)
        if p is None:
            return {"ok": False, "msg": why, "phase": ph}
        r = self.ex.execute(p, game_tag=f"g{self.game_no}", confirmed=bool(req.get("confirm")))
        self.post(("msg", f"{time.strftime('%H:%M:%S')} MCP 接手点击（画面 {ph}）：{p.desc} → {r.get('msg')}"))
        return {**r, "phase": ph, "plan": p.brief()}

    def _mcp_loop(self, req):
        act = req.get("action")
        if act == "stop":
            if self.loop.running.is_set():
                self.post(("call", self.toggle_loop))
                return {"ok": True, "msg": "已请求停止自动循环"}
            return {"ok": True, "msg": "自动循环本来就没在跑"}
        if act == "start":
            if self.loop.running.is_set():
                return {"ok": True, "msg": "自动循环已经在跑"}
            if self.cfg.get("mode") != "auto":
                return {"ok": False, "msg": "总开关不是「自动点」：要你自己在助手窗口打开"}
            if self.ex.is_stopped():
                return {"ok": False, "msg": f"已紧急停止（{self.ex.stop_reason}）：要你自己在助手窗口点「恢复」或「开始自动循环」"}
            role, games, sess = req.get("role"), req.get("max_games"), req.get("session")
            if sess and sess not in ("大众", "新贵", "富豪"):
                return {"ok": False, "msg": "session 只能是 大众 / 新贵 / 富豪"}

            def go():
                # 全角色测试：MCP 指定这一轮用哪个角色、哪个场次、打几局（改的是窗口里的选项，toggle_loop 会照它保存）
                if sess:
                    self.v_lsess.set(sess)
                if role:
                    self.v_lrole.set(role)
                if games:
                    self.v_games.set(int(games))
                self.toggle_loop()
            self.post(("call", go))
            return {"ok": True, "msg": f"已请求开始自动循环（局数从 0 重算）{('，角色 ' + role) if role else ''}"
                                       f"{('，打 ' + str(games) + ' 局') if games else ''}"}
        return {"ok": False, "msg": "action 只能是 start 或 stop"}

    def write_monitor(self):
        """给 MCP 的 monitor / wait_for_problem 读：自动循环、读屏、开关和最近的操作日志。"""
        now = time.time()
        if now - getattr(self, "_mon_t", 0) < 1.0:
            return
        self._mon_t = now
        lp = self.loop
        w = getattr(self.app, "worker", None)
        try:
            lines = list(self.logbox.get(0, 39))
        except Exception:       # noqa: BLE001
            lines = []
        d = {"_t": now, "time": time.strftime("%H:%M:%S"),
             "loop": {"running": lp.running.is_set(), "status": lp.status, "games_done": lp.games_done,
                      "max_games": (self.cfg.get("loop") or {}).get("max_games"), "screen": lp.state,
                      "screen_dwell_s": round(now - lp.state_since, 1), "in_game": lp.in_game,
                      "role": (self.cfg.get("loop") or {}).get("role")},
             "reading": bool(w and w.is_alive()), "last_rep_age_s": round(now - self.last_rep_t, 1) if self.last_rep_t else None,
             "phase": (self.last_rep or {}).get("phase"), "game_no": self.game_no,
             "decision_text": self.v_dec.get(), "auto": self.ex.status(), "log": lines}
        try:
            tmp = actions.MONITOR_FILE.with_suffix(".tmp")
            tmp.write_text(json.dumps(d, ensure_ascii=False, default=str), "utf-8")
            tmp.replace(actions.MONITOR_FILE)
        except Exception:       # noqa: BLE001
            pass

    def tick(self):
        try:
            self.write_monitor()
        except Exception:       # noqa: BLE001
            pass
        if self.v_mode.get() != self.cfg.get("mode"):       # MCP 服务把总开关调低了
            self.v_mode.set(self.cfg.get("mode", "off"))
        import queue
        while True:
            try:
                item = self.inbox.get_nowait()
            except queue.Empty:
                break
            try:
                self._handle(item)
            except Exception as e:      # noqa: BLE001
                self.say(f"界面更新出错：{e!r}")
        self.refresh_status()
        try:
            self._hot_tick()
        except Exception as e:      # noqa: BLE001
            self.say(f"热更新检查出错：{e!r}")
        if self.loop.running.is_set():
            self.v_loop.set(f"自动循环：已完成 {self.loop.games_done}/{self.v_games.get()} 局 ｜ {self.loop.status}")
        self.root.after(300, self.tick)


def main():
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        pass
    root = tk.Tk()
    app = gui.App(root)
    root.title("拍卖大亨助手（可自动操作）")
    AutoPanel(app)
    root.mainloop()


if __name__ == "__main__":
    main()
