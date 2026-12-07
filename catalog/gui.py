# -*- coding: utf-8 -*-
"""拍卖大亨助手 GUI（只读屏：不点击、不输入，所有操作由你自己在游戏里做）。

用法：双击根目录「启动助手.bat」，或  python catalog\\gui.py
  1. 选场次（大众/新贵/富豪；「自动」= 按线索价格识别）→「角色与对手」分页显示该场次的角色推荐。
  2. 选我的角色、对手角色（可不选）。
  3. 点「开始读屏」：每 0.5 秒看一次游戏窗口，「当前建议」实时给出该做什么和估值，详细推理在「推理过程」分页（窗口够宽时两者左右并排）。
  4. 结算后核对品质件数，点「记录本局并学习」更新本场次参数。
没开游戏时可以点「用截图测试」选几张截图离线跑一遍。
"""
import json
import queue
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from tkinter import font as tkfont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

SESSIONS = ["自动", "大众", "新贵", "富豪"]
FONT = "Microsoft YaHei UI"
OCR_MODE = "hybrid"     # 正文 Windows OCR + 数字 RapidOCR；没有 Windows OCR 时自动只用 RapidOCR
QNAME = {"C": "C", "B": "B", "A": "A", "S": "S", "Z": "Z"}

CLUE_FMT = {
    "count_eq": lambda c: f"{c['quality']} 级件数 = {c['value']}",
    "cells_eq": lambda c: f"{c['quality']} 级总占格 = {c['value']}",
    "value_sum": lambda c: f"{c['quality']} 级总价值 = {c['value']:,.0f}",
    "qual_mean": lambda c: f"{c['quality']} 级平均单件价值 = {c['value']:,.0f}",
    "cat_mean": lambda c: f"{c['category']}类平均单件价值 = {c['value']:,.0f}",
    "cat_count": lambda c: f"{c['category']}类件数 = {c['value']}",
    "size_mean": lambda c: f"{c['cells']} 格藏品平均单件价值 = {c['value']:,.0f}",
    "max_quality": lambda c: f"本场最高品质 = {c['value']}",
}


def fmt_clue(c):
    try:
        return CLUE_FMT[c["kind"]](c)
    except Exception:
        return ", ".join(f"{k}={v}" for k, v in c.items())


def money(x):
    return "—" if x is None else f"{x:,.0f}"


def load_json(p, default):
    try:
        return json.loads(Path(p).read_text("utf-8"))
    except Exception:
        return default


class WrapLabel(ttk.Label):
    """宽度跟着窗口走、放不下自动换行的标签（不会因为窗口变窄把字截掉）。"""

    def __init__(self, master, **kw):
        kw.setdefault("justify", "left")
        super().__init__(master, **kw)
        self.bind("<Configure>", lambda e: self.config(wraplength=max(80, e.width - 4)))


class Flow(ttk.Frame):
    """像排文字一样摆一排控件：窗口变窄时放不下的整组挪到下一行，不会被截掉。"""

    def __init__(self, master, padx=4, pady=2, **kw):
        super().__init__(master, **kw)
        self._items, self._padx, self._pady, self._lastw = [], padx, pady, None
        self.bind("<Configure>", self._on_conf)

    def add(self, w, gap=0):
        self._items.append((w, gap))
        self.after_idle(self.relayout)
        return w

    def group(self, gap=0):
        """一组不拆开的控件（比如「场次 + 下拉框」）。"""
        f = ttk.Frame(self)
        self.add(f, gap)
        return f

    def _on_conf(self, e):
        if e.width != self._lastw:
            self._lastw = e.width
            self.relayout()

    def relayout(self):
        W = self.winfo_width()
        if W <= 1:
            W = 10 ** 5
        x = y = rowh = 0
        widest = 0
        for w, gap in self._items:
            rw, rh = w.winfo_reqwidth(), w.winfo_reqheight()
            dx = (gap if x else 0)
            if x and x + dx + rw > W:
                x, y, rowh, dx = 0, y + rowh + self._pady, 0, 0
            w.place(x=x + dx, y=y)
            x += dx + rw + self._padx
            rowh = max(rowh, rh)
            widest = max(widest, rw)
        h = y + rowh
        try:
            cur = int(str(self.cget("height") or 0))
        except ValueError:
            cur = -1
        if cur != h:
            self.configure(height=h, width=widest)


class Split(ttk.Frame):
    """两块内容：容器够宽（≥ min_w 像素）时左右并排，窄了上下叠放。子控件要以本框为 master 创建，再 set(a, b)。
    12-07 用户要求：最后几轮「当前建议」和「推理过程」内容很多，上下叠着要把窗口拉很长。"""

    def __init__(self, master, min_w, weights=(1, 1), grow=(False, True), gap=6, **kw):
        super().__init__(master, **kw)
        self.min_w, self.weights, self.grow, self.gap = min_w, weights, grow, gap
        self.a = self.b = None
        self.wide = None
        self.bind("<Configure>", self._on_conf)

    def set(self, a, b):
        self.a, self.b = a, b
        self._apply(False)

    def _on_conf(self, e):
        wide = e.width >= self.min_w
        if wide != self.wide:
            self._apply(wide)

    def _apply(self, wide):
        self.wide = wide
        kids = [w for w in (self.a, self.b) if w is not None]
        for w in kids:
            w.grid_forget()
        for i in range(2):
            self.columnconfigure(i, weight=0, uniform="")
            self.rowconfigure(i, weight=0)
        if len(kids) < 2:
            for w in kids:
                w.grid(row=0, column=0, sticky="nsew")
            self.columnconfigure(0, weight=1)
            self.rowconfigure(0, weight=1)
            return
        g = self.gap
        if wide:
            self.a.grid(row=0, column=0, sticky="nsew", padx=(0, g // 2))
            self.b.grid(row=0, column=1, sticky="nsew", padx=(g - g // 2, 0))
            self.columnconfigure(0, weight=self.weights[0], uniform="split")
            self.columnconfigure(1, weight=self.weights[1], uniform="split")
            self.rowconfigure(0, weight=1)
        else:
            self.a.grid(row=0, column=0, sticky="nsew", pady=(0, g if self.grow[1] else 4))
            self.b.grid(row=1, column=0, sticky="nsew")
            self.columnconfigure(0, weight=1)
            self.rowconfigure(0, weight=1 if self.grow[0] else 0)
            self.rowconfigure(1, weight=1 if self.grow[1] else 0)


class ScrollFrame(ttk.Frame):
    """内容比分页高时出竖向滚动条（滚轮可滚），宽度跟着窗口走。往 .inner 里放控件。"""

    def __init__(self, master, padding=0):
        super().__init__(master)
        bg = ttk.Style().lookup("TFrame", "background") or None
        self.canvas = tk.Canvas(self, highlightthickness=0, borderwidth=0, background=bg)
        sb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.inner = ttk.Frame(self.canvas, padding=padding)
        win = self.canvas.create_window(0, 0, window=self.inner, anchor="nw")
        self.inner.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(win, width=e.width))
        wheel = lambda e: self.canvas.yview_scroll(int(-e.delta / 120), "units")        # noqa: E731
        self.bind("<Enter>", lambda e: self.bind_all("<MouseWheel>", wheel))
        self.bind("<Leave>", lambda e: self.unbind_all("<MouseWheel>"))


class App:
    def __init__(self, root):
        self.root = root
        root.title("拍卖大亨助手（只读屏）")
        k = float(root.tk.call("tk", "scaling")) / 1.3333          # 高分屏缩放倍数（100% 缩放时约 1）
        self.k = k
        # 12-07：默认开宽一点、矮一点（够宽时「当前建议」和分页左右并排，见 Split）
        W = min(int(1280 * k), int(root.winfo_screenwidth() * 0.92))
        H = min(int(820 * k), int(root.winfo_screenheight() * 0.90))
        root.geometry(f"{W}x{H}")
        root.minsize(int(380 * k), int(420 * k))
        root.option_add("*Font", (FONT, 10))
        style = ttk.Style()
        style.configure(".", font=(FONT, 10))
        style.configure("Big.TLabel", font=(FONT, 14, "bold"))
        style.configure("Mid.TLabel", font=(FONT, 11))
        style.configure("Sec.TLabelframe.Label", font=(FONT, 10, "bold"))
        # 行高按字体实际像素算：高分屏（4K、200% 缩放）下固定 24 像素会把字的上半截裁掉
        line = tkfont.Font(root=root, family=FONT, size=10).metrics("linespace")
        style.configure("Treeview", rowheight=int(line * 1.35), font=(FONT, 10))
        style.configure("Treeview.Heading", font=(FONT, 10))

        self.skills = {s["name"]: s for s in load_json(HERE / "skills.json", [])}
        self.roles = list(self.skills)
        self.rank = load_json(HERE / "role_rank.json", {})
        self.q = queue.Queue()
        self.stop_evt = threading.Event()
        self.worker = None
        self.pl = None
        self.last_board_q = None
        self.last_board_complete = None
        self.last_settle = None

        self._build()
        self.on_session()
        self.on_opp()
        root.after(150, self.poll)

    # ------------------------------------------------------------------ 布局
    # 从上到下：① 对局设置（场次/角色/读屏按钮，放不下自动换行）
    #           ② LLM 辅助分析条 + 自动操作条（gui_auto 填；只读屏版本不显示；够宽时左右并排）
    #           ③ 当前建议（该做什么 + 为什么 + 估值）  |  ④ 分页：推理过程 / 角色与对手 /（自动版再加）设置、操作日志
    #             窗口够宽时 ③ 和 ④ 左右并排，窄了上下叠（③ 在上）
    def _build(self):
        hdr = self.header = ttk.LabelFrame(self.root, text="对局设置", style="Sec.TLabelframe", padding=(6, 2, 6, 4))
        hdr.pack(fill="x", padx=6, pady=(6, 4))
        fl = Flow(hdr)
        fl.pack(fill="x")
        g = fl.group()
        ttk.Label(g, text="场次").pack(side="left")
        self.v_session = tk.StringVar(value="自动")   # 12-06 用户要求：开机默认「自动」（按大厅/线索价格识别场次）
        cb = ttk.Combobox(g, textvariable=self.v_session, values=SESSIONS, width=6, state="readonly")
        cb.pack(side="left", padx=(4, 0))
        cb.bind("<<ComboboxSelected>>", lambda e: self.on_session())
        g = fl.group(gap=8)
        ttk.Label(g, text="我的角色").pack(side="left")
        self.v_role = tk.StringVar(value="（未选）")
        cr = ttk.Combobox(g, textvariable=self.v_role, values=["（未选）"] + self.roles, width=8, state="readonly")
        cr.pack(side="left", padx=(4, 0))
        cr.bind("<<ComboboxSelected>>", lambda e: self.on_role())
        g = fl.group(gap=8)
        ttk.Label(g, text="对手").pack(side="left")
        self.v_opp = []
        for _ in range(3):
            v = tk.StringVar(value="（未知）")
            c = ttk.Combobox(g, textvariable=v, values=["（未知）"] + self.roles, width=8, state="readonly")
            c.pack(side="left", padx=(4, 0))
            c.bind("<<ComboboxSelected>>", lambda e: self.on_opp())
            self.v_opp.append(v)
        g = fl.group(gap=16)
        self.btn = ttk.Button(g, text="开始读屏", command=self.toggle, width=9)
        self.btn.pack(side="left")
        ttk.Button(g, text="用截图测试", command=self.test_images).pack(side="left", padx=(4, 0))
        self.v_top = tk.BooleanVar(value=False)
        fl.add(ttk.Checkbutton(fl, text="窗口置顶", variable=self.v_top,
                               command=lambda: self.root.attributes("-topmost", self.v_top.get())), gap=8)

        # LLM 辅助分析条 + 自动操作条：gui_auto 往里放控件后自己 pack self.ctl；只读屏版本保持隐藏
        k = self.k
        self.ctl = Split(self.root, min_w=int(1060 * k), weights=(2, 3), grow=(False, False))
        self.llm_bar = ttk.LabelFrame(self.ctl, text="② LLM 辅助分析（可选，只给建议）", style="Sec.TLabelframe", padding=(6, 2, 6, 4))
        self.auto_bar = ttk.LabelFrame(self.ctl, text="③ 自动操作（可选）", style="Sec.TLabelframe", padding=(6, 2, 6, 4))
        self.ctl.set(self.llm_bar, self.auto_bar)

        self.body = Split(self.root, min_w=int(1060 * k), weights=(2, 3), grow=(False, True))
        self.body.pack(fill="both", expand=True, padx=6, pady=(0, 6))
        adv = self.advice = ttk.LabelFrame(self.body, text="当前建议", style="Sec.TLabelframe", padding=(6, 2, 6, 4))
        self.v_status = tk.StringVar(value="未开始读屏")
        self.v_action = tk.StringVar(value="—")
        self.v_why = tk.StringVar(value="")
        self.v_est = tk.StringVar(value="")
        self.v_cards = tk.StringVar(value="")
        WrapLabel(adv, textvariable=self.v_status, foreground="#666").pack(fill="x")
        WrapLabel(adv, textvariable=self.v_action, style="Big.TLabel", font=(FONT, 14, "bold"), foreground="#b03a2e").pack(fill="x", pady=(2, 0))
        WrapLabel(adv, textvariable=self.v_why, style="Mid.TLabel", font=(FONT, 11), foreground="#7a4a00").pack(fill="x")
        WrapLabel(adv, textvariable=self.v_est, style="Mid.TLabel", font=(FONT, 11)).pack(fill="x", pady=(2, 0))
        WrapLabel(adv, textvariable=self.v_cards).pack(fill="x", pady=(2, 0))
        sb = self.settle_bar = ttk.Frame(adv)
        sb.pack(fill="x", pady=(4, 0))
        self.btn_learn = ttk.Button(sb, text="记录本局并学习", command=self.learn, state="disabled")
        self.btn_learn.pack(side="left", anchor="n")
        self.v_settle = tk.StringVar(value="")
        WrapLabel(sb, textvariable=self.v_settle).pack(side="left", fill="x", expand=True, padx=8)

        nb = self.nb = ttk.Notebook(self.body)
        self.body.set(adv, nb)

        # 分页 1：推理过程
        rf = self.add_tab("推理过程")
        self.reason = tk.Text(rf, wrap="char", font=(FONT, 10), relief="flat", background="#fbfbf8", padx=4, pady=4,
                              spacing1=2, height=8)
        sbar = ttk.Scrollbar(rf, orient="vertical", command=self.reason.yview)
        self.reason.configure(yscrollcommand=sbar.set)
        sbar.pack(side="right", fill="y")
        self.reason.pack(side="left", fill="both", expand=True)

        # 分页 2：角色与对手（开局前选角色用）
        left = self.add_tab("角色与对手", padding=4)
        left.columnconfigure(0, weight=1)
        ttk.Label(left, text="角色推荐（按估值准确度）", style="Mid.TLabel", font=(FONT, 11)).grid(row=0, column=0, columnspan=2, sticky="w")
        cols = ("rank", "role", "err", "gain")
        self.tree = ttk.Treeview(left, columns=cols, show="headings", height=8)
        for c, t, w in zip(cols, ("#", "角色", "估值误差", "比无技能"), (30, 80, 80, 80)):
            self.tree.heading(c, text=t)
            self.tree.column(c, width=w, minwidth=30, anchor="center", stretch=True)
        tsb = ttk.Scrollbar(left, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=tsb.set)
        self.tree.grid(row=1, column=0, sticky="nsew")
        tsb.grid(row=1, column=1, sticky="ns")
        self.tree.tag_configure("mine", background="#fff2cc")
        self.tree.bind("<<TreeviewSelect>>", lambda e: self.on_tree())
        self.role_info = tk.Text(left, height=6, wrap="char", font=(FONT, 10), relief="flat", background="#f6f6f6",
                                 padx=4, pady=4)
        self.role_info.grid(row=2, column=0, columnspan=2, sticky="nsew", pady=(6, 0))
        ttk.Button(left, text="重新计算推荐（约 20 分钟）", command=self.recompute_rank).grid(row=3, column=0, sticky="w", pady=4)
        ttk.Label(left, text="对手提醒", style="Mid.TLabel", font=(FONT, 11)).grid(row=4, column=0, sticky="w", pady=(4, 0))
        self.opp_info = tk.Text(left, height=4, wrap="char", font=(FONT, 10), relief="flat", background="#f6f6f6",
                                padx=4, pady=4)
        self.opp_info.grid(row=5, column=0, columnspan=2, sticky="nsew")
        for r, wgt in ((1, 3), (2, 2), (5, 2)):
            left.rowconfigure(r, weight=wgt)

    def add_tab(self, text, padding=0, scroll=False):
        """加一页分页，返回往里放控件的框；scroll=True 时内容太高会出滚动条。"""
        if scroll:
            sf = ScrollFrame(self.nb, padding=padding)
            self.nb.add(sf, text=text)
            return sf.inner
        f = ttk.Frame(self.nb, padding=padding)
        self.nb.add(f, text=text)
        return f

    # ------------------------------------------------------------------ 角色推荐
    def on_session(self):
        s = self.v_session.get()
        if self.pl is not None:
            fixed = None if s == "自动" else s
            self.pl.trk.fixed_session = fixed
            self.pl.trk.session = fixed or self.pl.trk.session
        self.fill_rank()

    def fill_rank(self):
        s = self.v_session.get()
        s = "大众" if s == "自动" else s
        self.tree.delete(*self.tree.get_children())
        sess = (self.rank.get("sessions") or {}).get(s)
        self._set_text(self.role_info, "")
        if not sess:
            self._set_text(self.role_info, "还没有角色推荐数据：点下面「重新计算推荐」生成 role_rank.json。")
            return
        me = self.v_role.get()
        for i, r in enumerate(sess["ranking"], 1):
            self.tree.insert("", "end", iid=r["role"], tags=("mine",) if r["role"] == me else (),
                             values=(i, r["role"], f"{r['err']:.0%}", f"{r['gain']:+.0%}"))
        top3 = "、".join(r["role"] for r in sess["ranking"][:3])
        base = sess["baseline"]["err"]
        txt = (f"{s}场推荐：{top3}。\n"
               f"「估值误差」= 到最终拍卖时引擎估值（P50）和真值的平均相对误差，越小越不容易出错价；"
               f"不用技能、只靠 {self.rank.get('base_clues', 4)} 条普通线索时约 {base:.0%}。"
               f"模拟 {self.rank.get('boxes')} 个盲盒，{self.rank.get('made', '')} 生成。\n"
               f"只比较「信息量」，抢拍奖励、偷线索让对手吃亏等效果没算进去。点某个角色看技能和模拟假设。")
        if me in self.skills:
            pos = [r["role"] for r in sess["ranking"]].index(me) + 1 if me in [r["role"] for r in sess["ranking"]] else None
            if pos:
                txt = f"你选的 {me} 在{s}场排第 {pos}。\n" + txt
        self._set_text(self.role_info, txt)

    def on_tree(self):
        sel = self.tree.selection()
        if not sel:
            return
        r = sel[0]
        sk = self.skills.get(r, {})
        assume = (self.rank.get("assume") or {}).get(r, "")
        self._set_text(self.role_info, f"{r}\n技能：{sk.get('skill', '')}\n对局约束：{sk.get('constraint', '')}\n"
                                       f"模拟假设：{assume}\n作为对手时：{sk.get('opponent_threat', '')}")

    def on_role(self):
        r = self.v_role.get()
        if self.pl is not None:
            self.pl.my_role = r if r in self.skills else None
        self.fill_rank()

    def on_opp(self):
        lines = []
        for v in self.v_opp:
            r = v.get()
            if r in self.skills:
                lines.append(f"{r}：{self.skills[r].get('opponent_threat', '')}")
        waiting = [v.get() for v in self.v_opp if v.get() in ("星见雅", "蕾米埃尔", "挽昼")]
        if waiting:
            lines.append(f"\n有越往后信息越全的对手（{'、'.join(waiting)}）：最终拍卖时他们对盲盒更有把握，出价跟到上限就停。")
        if any(v.get() == "卡芙卡" for v in self.v_opp):
            lines.append("卡芙卡开局知道 Z 的件数：她早早抢拍或大幅加价，多半 Z 多（弱信号）。")
        if any(v.get() == "菲欧妮" for v in self.v_opp):
            lines.append("菲欧妮抢拍有额外线索奖励：她抢拍不一定代表盲盒值钱。")
        self._set_text(self.opp_info, "\n".join(lines) or "可在上方选对手角色（不选也能用）。")

    def recompute_rank(self):
        if not messagebox.askyesno("重新计算", "要按当前各场次参数重新模拟角色推荐吗？\n大约需要 20 分钟，期间读屏可照常使用。"):
            return

        def job():
            try:
                import role_rank
                out = role_rank.run(boxes=50)
                self.q.put(("rank", out))
            except Exception as e:      # noqa: BLE001
                self.q.put(("status", f"角色推荐计算出错：{e!r}"))
        threading.Thread(target=job, daemon=True).start()
        self.v_status.set("正在后台重新计算角色推荐……")

    # ------------------------------------------------------------------ 读屏
    def make_pipeline(self):
        if self.pl is None:
            from live import Pipeline
            s = self.v_session.get()
            self.pl = Pipeline(None if s == "自动" else s, ocr=OCR_MODE)
            r = self.v_role.get()
            self.pl.my_role = r if r in self.skills else None
            self.q.put(("status", "初始化完成：" + "；".join(self.pl.notes)))
        return self.pl

    def toggle(self):
        if self.worker and self.worker.is_alive():
            self.stop_evt.set()
            self.btn.config(text="开始读屏")
            self.v_status.set("已停止")
            return
        self.stop_evt.clear()
        self.btn.config(text="停止读屏")
        self.v_status.set("正在初始化 OCR……")
        self.worker = threading.Thread(target=self.watch_loop, daemon=True)
        self.worker.start()

    def watch_loop(self):
        try:
            from live import safe_step
            from capture import Grabber
            pl = self.make_pipeline()
            pl.auto_log = True
            g = Grabber()
            k = 0
            while not self.stop_evt.is_set():
                t = time.perf_counter()
                img, found = g.grab(refind=(k % 10 == 0))
                k += 1
                if not found and k % 10 == 1:
                    self.q.put(("status", "没找到「绝区零」窗口（游戏请用窗口化或无边框），先用整屏"))
                elif k == 1:
                    self.q.put(("status", f"截图方式：{g.mode}"))
                rep = safe_step(pl, img)
                if rep:
                    self.q.put(("rep", rep))
                time.sleep(max(0.0, 0.5 - (time.perf_counter() - t)))
        except Exception as e:      # noqa: BLE001
            self.q.put(("status", f"读屏出错：{e!r}"))
            self.q.put(("stopped", None))

    def test_images(self):
        paths = filedialog.askopenfilenames(title="选几张游戏截图（按时间顺序）", filetypes=[("图片", "*.png *.jpg *.jpeg")],
                                            initialdir=str(HERE.parent / "实测截图"))
        if not paths:
            return

        def job():
            try:
                import cv2
                import numpy as np
                from live import safe_step
                pl = self.make_pipeline()
                pl.trk.reset()
                pl.auto_log = False
                for p in sorted(paths):
                    img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
                    rep = safe_step(pl, img, force=True)
                    if rep and rep.get("phase") == "settle" and rep.get("pending"):
                        rep = safe_step(pl, img, force=True)    # 结算数字要两帧一致才确认；单张截图就读两次
                    if rep:
                        rep["_file"] = Path(p).name
                        self.q.put(("rep", rep))
                    time.sleep(0.8)
                self.q.put(("status", f"截图测试完成（{len(paths)} 张）"))
            except Exception as e:      # noqa: BLE001
                self.q.put(("status", f"截图测试出错：{e!r}"))
        threading.Thread(target=job, daemon=True).start()
        self.v_status.set("正在用截图测试……")

    # ------------------------------------------------------------------ 显示
    def poll(self):
        try:
            while True:
                kind, x = self.q.get_nowait()
                if kind == "rep":
                    self.show(x)
                elif kind == "status":
                    self.v_status.set(x)
                elif kind == "stopped":
                    self.btn.config(text="开始读屏")
                elif kind == "rank":
                    self.rank = x
                    self.fill_rank()
                    self.v_status.set("角色推荐已更新")
        except queue.Empty:
            pass
        self.root.after(150, self.poll)

    def show(self, rep):
        ph = rep.get("phase")
        ms = rep.get("ms", {})
        src = f"  [{rep['_file']}]" if rep.get("_file") else ""
        rnd = (rep.get("reason") or {}).get("round")
        rtxt = f"第 {rnd} 回合" if isinstance(rnd, int) else ""
        names = {"round": "线索阶段", "final": "最终拍卖", "settle": "结算", "lobby": "选场", "error": "出错"}
        self.v_status.set(f"{rep.get('time', '')}  {names.get(ph, ph)} {rtxt}  场次 {rep.get('session', '—')}  "
                          f"本帧 {ms.get('total', 0):,} ms{src}" + (f"  ⚠ {rep['preempt']}" if rep.get("preempt") else ""))
        if ph in ("round", "final"):
            self.show_game(rep)
        elif ph == "settle":
            self.show_settle(rep)

    def show_game(self, rep):
        e = rep["estimate"]
        f = rep.get("formula", {})
        ref = rep.get("ref")
        self.v_est.set(f"估值 P10 {money(e.get('p10'))} / P50 {money(e['p50'])} / P90 {money(e.get('p90'))}\n"
                       f"出价上限 {money(e['cap'])}　　参考估值 {'~'.join(money(v) for v in ref) if ref else '—'}"
                       + (f"\n单格公式 {money(f.get('estimate'))}" + ("（本场次未校准，仅参考）" if not f.get("calibrated") else "")
                          if f else ""))
        if rep["phase"] == "final" and "advice" in rep:
            a = rep["advice"]
            act = {"hold": "不动", "bid": "出价到", "push": "抬价到", "stop": "停手"}.get(a["action"], a["action"])
            tgt = f" {money(a['target'])}" if isinstance(a.get("target"), (int, float)) else ""
            self.v_action.set(f"最终拍卖：{act}{tgt}")
            self.v_why.set(f"{a['reason']}。上限 {money(a['cap'])}，超过 {money(a['walkaway'])} 就放手")
        elif rep.get("clue_rank"):
            best, plan = rep["clue_rank"][0], rep.get("clue_plan") or {}
            act = plan.get("action")
            if act == "hold":
                self.v_action.set(f"线索拍卖：你是「{plan.get('pick')}」的最高价，等着（不能拍别的）")
            elif act == "done":
                self.v_action.set("本回合已买过线索")
            elif act == "skip":
                self.v_action.set("这轮不买线索" if best.get("channel") != "BID" else "这轮线索拍卖不出价")
            elif act == "bid":
                self.v_action.set(f"竞拍线索：{best['text']}，最多出到 {money(plan.get('max_bid'))}")
            else:
                self.v_action.set(f"买线索：{best['text']}（{money(best['price'])}）")
            self.v_why.set(f"{plan.get('reason', '')}。每花 1,000 估值标准差降 {best['score']}（{best.get('note', '')}）；其余排序见推理过程 ⑨")
        else:
            self.v_action.set("等待：本画面没有可买的线索")
            self.v_why.set("")
        cards = []
        for c in rep.get("cards", []):
            st = {"offer": "可买", "revealed": "已揭晓", "hidden": "隐藏", "unmatched": "没认出"}.get(c.get("status"), c.get("status"))
            cards.append(f"卡{c['i'] + 1} {c['star']}★ {c['channel']} {money(c.get('price')) if c.get('price') else ''}  {st}  {c.get('text') or c.get('ocr') or ''}")
        self.v_cards.set("\n".join(cards))
        rs = rep.get("reason") or {}
        self.last_board_q = rs.get("board_q")
        self.last_board_complete = rs.get("board_complete")
        self._set_text(self.reason, self.reason_text(rep))

    def reason_text(self, rep):
        e, rs, ms = rep["estimate"], rep.get("reason") or {}, rep.get("ms", {})
        L = []
        L.append(f"① 读屏：{rep['phase']}，本帧 {ms.get('total', 0):,} ms（OCR {round(ms.get('ocr_main', 0)):,} ms，"
                 f"估值 {round(ms.get('engine', 0)):,} ms）。场次 {rep.get('session')}（{rs.get('session_src', '')}）。")
        bq = rs.get("board_q") or {}
        L.append(f"② 板面：{rep['board']['blocks']} 块，" + " / ".join(f"{q} {bq[q]}" for q in "CBASZ" if q in bq)
                 + (f"；未揭示 {rs['black']} 格（隐藏藏品最多占这么多）" if rs.get("black") is not None else ""))
        cats = (rep.get("board") or {}).get("cats") or {}
        if cats:
            L.append("    认出品类图标：" + "，".join(f"{k} {v} 块" for k, v in cats.items()) + "（估值里这些块只在对应品类里抽）")
        items = rep.get("items") or []
        if items:
            L.append("    完整信息藏品（按图鉴图片认出，估值里按真实价值算）：")
            for it in items:
                L.append(f"      {it['pos']} {it['quality'] or ''} {it['size']}：{it['note'] or '识别中'}")
        clues = rs.get("clues") or []
        L.append("③ 已揭晓线索（进估值的数值类）：" + ("；".join(fmt_clue(c) for c in clues) if clues else "无"))
        got = rep.get("got_clues") or []
        if got:
            src = {"GIVEN": "公示", "BUY": "我买", "BID": "拍得"}
            L.append("    本局全部已揭晓（含显示类，已画在板面上）：")
            for g in got:
                v = f" = {g['value']:,}" if isinstance(g.get("value"), (int, float)) else (f" = {g['value']}" if g.get("value") else "")
                L.append(f"      第 {g.get('round') or '?'} 回合 {src.get(g.get('channel'), g.get('channel'))}：{g['text']}{v}")
        if rep.get("bid_leading"):
            L.append("    线索拍卖中你领先：" + "；".join(rep["bid_leading"]))
        if rep.get("preempt"):
            L.append(f"    ⚠ {rep['preempt']}")
        if rep.get("ref"):
            L.append(f"④ 参考估值 {money(rep['ref'][0])}~{money(rep['ref'][1])}：这是已揭示块各自可能价值的合计范围，"
                     f"整箱价值至少是下限。")
        src = f"（{rep['role_src']}）" if rep.get("role_src") else ""
        opp = f"；对手：{'、'.join(rep['opponents'])}（头像识别，? = 认不准）" if rep.get("opponents") else ""
        if rep.get("role_fact"):
            L.append(f"⑤ 角色{src}：{rep['role_fact']}{opp}")
        elif rs.get("role"):
            L.append(f"⑤ 角色{src}：{rs['role']}（技能揭示的块已在板面读数里）{opp}")
        else:
            L.append(f"⑤ 角色：没认出来，请在上方手选{opp}")
        notes = "；".join(e.get("notes") or [])
        L.append(f"⑥ 估值：按{rep.get('session')}场先验随机生成上万个完整盲盒，只保留与板面、线索、参考估值一致的，"
                 f"有效样本 {e.get('ess', '—')}。P10 {money(e.get('p10'))}、P50 {money(e['p50'])}、P90 {money(e.get('p90'))}，"
                 f"期望 {money(e['mean'])}。" + (f"注意：{notes}" if notes else "")
                 + (f"（读数和先验冲突，已{rep['fallback']}）" if rep.get("fallback") else ""))
        cd = e.get("cap_detail") or {}
        L.append(f"⑦ 出价上限 {money(e['cap'])} = min(估值 {cd.get('quantile', 0.33):.0%} 分位, 期望)。"
                 f"取低分位是为了防「赢家诅咒」：大家都在估，拍到手的人往往是估得最高的那个。")
        f = rep.get("formula") or {}
        if f:
            L.append(f"⑧ 博主单格公式对照：{money(f.get('estimate'))}（{'已校准' if f.get('calibrated') else '本场次未校准，只作参考'}）"
                     + (f"；{f.get('note')}" if f.get("warn") else ""))
        if rep.get("clue_rank"):
            L.append("⑨ 买线索排序（每花 1,000 能让估值标准差降多少；已按我方角色技能扣掉白买的信息）：")
            for o in rep["clue_rank"][:3]:
                L.append(f"    {o['text']}  {money(o['price'])}  → {o['score']}（{o.get('note', '')}）")
            if rep.get("clue_plan"):
                L.append(f"    结论：{rep['clue_plan']['reason']}（信息价值 ≈ 标准差下降 × {rep['clue_plan'].get('rate', 0.25)}，"
                         f"系数按角色和场次在 catalog/clue_rate.json 里设）")
        if "advice" in rep:
            fi, a = rep.get("final", {}), rep["advice"]
            L.append(f"⑨ 最终拍卖：当前各家出价 {', '.join(money(b) for b in fi.get('bids', []))}；"
                     f"我在第 {fi['my_row'] + 1 if fi.get('my_row') is not None else '?'} 行，剩 {fi.get('bids_left')} 次"
                     + (f"，起拍价 {money(fi['min_bid'])}（进最终拍卖时输入框的默认值）" if fi.get("min_bid") else "") + "。"
                     f"建议：{a['reason']}。放手价 {money(a['walkaway'])} = 再往上拍到也不赚（含 25% 溢价返还）。")
        return "\n".join(L)

    def show_settle(self, rep):
        if rep.get("pending"):
            return
        self.last_settle = rep
        tq = rep.get("truth_quantile")
        le = rep.get("last_estimate") or {}
        self.v_action.set(f"结算：盲盒价值 {money(rep.get('box_value'))}，成交 {money(rep.get('paid'))}")
        self.v_why.set("")
        self.v_settle.set(f"最后估值 P50 {money(le.get('p50'))}，真值在估值的 {tq:.0%} 分位" if tq is not None else "")
        self.btn_learn.config(state="normal" if rep.get("box_value") else "disabled")

    def learn(self):
        rep = self.last_settle or {}
        s = self.v_session.get()
        s = (self.pl.trk.session if self.pl else None) or ("大众" if s == "自动" else s)
        cnt = self.last_board_q or {}
        msg = (f"把这局记进 实测日志\\{s}.jsonl 并更新{s}场参数？\n\n盲盒 {money(rep.get('box_value'))}，成交 {money(rep.get('paid'))}\n"
               f"品质件数（最后一次板面读数）：" + " / ".join(f"{q} {cnt[q]}" for q in "CBASZ" if q in cnt)
               + "\n\n件数要和结算界面一致；不一致请点「否」，之后用 settle_log.py 手动记。")
        if not messagebox.askyesno("记录本局", msg):
            return
        try:
            from settle_log import log_settlement
            le = rep.get("last_estimate") or {}
            log_settlement(s, rep.get("box_value"), price=rep.get("paid"), counts=cnt or None,
                           my_role=(self.v_role.get() if self.v_role.get() in self.skills else (self.pl.role if self.pl else None)),
                           est={**le, "truth_q": rep.get("truth_quantile")}, note="GUI 确认")
            try:                                   # 顺带用全部实测日志重新校准买线索系数（角色×场次）
                from clue_rate import calibrate
                learned, _ = calibrate()
                k = f"{(self.v_role.get() if self.v_role.get() in self.skills else (self.pl.role if self.pl else None)) or '未选'}|{s}"
                extra = f"；买线索倍数 {learned[k]['m_用']}（{learned[k]['n']} 条样本）" if k in learned else ""
            except Exception as e:      # noqa: BLE001
                extra = f"；买线索系数校准失败：{e!r}"
            self.v_settle.set("已记录并学习" + extra)
            self.btn_learn.config(state="disabled")
        except Exception as e:      # noqa: BLE001
            messagebox.showerror("记录失败", repr(e))

    @staticmethod
    def _set_text(w, s):
        w.config(state="normal")
        w.delete("1.0", "end")
        w.insert("1.0", s)
        w.yview_moveto(0)          # 每次刷新都从第一行显示，不沿用上次的滚动位置
        w.config(state="disabled")


def main():
    try:      # 高分屏（4K）下字不糊：要在建窗口之前设
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        pass
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
