# -*- coding: utf-8 -*-
"""代码热更新：改了 catalog 里的 .py，不用关掉助手重开。

助手窗口每隔一两秒问一次 changed()：有文件变了，就在两局之间（不在对局中）调用 reload_changed()：
  1. 按依赖顺序 importlib.reload 变了的模块（底层的先）；
  2. 别的模块用 `from X import f` 拿到的旧函数 / 旧常量，换成新的；
  3. 已经建好的对象（读屏 Pipeline、Tracker、Executor、AutoLoop 等）把 __class__ 换成新类，方法立刻用新版，
     对象里的状态（本局线索、出价记录、热键、线程）原样保留。
出错就保留旧代码继续跑，并把错误原因返回给窗口显示。

不热更新的：gui.py / gui_auto.py（界面本身，改了仍要重启）、mcp_server.py（Claude 那边每次会话自己重启）。
数据文件 priors.json / auto_config.json 本来就是每次用时读或按修改时间同步，不需要这里管。
"""
from __future__ import annotations

import importlib
import sys
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
# 依赖顺序：被别人 import 的放前面
ORDER = ["layout", "phase", "gamepad_input", "engine", "board_cv", "settle_log", "decision",
         "llm_advisor", "actions", "live", "autoloop"]
_SIMPLE = (type(None), bool, int, float, str, bytes)

_mtimes: dict[str, float] = {}


def _mtime(name):
    try:
        return (HERE / f"{name}.py").stat().st_mtime
    except OSError:
        return None


def snapshot():
    """记下当前各模块文件的修改时间（窗口启动时调一次）。"""
    for n in ORDER:
        if n in sys.modules:
            _mtimes[n] = _mtime(n)


def changed() -> list[str]:
    out = []
    for n in ORDER:
        if n not in sys.modules:
            continue
        m = _mtime(n)
        if n not in _mtimes:
            _mtimes[n] = m
        elif m is not None and m != _mtimes[n]:
            out.append(n)
    return out


def _our_modules():
    for name, mod in list(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if f and Path(f).resolve().parent == HERE:
            yield name, mod


def _rebind_names(old_vars: dict, new_mod):
    """别的模块 `from new_mod import x` 拿到的旧对象换成新的（按「同名且是同一个旧对象」判断）。"""
    n = 0
    for _, mod in _our_modules():
        if mod is new_mod:
            continue
        d = vars(mod)
        for k, v in list(d.items()):
            if isinstance(v, _SIMPLE) or k.startswith("__"):
                continue
            if k in old_vars and old_vars[k] is v and hasattr(new_mod, k):
                d[k] = getattr(new_mod, k)
                n += 1
    return n


def _rebind_instances(roots, modname, new_mod, depth=3):
    """从 roots 出发往下找几层，类定义在 modname 里的对象换成新类。"""
    seen, n = set(), 0

    def walk(o, d):
        nonlocal n
        if id(o) in seen or d < 0:
            return
        seen.add(id(o))
        cls = type(o)
        if getattr(cls, "__module__", None) == modname:
            new_cls = getattr(new_mod, cls.__name__, None)
            if isinstance(new_cls, type) and new_cls is not cls:
                try:
                    o.__class__ = new_cls
                    n += 1
                except TypeError:
                    pass
        if isinstance(o, (list, tuple, set)):
            kids = list(o)
        elif isinstance(o, dict):
            kids = list(o.values())
        else:
            dd = getattr(o, "__dict__", None)
            kids = list(dd.values()) if isinstance(dd, dict) else []
        for v in kids:
            if isinstance(v, _SIMPLE + (type, types.ModuleType, types.FunctionType, types.MethodType, types.BuiltinFunctionType)):
                continue
            walk(v, d - 1)

    for r in roots:
        walk(r, depth)
    return n


def reload_changed(roots=(), names=None) -> tuple[list[str], list[str]]:
    """重新加载变了的模块。返回 (加载成功的说明, 失败的说明)。"""
    names = names if names is not None else changed()
    ok, bad = [], []
    for n in [x for x in ORDER if x in names]:
        mod = sys.modules.get(n)
        if mod is None:
            continue
        old = dict(vars(mod))
        t0 = time.time()
        try:
            new = importlib.reload(mod)
        except Exception as e:          # noqa: BLE001  语法错误等：模块对象可能已半更新，把旧内容放回去
            vars(mod).clear()
            vars(mod).update(old)
            bad.append(f"{n}.py 加载失败，继续用旧代码：{e!r}")
            _mtimes[n] = _mtime(n)       # 同一版不反复报；再保存一次会重试
            continue
        k = _rebind_names(old, new)
        i = _rebind_instances(roots, n, new)
        _mtimes[n] = _mtime(n)
        ok.append(f"{n}.py（{(time.time() - t0) * 1000:.0f} ms，换了 {k} 处引用、{i} 个对象）")
    return ok, bad
