# -*- coding: utf-8 -*-
"""T2 进度状态写入器（供 build_gridbank.py / predict_t2.py / run_t2.py 共用）

状态文件被 t2_dashboard.html 轮询，因此采用"读-改-写 + 原子替换"，
避免多个进程同时更新不同阶段时互相覆盖。
所有时间字段都是 epoch 秒，页面自己算 ETA，这样即使页面刷新也不丢进度。
"""
import json
import os
import time
from pathlib import Path


def read_state(path):
    p = Path(path)
    if not p.exists():
        return {"stages": {}, "updated": time.time()}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {"stages": {}, "updated": time.time()}


def write_state(path, st):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    st["updated"] = time.time()
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, p)


class ProgressWriter:
    """把某个阶段的进度写进共享状态文件的对应槽位。

    stage : 阶段 id（如 "A" / "B" / "C"）
    total : 总量；done/total 驱动进度条
    """

    def __init__(self, state_path, stage, task, total=0, unit="", out_dir="", extra=None):
        self.path = Path(state_path)
        self.stage = stage
        self.t0 = time.time()
        st = read_state(self.path)
        st.setdefault("stages", {})[stage] = {
            "id": stage, "task": task, "status": "running",
            "total": int(total), "done": 0, "unit": unit,
            "out_dir": str(out_dir),
            "started": self.t0, "finished": None, "elapsed": 0.0,
            "note": "", "log": [],
            "extra": extra or {},
        }
        write_state(self.path, st)

    def log(self, msg, keep=60):
        st = read_state(self.path)
        s = st.get("stages", {}).get(self.stage)
        if not s:
            return
        s.setdefault("log", []).append({"t": time.time(), "msg": str(msg)})
        s["log"] = s["log"][-keep:]
        write_state(self.path, st)

    def update(self, done, elapsed=None, note="", extra=None):
        st = read_state(self.path)
        s = st.get("stages", {}).get(self.stage)
        if not s:
            return
        s["done"] = int(done)
        s["elapsed"] = float(elapsed if elapsed is not None else time.time() - self.t0)
        if note:
            s["note"] = note
        if extra:
            s["extra"].update(extra)
        write_state(self.path, st)

    def finish(self, note="", status="done"):
        st = read_state(self.path)
        s = st.get("stages", {}).get(self.stage)
        if not s:
            return
        s["status"] = status
        s["done"] = s["total"] if status == "done" and s["total"] else s["done"]
        s["elapsed"] = time.time() - self.t0
        s["finished"] = time.time()
        if note:
            s["note"] = note
        write_state(self.path, st)


def set_plan(state_path, plan):
    """写入阶段清单（供页面显示"待运行/运行中/已完成"）。"""
    st = read_state(state_path)
    st["plan"] = plan
    write_state(state_path, st)
