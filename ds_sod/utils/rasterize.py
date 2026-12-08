# -*- coding: utf-8 -*-
"""DS-SOD v2 掩码渲染器（任务 V0-1）

纯 numpy 实现的确定性几何渲染：把 DeepSeek 多模态大模型输出的
"结构化掩码 JSON"（多边形/框/点坐标）渲染成最终显著图。
无学习参数、不读原图像素——渲染器只是"画笔"。

对外接口：
  hard_rasterize(mask_json, H, W, conf_mult=True, point_sigma=10.0)
      硬渲染：多边形奇偶填充 / 矩形 / 高斯点，多实例并集，可选置信度乘子
  soft_rasterize(mask_json, H, W, alpha=2.0, conf_mult=True, point_sigma=10.0)
      软渲染：有符号距离场 + sigmoid（对顶点坐标可微，备用）
  render_overlay(image, S, alpha=0.4, color=(255,0,0))
      半透明红叠加图（SelfCheck 自修正闭环用）
  validate_geometry(mask_json) -> (cleaned, issues)
      坐标硬校验：坐标∈[0,1000]、多边形顶点 3~40、实例≤5、box 宽高>0；
      非法实例剔除并记录问题，保证渲染永不崩

Mask JSON 规范（MaskGen 输出，见设计文档 §2.2）：
{
  "instances": [
    {"category": "ship",     "geometry": "polygon", "polygon": [[x1,y1], ...], "confidence": 0.9},
    {"category": "building", "geometry": "box",     "box": [x, y, w, h],       "confidence": 0.8},
    {"category": "ship",     "geometry": "point",   "point": [x, y],           "confidence": 0.7}
  ],
  "none": false
}
坐标系：左上角 (0,0)，右下角 (1000,1000)；none=true 或实例为空 → 全零显著图。
"""
import json

import numpy as np

# ---- 几何协议常量（与 configs mllm 节保持一致）----
COORD_SPACE = 1000.0
MAX_INSTANCES = 5
MIN_VERTICES = 3
MAX_VERTICES = 40  # v1.5：24→40（0291 蜿蜒河流 24 顶点画不细）
MAX_INSTANCE_AREA = 0.85  # 单实例面积上限（试点 0125 树=全图四边形；GT 面积最大实测 0.779，零误伤）
MAX_MAP_COVERAGE = 0.85   # 最终显著图并集覆盖上限（试点 0462：滑行道+农田并集 0.96 爆图）


# ============================================================
# 输入校验
# ============================================================

def _as_dict(data):
    """容忍 LLM 返回 str/None；返回 dict 或 None"""
    if isinstance(data, str):
        try:
            parsed = json.loads(data)
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None
    return data if isinstance(data, dict) else None


def _num(v):
    """转 float；非法返回 None"""
    try:
        f = float(v)
        return None if (np.isnan(f) or np.isinf(f)) else f
    except (TypeError, ValueError):
        return None


def _clean_polygon(pts, idx, issues):
    """校验一个多边形：逐点合法性、范围裁剪、顶点数 3~24。失败返回 None"""
    if not isinstance(pts, list):
        issues.append({"index": idx, "code": "bad_polygon",
                       "msg": "polygon is not a list, instance dropped"})
        return None
    clean = []
    for p in pts:
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            issues.append({"index": idx, "code": "bad_vertex",
                           "msg": "vertex not [x,y], skipped"})
            continue
        x, y = _num(p[0]), _num(p[1])
        if x is None or y is None:
            issues.append({"index": idx, "code": "bad_vertex",
                           "msg": "vertex non-numeric, skipped"})
            continue
        if not (0 <= x <= COORD_SPACE and 0 <= y <= COORD_SPACE):
            issues.append({"index": idx, "code": "vertex_clipped",
                           "msg": f"vertex ({x:.1f},{y:.1f}) out of [0,1000], clipped"})
        clean.append([min(max(x, 0.0), COORD_SPACE),
                      min(max(y, 0.0), COORD_SPACE)])
    if len(clean) > MAX_VERTICES:
        issues.append({"index": idx, "code": "too_many_vertices",
                       "msg": f"{len(clean)} vertices > {MAX_VERTICES}, keep first {MAX_VERTICES}"})
        clean = clean[:MAX_VERTICES]
    if len(clean) < MIN_VERTICES:
        issues.append({"index": idx, "code": "too_few_vertices",
                       "msg": f"only {len(clean)} valid vertices < {MIN_VERTICES}, instance dropped"})
        return None
    # 面积拦截：全图型垃圾实例（鞋带公式，归一化面积）
    area = 0.5 * abs(sum(
        clean[i][0] * clean[(i + 1) % len(clean)][1]
        - clean[(i + 1) % len(clean)][0] * clean[i][1]
        for i in range(len(clean)))) / (COORD_SPACE ** 2)
    if area > MAX_INSTANCE_AREA:
        issues.append({"index": idx, "code": "oversized_instance",
                       "msg": f"polygon area {area:.2f} > {MAX_INSTANCE_AREA}, instance dropped"})
        return None
    return clean


def _clean_box(inst, idx, issues):
    """校验 box：优先 "box":[x,y,w,h]；兼容具名字段 {x,y,w,h}（模型格式漂移宽容）"""
    b = inst.get("box")
    if b is None and all(k in inst for k in ("x", "y", "w", "h")):
        b = [inst["x"], inst["y"], inst["w"], inst["h"]]
        issues.append({"index": idx, "code": "box_named_fields",
                       "msg": "box given as named fields {x,y,w,h}, accepted"})
    if not isinstance(b, (list, tuple)) or len(b) != 4:
        issues.append({"index": idx, "code": "bad_box",
                       "msg": "box not [x,y,w,h], instance dropped"})
        return None
    vals = [_num(v) for v in b]
    if any(v is None for v in vals):
        issues.append({"index": idx, "code": "bad_box",
                       "msg": "box has non-numeric values, instance dropped"})
        return None
    x, y, w, h = vals
    x = min(max(x, 0.0), COORD_SPACE)
    y = min(max(y, 0.0), COORD_SPACE)
    w = min(max(w, 0.0), COORD_SPACE - x)
    h = min(max(h, 0.0), COORD_SPACE - y)
    if w <= 0 or h <= 0:
        issues.append({"index": idx, "code": "empty_box",
                       "msg": f"box w={w:.1f} h={h:.1f} not positive, instance dropped"})
        return None
    if w * h / (COORD_SPACE ** 2) > MAX_INSTANCE_AREA:
        issues.append({"index": idx, "code": "oversized_instance",
                       "msg": f"box area {w * h / COORD_SPACE ** 2:.2f} > {MAX_INSTANCE_AREA}, instance dropped"})
        return None
    return [x, y, w, h]


def _clean_point(inst, idx, issues):
    """校验 point：优先 "point":[x,y]；兼容具名字段 {x,y} 与单顶点 polygon（格式漂移宽容）"""
    p = inst.get("point")
    if p is None and all(k in inst for k in ("x", "y")):
        p = [inst["x"], inst["y"]]
        issues.append({"index": idx, "code": "point_named_fields",
                       "msg": "point given as named fields {x,y}, accepted"})
    if p is None:
        poly = inst.get("polygon")
        if isinstance(poly, list) and len(poly) == 1:
            p = poly[0]
            issues.append({"index": idx, "code": "point_as_polygon",
                           "msg": "point given as single-vertex polygon, accepted"})
    if not isinstance(p, (list, tuple)) or len(p) != 2:
        issues.append({"index": idx, "code": "bad_point",
                       "msg": "point not [x,y], instance dropped"})
        return None
    x, y = _num(p[0]), _num(p[1])
    if x is None or y is None:
        issues.append({"index": idx, "code": "bad_point",
                       "msg": "point non-numeric, instance dropped"})
        return None
    return [min(max(x, 0.0), COORD_SPACE), min(max(y, 0.0), COORD_SPACE)]


def validate_geometry(mask_json):
    """硬校验 MaskGen JSON → (cleaned, issues)

    规则：实例 ≤5（多出截断）；geometry ∈ {polygon, box, point}；
    坐标裁剪进 [0,1000]；多边形顶点 3~24；box 宽高 >0；
    confidence 裁剪进 [0,1]。全部非法 → none=true（全零图）。
    """
    issues = []
    data = _as_dict(mask_json)
    if data is None:
        return ({"instances": [], "none": True},
                [{"index": -1, "code": "bad_root",
                  "msg": "root is not a JSON object, treated as none"}])

    none_flag = bool(data.get("none", False))
    raw = data.get("instances")
    if not isinstance(raw, list):
        raw = []
        issues.append({"index": -1, "code": "no_instances",
                       "msg": "instances missing or not a list"})
    if len(raw) > MAX_INSTANCES:
        issues.append({"index": -1, "code": "too_many_instances",
                       "msg": f"{len(raw)} instances > cap {MAX_INSTANCES}, "
                              f"keep first {MAX_INSTANCES}"})
        raw = raw[:MAX_INSTANCES]

    cleaned = []
    for i, inst in enumerate(raw):
        if not isinstance(inst, dict):
            issues.append({"index": i, "code": "bad_instance",
                           "msg": "instance is not an object, dropped"})
            continue
        geo = inst.get("geometry")
        conf = _num(inst.get("confidence", 1.0))
        if conf is None:
            conf = 1.0
            issues.append({"index": i, "code": "bad_conf",
                           "msg": "confidence non-numeric, default 1.0"})
        if not (0.0 <= conf <= 1.0):
            issues.append({"index": i, "code": "conf_clipped",
                           "msg": f"confidence {conf:.2f} out of [0,1], clipped"})
            conf = min(max(conf, 0.0), 1.0)

        new = {"geometry": geo, "confidence": conf}
        if "category" in inst and isinstance(inst["category"], str):
            new["category"] = inst["category"]

        if geo == "polygon":
            poly = _clean_polygon(inst.get("polygon"), i, issues)
            if poly is None:
                continue
            new["polygon"] = poly
        elif geo == "box":
            box = _clean_box(inst, i, issues)
            if box is None:
                continue
            new["box"] = box
        elif geo == "point":
            pt = _clean_point(inst, i, issues)
            if pt is None:
                continue
            new["point"] = pt
        else:
            issues.append({"index": i, "code": "bad_geometry",
                           "msg": f"unknown geometry '{geo}', instance dropped"})
            continue
        cleaned.append(new)

    if not cleaned:
        none_flag = True
        issues.append({"index": -1, "code": "empty",
                       "msg": "no valid instances, treated as none (all-zero map)"})
    return {"instances": cleaned, "none": none_flag}, issues


# ============================================================
# 几何绘制原语（纯 numpy，确定性）
# ============================================================

def _map_poly(pts, H, W):
    """[0,1000] 归一化顶点 → 像素浮点坐标 Nx2（裁剪进图像）"""
    c = np.asarray(pts, dtype=np.float64)
    c = c * np.array([(W - 1) / COORD_SPACE, (H - 1) / COORD_SPACE])
    return np.clip(c, 0.0, [W - 1, H - 1])


def _map_box(box, H, W):
    """[0,1000] 归一化 box → 像素 (x0,y0,w,h)"""
    x, y, w, h = box
    s = np.array([(W - 1) / COORD_SPACE, (H - 1) / COORD_SPACE])
    return x * s[0], y * s[1], w * s[0], h * s[1]


def _fill_polygon(pts_pix, shape):
    """多边形填充：奇偶规则射线法（even-odd），纯 numpy。

    对每个像素从该点向右发水平射线，数其穿过多少条边：
    奇数条 → 内部。为加速只在该多边形包围盒内计算。
    """
    H, W = shape
    x = pts_pix[:, 0]
    y = pts_pix[:, 1]
    x0 = max(0, int(np.floor(x.min())))
    x1 = min(W, int(np.ceil(x.max())) + 1)
    y0 = max(0, int(np.floor(y.min())))
    y1 = min(H, int(np.ceil(y.max())) + 1)
    if x1 <= x0 or y1 <= y0:
        return np.zeros(shape, dtype=np.float32)

    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    inside = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    n = len(x)
    for i in range(n):
        x1v, y1v = x[i], y[i]
        x2v, y2v = x[(i + 1) % n], y[(i + 1) % n]
        if y1v == y2v:          # 水平边不参与射线计数
            continue
        cond = (y1v > yy) != (y2v > yy)
        xint = (x2v - x1v) * (yy - y1v) / (y2v - y1v) + x1v
        inside ^= cond & (xx < xint)

    m = np.zeros(shape, dtype=np.float32)
    m[y0:y1, x0:x1] = inside.astype(np.float32)
    return m


def _fill_box(xywh_pix, shape):
    """矩形填充（numpy 切片）；端点做 ±0.5 像素扩展（光栅化惯例），
    保证 [0,0,1000,1000] 这类全图框能覆盖到最后一列/行像素中心。"""
    H, W = shape
    x0, y0, w, h = xywh_pix
    xa = min(max(int(np.floor(x0 - 0.5)), 0), W - 1)
    ya = min(max(int(np.floor(y0 - 0.5)), 0), H - 1)
    xb = min(max(int(np.ceil(x0 + w + 0.5)), xa + 1), W)
    yb = min(max(int(np.ceil(y0 + h + 0.5)), ya + 1), H)
    m = np.zeros(shape, dtype=np.float32)
    m[ya:yb, xa:xb] = 1.0
    return m


def _fill_point(c_pix, shape, sigma):
    """高斯圆盘（小目标专用）"""
    H, W = shape
    cx, cy = float(c_pix[0]), float(c_pix[1])
    r = int(np.ceil(3 * sigma))
    x0 = max(0, int(np.floor(cx - r)))
    x1 = min(W, int(np.ceil(cx + r)) + 1)
    y0 = max(0, int(np.floor(cy - r)))
    y1 = min(H, int(np.ceil(cy + r)) + 1)
    m = np.zeros(shape, dtype=np.float32)
    if x1 > x0 and y1 > y0:
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
        m[y0:y1, x0:x1] = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2)
                                 / (2.0 * sigma ** 2)).astype(np.float32)
    return m


def _sdf_polygon(pts_pix, shape):
    """多边形有符号距离场：内部为正、外部为负（供软渲染）"""
    sign = _fill_polygon(pts_pix, shape) * 2.0 - 1.0   # +1 内 / -1 外
    H, W = shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    d = np.full((H, W), np.inf, dtype=np.float64)
    n = len(pts_pix)
    for i in range(n):
        ax, ay = pts_pix[i]
        bx, by = pts_pix[(i + 1) % n]
        abx, aby = bx - ax, by - ay
        denom = abx * abx + aby * aby + 1e-12
        t = np.clip(((xx - ax) * abx + (yy - ay) * aby) / denom, 0.0, 1.0)
        px, py = ax + t * abx, ay + t * aby
        d = np.minimum(d, np.sqrt((xx - px) ** 2 + (yy - py) ** 2))
    return sign * d.astype(np.float32)


def _sdf_box(xywh_pix, shape):
    """矩形有符号距离场：内部为正（标准 rect SDF 变号）"""
    H, W = shape
    x0, y0, w, h = xywh_pix
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    qx = np.abs(xx - (x0 + w / 2.0)) - w / 2.0
    qy = np.abs(yy - (y0 + h / 2.0)) - h / 2.0
    d_out = np.sqrt(np.maximum(qx, 0.0) ** 2 + np.maximum(qy, 0.0) ** 2)
    d_in = np.minimum(np.maximum(qx, qy), 0.0)
    return (-(d_out + d_in)).astype(np.float32)   # 内部为正


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# ============================================================
# 对外接口
# ============================================================

def _union_with_guard(masks_conf, H, W, max_coverage):
    """按置信度降序贪心求并集；跳过会令并集覆盖(S>0.5)超过 max_coverage 的低置信实例。

    masks_conf: [(confidence, mask), ...]；单实例面积已被 validate 限 ≤0.85，
    此守卫专门防"多实例并集爆炸"（试点 0462：滑行道+农田并集 0.96）。
    """
    masks_conf = sorted(masks_conf, key=lambda t: -t[0])
    out = np.zeros((H, W), dtype=np.float32)
    for _conf, m in masks_conf:
        cand = np.maximum(out, m)
        if out.any() and float((cand > 0.5).mean()) > max_coverage:
            continue
        out = cand
    return np.clip(out, 0.0, 1.0)


def hard_rasterize(mask_json, H, W, conf_mult=True, point_sigma=10.0,
                   max_coverage=MAX_MAP_COVERAGE):
    """硬渲染：Mask JSON → 显著图 [0,1]^{H×W}

    polygon → 奇偶填充；box → 矩形；point → 高斯圆盘；
    多实例按并集（max）合并；conf_mult=True 时各实例掩码乘其 confidence。
    none=true 或无合法实例 → 全零图。
    并集覆盖守卫：最终显著图覆盖(S>0.5)不超过 max_coverage。
    """
    data, _ = validate_geometry(mask_json)
    if data["none"]:
        return np.zeros((H, W), dtype=np.float32)
    masks = []
    for inst in data["instances"]:
        geo = inst["geometry"]
        conf = float(inst["confidence"])
        if geo == "polygon":
            m = _fill_polygon(_map_poly(inst["polygon"], H, W), (H, W))
        elif geo == "box":
            m = _fill_box(_map_box(inst["box"], H, W), (H, W))
        else:  # point
            m = _fill_point(_map_poly([inst["point"]], H, W)[0], (H, W),
                            sigma=point_sigma)
        if conf_mult:
            m = m * conf
        masks.append((conf, m))
    return _union_with_guard(masks, H, W, max_coverage)


def soft_rasterize(mask_json, H, W, alpha=2.0, conf_mult=True, point_sigma=10.0,
                   max_coverage=MAX_MAP_COVERAGE):
    """软渲染：SDF + sigmoid，边界 1~2 像素软过渡，对顶点坐标可微（备用）

    polygon/box → S(p) = σ(α·d(p))，d 为有符号距离（内部为正）；
    point → 高斯圆盘（同硬渲染）。同样带并集覆盖守卫。
    """
    data, _ = validate_geometry(mask_json)
    if data["none"]:
        return np.zeros((H, W), dtype=np.float32)
    masks = []
    for inst in data["instances"]:
        geo = inst["geometry"]
        conf = float(inst["confidence"])
        if geo == "polygon":
            d = _sdf_polygon(_map_poly(inst["polygon"], H, W), (H, W))
            m = _sigmoid(alpha * d).astype(np.float32)
        elif geo == "box":
            d = _sdf_box(_map_box(inst["box"], H, W), (H, W))
            m = _sigmoid(alpha * d).astype(np.float32)
        else:  # point
            m = _fill_point(_map_poly([inst["point"]], H, W)[0], (H, W),
                            sigma=point_sigma)
        if conf_mult:
            m = m * conf
        masks.append((conf, m))
    return _union_with_guard(masks, H, W, max_coverage)


def render_overlay(image, S, alpha=0.4, color=(255, 0, 0)):
    """半透明彩色叠加：显著区域 S=1 处按 alpha 混合 color，S=0 处保持原图。

    image: uint8/float，灰度或 RGB (H,W) / (H,W,3)；S: [0,1] 或 0-255。
    返回 uint8 RGB (H,W,3)。SelfCheck 闭环用它生成回喂 DeepSeek 的渲染图。
    """
    img = np.asarray(image)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    img = img.astype(np.float32)
    s = np.asarray(S, dtype=np.float32)
    if s.max() > 1.0:
        s = s / 255.0
    s = np.clip(s, 0.0, 1.0)[..., None]
    c = np.asarray(color, dtype=np.float32).reshape(1, 1, 3)
    out = img * (1.0 - alpha * s) + c * (alpha * s)
    return np.clip(out, 0, 255).astype(np.uint8)
