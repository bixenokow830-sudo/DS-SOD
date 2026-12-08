# -*- coding: utf-8 -*-
"""DeepSeek 视觉 API 客户端与提示词模板

v2（当前主线，MLLM 直接生成显著图，见《DS-SOD_v2_MLLM生成显著图_设计文档.md》§2）：
  PROMPTGEN_PROMPT      Pass1 提示词生成（显著性命题，AI 生成的提示词）
  MASKGEN_PROMPT        Pass2 掩码生成（多边形/框/点 JSON）—— build_maskgen_prompt(pass1)
  ZOOMIN_PROMPT         Pass2.5 局部放大精修多边形
  SELFCHECK_PROMPT      阶段3 自修正闭环 —— build_selfcheck_prompt(n_instances)

v1（存档，CNN+LLM 先验路线，不再使用）：
  PRIOR_PROMPT / DIAG_PROMPT

几何 JSON 的坐标硬校验在 utils/rasterize.py 的 validate_geometry()。
"""
import base64
import json
import mimetypes
import os
import re
from pathlib import Path

from openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# 固定类别词典（防类别词漂移，写进论文）
CATEGORY_DICT = [
    "ship", "airplane", "vehicle", "building", "river", "island",
    "playground", "road", "bridge", "tree", "storage tank",
    "harbor", "farmland", "cloud shadow", "none",
]

# 难例标签分类法（用于场景分组评测）
CHALLENGE_TAG_DICT = [
    "low_contrast", "shadow", "multiple_objects", "large_object",
    "similar_spectrum", "small_object", "clutter", "none",
]

# ============================================================
# v2 模板
# ============================================================

# Pass1：AI 链式生成提示词第一步（显著性命题，只出语义不出坐标）
# v1.2：加背景排除规则（试点 GT 对比证实：含水图占最差样本 9/10，主因是
# 模型把"水面与周围对比"误判为显著，而人类显著标注优先独立物体）
PROMPTGEN_PROMPT = """你是一名光学遥感图像显著性分析专家。请观察这张遥感图像，
先思考"哪些目标最吸引人类注意力、为什么"，再严格按 JSON 输出
（不要输出任何 JSON 以外的文字）：
{{
  "reasoning": "一句英文思考过程，说明显著性与理由",
  "salient_instances": [
    {{"category": "ship", "reason": "与深色海面形成强对比", "location_hint": "画面中部偏左"}}
  ],
  "challenge_tags": ["similar_spectrum"]
}}
规则：
- category 只能从词典选择：{cats}
- salient_instances 按显著程度降序，最多 5 个；无显著目标时 category 为 "none" 且列表为空
- location_hint 用自然语言描述方位，禁止输出坐标
- 背景排除：当画面中存在船、飞机、车辆、建筑、码头等前景物体时，水面（海、湖、
  宽阔河道）只是背景，绝不列为显著；跑道、滑行道、停机坪、广场等大型人工表面
  同样只是背景，显著的是其上的飞机/车辆等物体本身
- 河湖特判：蜿蜒穿过陆地的河流、形状独特或与周围强烈对比的湖泊，如果它是画面中
  唯一的主体且没有更强的独立物体，可以并应当列为显著（category=river）
- 大面积连续地表覆盖（森林冠层、农田、大水面）不是独立目标，除非它就是上述唯一主体
- 显著目标应优先选择独立物体（ship/airplane/vehicle/building/storage tank/bridge/
  island/tree/playground），而不是大面积连续背景（水域/农田/道路）；背景只有在
  它是画面唯一视觉主体时才可作为显著类别
- 粒度：每个显著目标都是独立的完整物体；显著区域是物体本身的轮廓，不应包含
  其附着的大块地面/水面/场地
- challenge_tags 从词典选择：{tags}
""".format(cats=", ".join(CATEGORY_DICT), tags=", ".join(CHALLENGE_TAG_DICT))

# Pass2：据 Pass1 提示词输出带坐标的几何掩码（{pass1_json} 由 build_maskgen_prompt 填充）
# v1.1：schema 明确列出 box/point 的数组写法（试点发现模型会漂移到具名字段）
MASKGEN_PROMPT = """这是一张光学遥感图像，以下是先前分析得到的显著性提示词：
{pass1_json}

请根据提示词，为每个显著目标给出精确的几何掩码，严格按 JSON 输出：
{{
  "instances": [
    {{"category": "ship", "geometry": "polygon",
     "polygon": [[x1, y1], [x2, y2], ...], "confidence": 0.9}},
    {{"category": "building", "geometry": "box",
     "box": [x, y, w, h], "confidence": 0.8}},
    {{"category": "vehicle", "geometry": "point",
     "point": [x, y], "confidence": 0.7}}
  ],
  "none": false
}}
规则：
1. 坐标系：图像左上角为 (0,0)，右下角为 (1000,1000)，坐标一律用 [0,1000] 内的整数
2. geometry 三选一，字段名与格式严格如下：
   - polygon：顶点坐标数组，最多 40 个顶点，逆时针，贴合目标边界
   - box：必须是 [左上角x, 左上角y, 宽w, 高h] 四个数的数组，例如 "box": [100, 200, 50, 80]
   - point：必须是 [中心x, 中心y] 两个数的数组，例如 "point": [500, 500]，仅用于极小目标
3. 每个显著目标一个实例（与提示词一一对应，最多 5 个），按显著性降序排列
4. 若图中无显著目标，输出 {{"instances": [], "none": true}}
5. 多边形必须闭合且不自交；禁止输出 JSON 以外的文字解释
6. 提示词中列出的每个显著目标都必须输出一个对应实例；若你认为某目标不够显著，
   保留该实例并把 confidence 降到 0.3~0.5，禁止直接删除
7. 多边形顶点数应贴合轮廓复杂度：普通目标 8~24 个顶点，蜿蜒河流等极复杂轮廓
   可用 24~40 个顶点；简单形状可以少于 12
8. confidence 语义：主要显著目标 0.8~1.0，次要目标 0.5~0.8，疑似目标 0.3~0.5
9. point 仅用于几乎不可分辨的极小目标（占画面面积 <0.5%）；
   可见的小目标（船、车、飞机等）必须用 4~10 个顶点的小 polygon 贴合其轮廓，
   禁止对可见目标使用 point
10. 每个实例的掩码必须贴合该物体本身的轮廓，禁止用一个实例覆盖"物体+周围大块
    地面/水面/场地"；一个实例对应一个物体
"""

# Pass2.5：裁剪放大后的局部精修（自包含 schema，无需上下文）
ZOOMIN_PROMPT = """下图是从一张光学遥感图像中裁剪并放大 2 倍的局部区域。
局部坐标系同样为：左上角 (0,0)，右下角 (1000,1000)，坐标一律用 [0,1000] 内的整数。
请为裁剪区域内唯一的目标输出更精细的多边形掩码，严格按 JSON 输出：
{
  "instances": [
    {"category": "ship", "geometry": "polygon",
     "polygon": [[x1, y1], [x2, y2]], "confidence": 0.9}
  ],
  "none": false
}
规则：
- 最多 40 个顶点，逆时针，贴合目标真实边界
- 只贴合目标本身的轮廓，禁止包含周围的水面、地面、阴影、尾迹等背景
- 若裁剪区域内没有显著目标，输出 {"instances": [], "none": true}
- 禁止输出 JSON 以外的文字解释
"""

# 阶段3：自修正闭环（{count_line} 由 build_selfcheck_prompt 填充）
# v2：加 keep 通道 + 最小改动原则（v1 试点中模型倾向"全删"，MAE 假改善）
SELFCHECK_PROMPT = """这是同一张光学遥感图像，红色半透明区域是当前显著图的渲染结果。
{count_line}
请找出错误并输出修正，严格按 JSON：
{{
  "keep":   [1],
  "add":    [{{"category": "ship", "geometry": "polygon", "polygon": [[x1, y1]], "confidence": 0.8}}],
  "remove": [1],
  "refine": [{{"index": 0, "geometry": "polygon", "polygon": [[x1, y1]]}}]
}}
规则：
- keep：位置和形状都正确、无需修改的实例编号列表（从 1 开始）
- add：当前显著图中漏掉的显著目标（0~3 个，格式与掩码生成阶段一致，坐标 [0,1000]）
- remove：应当删除的错误实例编号列表（从 1 开始）；只有当实例完全不落在任何
  显著目标上时才删除
- refine：需要替换几何形状的实例编号 + 新几何
- 修正目标是【最小改动】：正确的实例必须列入 keep，禁止因边界不够完美就删除
  整个实例；能用 refine 修的就不要 remove
- 若显著图已完全正确，keep 列出全部实例编号，其余三项为空数组
- 禁止输出 JSON 以外的文字解释
"""


def build_maskgen_prompt(pass1) -> str:
    """Pass2 模板填充：把 Pass1 的完整 JSON 粘进提示词"""
    if isinstance(pass1, dict):
        pass1 = json.dumps(pass1, ensure_ascii=False, indent=1)
    return MASKGEN_PROMPT.format(pass1_json=pass1)


def build_selfcheck_prompt(n_instances: int) -> str:
    """SelfCheck 模板填充：告知当前实例编号范围（1~n），保证 remove/refine 索引可用"""
    if n_instances > 0:
        count_line = f"当前显著图共有 {n_instances} 个实例（编号 1~{n_instances}）。"
    else:
        count_line = "当前显著图没有任何实例。"
    return SELFCHECK_PROMPT.format(count_line=count_line)


# Hybrid 版 SelfCheck：对 box/point 提示做修正（{count_line} 由 builder 填充）
SELFCHECK_HYBRID_PROMPT = """这是同一张光学遥感图像，红色半透明区域是当前显著图的渲染结果。
{count_line}
请找出错误并输出修正，严格按 JSON：
{{
  "keep":   [1],
  "add":    [{{"category": "ship", "geometry": "box", "box": [x, y, w, h], "confidence": 0.8}}],
  "remove": [1],
  "refine": [{{"index": 1, "box": [x, y, w, h]}}]
}}
规则：
- keep：位置和形状都正确的目标框编号列表（从 1 开始）
- add：当前显著图中漏掉的显著目标（0~3 个），box=[左上角x, 左上角y, 宽w, 高h]，坐标 [0,1000] 内整数
- remove：应当删除的错误框编号列表（从 1 开始）；只有当框完全不落在任何显著目标上时才删除
- refine：需要修正的目标框编号（从 1 开始）+ 新的 box 坐标
- 修正目标是【最小改动】：正确的框必须列入 keep；能用 refine 修的就不要 remove
- 若显著图已完全正确，keep 列出全部框编号，其余三项为空数组
- 禁止输出 JSON 以外的文字解释
"""


def build_selfcheck_hybrid_prompt(n_boxes: int) -> str:
    if n_boxes > 0:
        count_line = f"当前显著图共有 {n_boxes} 个目标框（编号 1~{n_boxes}）。"
    else:
        count_line = "当前显著图没有任何目标框。"
    return SELFCHECK_HYBRID_PROMPT.format(count_line=count_line)


# v2 system 消息：抑制逐步推理，压缩思考 token（试点实测 -31%）
SYSTEM_V2 = ("你是光学遥感显著性分析专家。"
             "直接输出最终 JSON 对象，禁止任何逐步推理、思考过程或解释性文字。")


# ============================================================
# v1 存档模板（CNN+LLM 先验路线，不再使用）
# ============================================================

# ---- 先验生成模板（v1） ----
PRIOR_PROMPT = """You are an expert in saliency analysis of optical remote sensing images.
Look at this remote sensing image and judge which object(s) attract human attention most.
Respond with ONLY a JSON object (no other text) in this exact schema:
{
  "salient_categories": ["ship"],
  "appearance": "a white cargo ship on dark sea with strong contrast, slightly left of center",
  "challenges": ["sea glare interference", "possible small objects"],
  "challenge_tags": ["similar_spectrum"],
  "coarse_hint": "salient object is slightly left of center"
}
Rules:
- "salient_categories": 1-3 category names in decreasing saliency order, chosen ONLY from: """ + ", ".join(CATEGORY_DICT) + """. Use ["none"] if there is no salient object.
- "appearance": one English sentence describing the salient object's appearance and rough location.
- "challenges": 0-3 short English phrases describing detection difficulties in this image.
- "challenge_tags": 0-3 tags chosen ONLY from: """ + ", ".join(CHALLENGE_TAG_DICT) + """.
- "coarse_hint": rough location description only. NEVER output pixel coordinates.
"""

# ---- 诊断模板（v1） ----
DIAG_PROMPT = """This is an optical remote sensing image with its current saliency prediction overlaid:
the red semi-transparent regions are what the model predicts as salient.
Carefully compare the overlay with the image and identify errors in the prediction.
Respond with ONLY a JSON object (no other text) in this exact schema:
{
  "missed": ["a small ship in the lower left is not highlighted"],
  "false_positive": ["the rooftop area in the upper right is wrongly highlighted"],
  "boundary_issue": ["the boundary of the ship is imprecise"]
}
Rules:
- "missed": 0-2 short English descriptions of salient objects that are MISSING (not highlighted).
- "false_positive": 0-2 short English descriptions of regions wrongly highlighted.
- "boundary_issue": 0-2 short English descriptions of imprecise boundaries.
- Describe locations in natural language ("lower left"); NEVER output pixel coordinates.
- If the prediction looks correct, use empty lists.
"""


# ============================================================
# API 客户端
# ============================================================

def _load_key() -> str:
    key = os.getenv("DEEPSEEK_API_KEY")
    if key:
        return key
    env_file = PROJECT_ROOT / "secrets.env"
    if not env_file.is_file():
        raise RuntimeError("Set the DEEPSEEK_API_KEY environment variable.")
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("DEEPSEEK_API_KEY="):
            return line.split("=", 1)[1]
    raise RuntimeError("DEEPSEEK_API_KEY not found in secrets.env")


_client = None


def get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=_load_key(), base_url="https://api.deepseek.com")
    return _client


def encode_image_b64(path: Path, detail: str = "low") -> str:
    mime = mimetypes.guess_type(str(path))[0] or "image/jpeg"
    data = base64.b64encode(path.read_bytes()).decode()
    return f"data:{mime};base64,{data}"


def _extract_json(text: str):
    """从可能带代码块/多余文字的回复中提取首个 JSON 对象；失败返回 None"""
    if not text:
        return None
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t)
        t = re.sub(r"\s*```$", "", t).strip()
    try:
        parsed = json.loads(t)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        pass
    i, j = t.find("{"), t.rfind("}")
    if i >= 0 and j > i:
        try:
            parsed = json.loads(t[i:j + 1])
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            pass
    return None


def call_vision_json_parts(
    parts,
    model: str = "deepseek-v4-flash-vision-exp",
    detail: str = "high",
    max_tokens: int = 16000,
    temperature: float = 0.0,
    max_attempts: int = 3,
    system: str = "",
    usage_cb=None,
):
    """多部分（多图 + 文本交错）视觉调用，供 in-context 示例实验使用

    parts: [{"type": "text", "text": str} | {"type": "image", "path": Path}, ...]
    返回解析后的 JSON dict；失败返回 None
    """
    client = get_client()
    content = []
    for p in parts:
        if p["type"] == "text":
            content.append({"type": "text", "text": p["text"]})
        else:
            content.append({"type": "image_url",
                            "image_url": {"url": encode_image_b64(Path(p["path"]), detail),
                                          "detail": detail}})
    tag = Path(parts[-1].get("path", "query")).name if parts else "?"
    for attempt in range(max_attempts):
        try:
            msgs = []
            if system:
                msgs.append({"role": "system", "content": system})
            msgs.append({"role": "user", "content": content})
            r = client.chat.completions.create(
                model=model,
                response_format={"type": "json_object"},
                temperature=temperature,
                max_tokens=max_tokens,
                messages=msgs,
            )
            if usage_cb is not None and r.usage is not None:
                try:
                    usage_cb(r.usage)
                except Exception:
                    pass
            msg = r.choices[0].message
            text = msg.content or ""
            parsed = _extract_json(text)
            if parsed is not None:
                return parsed
            raise ValueError(
                f"no JSON in content (len={len(text)}, "
                f"finish={r.choices[0].finish_reason}, preview={text[:120]!r})")
        except Exception as e:  # noqa: BLE001
            print(f"    [api-parts] attempt {attempt + 1} failed for {tag}: {e}")
            if attempt < max_attempts - 1:
                import time
                time.sleep(2 * (attempt + 1))
    return None


def call_vision_json(
    image_path: Path,
    prompt: str,
    model: str = "deepseek-v4-flash-vision-exp",
    detail: str = "high",
    max_tokens: int = 16000,
    temperature: float = 0.0,
    max_attempts: int = 3,
    system: str = "",
    usage_cb=None,
):
    """调用 DeepSeek 视觉 API 并解析 JSON；失败返回 None

    v2 默认值（试点实测校准）：
    - max_tokens=16000：该模型思考模式会消耗大量输出预算，1200 时约 3/4 的
      Pass2 调用因思考占满预算而返回空内容（finish_reason=length）
    - detail="high"：掩码坐标需要高清
    - system=SYSTEM_V2：抑制逐步推理，思考 token -31%
    - 解析容错：content 带多余文字/代码块时自动提取首个 JSON 对象
    - usage_cb：可选回调 usage_cb(r.usage)，每次成功响应后调用（精确计费用）
    """
    return call_vision_json_parts(
        [{"type": "text", "text": prompt}, {"type": "image", "path": image_path}],
        model=model, detail=detail, max_tokens=max_tokens, temperature=temperature,
        max_attempts=max_attempts, system=system, usage_cb=usage_cb)
