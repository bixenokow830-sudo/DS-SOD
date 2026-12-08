"""Shared crop geometry for tile inference and decoder training."""


def prompt_tiles(shape, record, larger_context=False, center_tile=False):
    from predict_hybrid import box_to_pixels, point_to_pixels

    height, width = shape
    prompts = [] if record.get("none") else record["prompts"] or []
    if not prompts or min(height, width) < 16:
        return
    numerator, denominator = (3, 4) if larger_context else (2, 3)
    tile_h, tile_w = ((numerator * n + denominator - 1) // denominator for n in shape)
    origins = [(top, left) for top in (0, height - tile_h) for left in (0, width - tile_w)]
    if center_tile:
        origins.append(((height - tile_h) // 2, (width - tile_w) // 2))
    for top, left in origins:
        bottom, right = top + tile_h, left + tile_w
        local = []
        for prompt in prompts:
            if prompt["type"] == "box":
                x1, y1, x2, y2 = box_to_pixels(prompt["box"], height, width)
                if not (left <= (x1 + x2) / 2 < right and top <= (y1 + y2) / 2 < bottom):
                    continue
                x, y = max(x1, left), max(y1, top)
                w, h = min(x2, right) - x, min(y2, bottom) - y
                if w <= 0 or h <= 0 or w * h < 0.5 * (x2 - x1) * (y2 - y1):
                    continue
                local.append({**prompt, "box": [1000 * (x - left) / tile_w,
                                                 1000 * (y - top) / tile_h,
                                                 1000 * w / tile_w, 1000 * h / tile_h]})
            else:
                x, y = point_to_pixels(prompt["point"], height, width)[0]
                if left <= x < right and top <= y < bottom:
                    local.append({**prompt, "point": [1000 * (x - left) / tile_w,
                                                      1000 * (y - top) / tile_h]})
        if local:
            yield (top, bottom, left, right), {**record, "prompts": local}
