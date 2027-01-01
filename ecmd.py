from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from lced import KDE


def morph_np(mask, radius=3, op="erode"):
    """
    Binary morphology using torch max_pool2d.
    mask: bool or 0/1 array.
    """
    if radius <= 0:
        return mask.astype(bool)
    x = torch.tensor(mask.astype(np.float32))[None, None]
    k = 2 * radius + 1
    if op == "dilate":
        y = F.max_pool2d(x, kernel_size=k, stride=1, padding=radius)
    elif op == "erode":
        y = 1.0 - F.max_pool2d(1.0 - x, kernel_size=k, stride=1, padding=radius)
    else:
        raise ValueError(op)
    return y[0, 0].numpy() > 0.5


def cleanup_prompt_mask(mask, min_comp_ratio=0.0015):
    """
    Remove small isolated regions and fill holes for stable prompt construction.
    """
    mask = mask.astype(bool)
    try:
        from scipy import ndimage as ndi

        mask = ndi.binary_fill_holes(mask)
        lab, n = ndi.label(mask)
        if n <= 0:
            return mask.astype(np.uint8)
        areas = np.bincount(lab.reshape(-1))
        areas[0] = 0
        min_area = max(4, int(round(min_comp_ratio * mask.size)))
        keep = np.zeros_like(mask, dtype=bool)
        for i in range(1, n + 1):
            if areas[i] >= min_area:
                keep |= lab == i
        if keep.sum() == 0 and areas.max() > 0:
            keep = lab == int(areas.argmax())
        return keep.astype(np.uint8)
    except Exception as exc:
        raise RuntimeError("Carrier cleanup failed") from exc


def construct_evidence_carrier(
    contextual_environment,
    contextual_threshold,
    contextual_foreground,
    calibrated_foreground,
    *,
    lced_weight=0.5,
    calibrated_weight=0.5,
    morphology_fn,
    cleanup_fn,
    threshold_fn,
    cleanup_min_component_ratio=0.003,
):
    """Construct ECMD evidence, the support region and the binary carrier."""
    environment = np.asarray(contextual_environment, dtype=np.float32)
    context_front = environment <= float(contextual_threshold)
    context_core = morphology_fn(context_front, radius=1, op="erode")
    context_dilate = morphology_fn(context_front, radius=1, op="dilate")
    support_region = context_dilate
    weight_sum = float(lced_weight) + float(calibrated_weight)
    if weight_sum <= 0:
        raise ValueError("ECMD evidence weights must have a positive sum")
    prompt = (
        float(lced_weight) * np.asarray(contextual_foreground, dtype=np.float32)
        + float(calibrated_weight) * np.asarray(calibrated_foreground, dtype=np.float32)
    ) / (weight_sum + 1e-08)
    prompt = (prompt - prompt.min()) / (prompt.max() - prompt.min() + 1e-08)
    prompt_threshold = float(threshold_fn(prompt.reshape(-1)))
    carrier = (prompt >= prompt_threshold) & support_region
    carrier[context_core] = True
    carrier = cleanup_fn(
        carrier, min_comp_ratio=float(cleanup_min_component_ratio)
    ).astype(np.uint8)
    return (
        carrier,
        {
            "prompt_evidence": prompt,
            "prompt_threshold": prompt_threshold,
            "support_region": support_region,
            "context_core": context_core,
        },
    )


def greedy_points(score_map, valid, num_points, min_dist):
    if num_points <= 0:
        return []
    ys, xs = np.where(valid > 0)
    if len(xs) == 0:
        return []
    vals = score_map[ys, xs]
    order = np.argsort(-vals)
    pts = []
    for idx in order:
        x = int(xs[idx])
        y = int(ys[idx])
        ok = True
        for px, py in pts:
            if (x - px) ** 2 + (y - py) ** 2 < min_dist**2:
                ok = False
                break
        if ok:
            pts.append((x, y))
        if len(pts) >= num_points:
            break
    return pts


def component_prompts(mask, args):
    h, w = mask.shape
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    num, lab, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    comps = []
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area >= args.min_area:
            comps.append((area, i))
    comps.sort(reverse=True)
    comps = comps[: args.max_boxes]
    prompts = []
    for _, cid in comps:
        cm = (lab == cid).astype(np.uint8)
        ys, xs = np.where(cm > 0)
        if len(xs) == 0:
            continue
        x0, x1 = (xs.min(), xs.max())
        y0, y1 = (ys.min(), ys.max())
        bw = x1 - x0 + 1
        bh = y1 - y0 + 1
        dx = int(round(bw * args.loose))
        dy = int(round(bh * args.loose))
        box = np.array(
            [
                max(0, x0 - dx),
                max(0, y0 - dy),
                min(w - 1, x1 + dx),
                min(h - 1, y1 + dy),
            ],
            dtype=np.float32,
        )
        eroded = cv2.erode(cm, k3, iterations=args.erode_iter)
        if eroded.sum() == 0:
            eroded = cm.copy()
        dist = cv2.distanceTransform(cm, cv2.DIST_L2, 5)
        pos_pts = greedy_points(
            dist, eroded, args.num_pos, min_dist=max(4, int(min(bw, bh) * 0.12))
        )
        dil = cv2.dilate(cm, k5, iterations=args.neg_ring_iter)
        ring = ((dil > 0) & (cm == 0)).astype(np.uint8)
        ring_score = cv2.distanceTransform(1 - cm, cv2.DIST_L2, 5)
        neg_pts = greedy_points(
            ring_score, ring, args.num_neg, min_dist=max(5, int(min(bw, bh) * 0.15))
        )
        pts = []
        labels = []
        for x, y in pos_pts:
            pts.append([x, y])
            labels.append(1)
        for x, y in neg_pts:
            pts.append([x, y])
            labels.append(0)
        if len(pts) > 0:
            pts = np.array(pts, dtype=np.float32)
            labels = np.array(labels, dtype=np.int32)
        else:
            pts = None
            labels = None
        prompts.append((box, pts, labels))
    if len(prompts) == 0:
        prompts.append((np.array([0, 0, 1, 1], dtype=np.float32), None, None))
    return prompts


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def _spacing_valid(points, minimum):
    value = np.asarray(points, dtype=np.float64)
    if len(value) < 2:
        return True
    squared = ((value[:, None, :] - value[None, :, :]) ** 2).sum(axis=2)
    return bool(np.all(squared[np.triu_indices(len(value), 1)] >= minimum**2))


def _replace_slots(original, candidates, quality, distance, minimum):
    """Refine points one at a time while preserving their count and minimum spacing."""
    original = np.asarray(original)
    candidates = np.asarray(candidates)
    require(
        original.dtype == np.float32 and original.shape == (len(original), 2),
        "Original positives must be float32 Nx2",
    )
    require(
        candidates.dtype == np.float32 and candidates.shape == (len(candidates), 2),
        "Candidates must be float32 Nx2",
    )
    require(
        np.isfinite(original).all() and np.isfinite(candidates).all(),
        "Nonfinite points",
    )
    require(
        np.asarray(quality).shape == np.asarray(distance).shape == (len(candidates),),
        "Candidate score shapes differ",
    )
    require(
        np.isfinite(quality).all() and np.isfinite(distance).all(),
        "Nonfinite candidate scores",
    )
    require(
        _spacing_valid(original, minimum),
        "Original positive spacing differs from canonical ECMD",
    )
    if len(candidates):
        require(
            len(np.unique(candidates, axis=0)) == len(candidates),
            "Duplicate candidates",
        )
    order = np.lexsort(
        (
            candidates[:, 0],
            candidates[:, 1],
            -np.asarray(distance),
            -np.asarray(quality),
        )
    )
    ranked = candidates[order]
    result = original.copy()
    decisions = []
    for slot in range(len(result)):
        other = np.delete(result, slot, axis=0).astype(np.float64)
        feasible = np.ones(len(ranked), dtype=bool)
        for point in other:
            feasible &= ((ranked.astype(np.float64) - point) ** 2).sum(
                axis=1
            ) >= minimum**2
        indices = np.flatnonzero(feasible)
        if len(indices):
            rank = int(indices[0])
            result[slot] = ranked[rank]
            selected = int(order[rank])
            decisions.append(
                dict(
                    slot=slot,
                    candidate_found=True,
                    changed=not np.array_equal(result[slot], original[slot]),
                    quality=float(quality[selected]),
                    geometric_distance=float(distance[selected]),
                    selected_candidate_rank=rank,
                    original=original[slot].tolist(),
                    selected=result[slot].tolist(),
                    fallback=None,
                )
            )
        else:
            decisions.append(
                dict(
                    slot=slot,
                    candidate_found=False,
                    changed=False,
                    original=original[slot].tolist(),
                    selected=result[slot].tolist(),
                    fallback="NO_RELIABLE_SPACING_FEASIBLE_CANDIDATE_KEEP_ORIGINAL",
                )
            )
    require(
        result.shape == original.shape
        and result.dtype == original.dtype
        and _spacing_valid(result, minimum),
        "Refinement changed count/dtype/spacing",
    )
    return (result, decisions)


def _native_resized_fields(arrays):
    import torch
    import torch.nn.functional as F

    cuda_before = torch.cuda.is_initialized()
    shape = tuple(map(int, arrays["image_shape"]))
    result = {}
    for name in ("E0", "Ec", "foreground_anchors", "background_anchors"):
        source = arrays[name].astype(np.float32, copy=True)
        if name in ("E0", "Ec"):
            value = F.interpolate(
                torch.from_numpy(source)[None, None],
                size=shape,
                mode="bilinear",
                align_corners=True,
            )[0, 0].numpy()
        else:
            value = (
                F.interpolate(
                    torch.from_numpy(source)[None, None], size=shape, mode="nearest"
                )[0, 0].numpy()
                > 0.5
            )
        result[name] = value
    require(torch.cuda.is_initialized() == cuda_before, "CPU resizing initialized CUDA")
    return result


def prompts(a):
    mask, _ = construct_evidence_carrier(
        a["R"],
        float(a["tau_raw"]),
        a["E0"],
        a["Ec"],
        morphology_fn=morph_np,
        cleanup_fn=cleanup_prompt_mask,
        threshold_fn=lambda x: KDE(x, 0.5, 0, 0.2, 0.8),
    )
    shape = tuple(map(int, a["image_shape"]))
    carrier = (
        F.interpolate(
            torch.from_numpy(mask.astype(np.float32))[None, None],
            size=shape,
            mode="nearest",
        )[0, 0]
        .numpy()
        .astype(np.uint8)
    )
    params = SimpleNamespace(
        max_boxes=30,
        min_area=8,
        loose=0.03,
        num_pos=8,
        num_neg=4,
        erode_iter=2,
        neg_ring_iter=6,
    )
    base = component_prompts(carrier, params)
    fields = _native_resized_fields(a)
    fg = fields["foreground_anchors"] & ~fields["background_anchors"]
    n, labels, stats, _ = cv2.connectedComponentsWithStats(carrier, connectivity=8)
    components = sorted(
        [
            (int(stats[k, cv2.CC_STAT_AREA]), k)
            for k in range(1, n)
            if stats[k, cv2.CC_STAT_AREA] >= 8
        ],
        reverse=True,
    )[:30]
    for (_, k), (_, points, labs) in zip(components, base):
        cm = (labels == k).astype(np.uint8)
        slots = np.flatnonzero(labs == 1)
        cy, cx = np.where((cm > 0) & fg)
        candidates = np.column_stack((cx, cy)).astype(np.float32)
        distance = cv2.distanceTransform(cm, cv2.DIST_L2, 5)
        minimum = max(4, int(min(stats[k, 2:4]) * 0.12))
        points[slots] = _replace_slots(
            points[slots], candidates, fields["Ec"][cy, cx], distance[cy, cx], minimum
        )[0]
    return base, mask
