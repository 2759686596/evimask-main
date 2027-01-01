import numpy as np

GRAPH_TOPK = 24
RESTART_BETA = 0.88
ITERATIONS = 25


def calibrate_evidence(
    token_features,
    contextual_environment,
    contextual_threshold,
    contextual_foreground,
    *,
    graph_topk=GRAPH_TOPK,
    graph_temperature=0.1,
    restart_beta=RESTART_BETA,
    iterations=ITERATIONS,
    anchor_margin=0.12,
    minimum_seeds=8,
):
    environment = np.asarray(contextual_environment, dtype=np.float32)
    context = np.asarray(contextual_foreground, dtype=np.float32)
    threshold = float(contextual_threshold)
    foreground_seed = environment <= max(0.0, threshold - float(anchor_margin))
    background_seed = environment >= min(1.0, threshold + float(anchor_margin))
    if foreground_seed.sum() < minimum_seeds:
        foreground_seed = context >= np.quantile(context.reshape(-1), 0.8)
    if background_seed.sum() < minimum_seeds:
        background_seed = environment >= np.quantile(environment.reshape(-1), 0.8)
    height, width = environment.shape
    count = height * width
    features = np.asarray(token_features, dtype=np.float32).reshape(count, -1)
    features /= np.linalg.norm(features, axis=1, keepdims=True) + 1e-08
    similarity = features @ features.T
    np.fill_diagonal(similarity, -1.0)
    neighbor_count = max(4, min(int(graph_topk), count - 1))
    indices = np.argpartition(-similarity, neighbor_count, axis=1)[:, :neighbor_count]
    rows = np.arange(count)[:, None]
    values = similarity[rows, indices]
    weights = np.exp((values - 1.0) / max(float(graph_temperature), 1e-06)).astype(
        np.float32
    )
    affinity = np.zeros((count, count), dtype=np.float32)
    affinity[rows, indices] = weights
    affinity = np.maximum(affinity, affinity.T)
    transition = affinity / (affinity.sum(axis=1, keepdims=True) + 1e-08)
    initial = context.reshape(-1).copy()
    initial = np.clip(initial.astype(np.float32), 0.0, 1.0)
    foreground_flat = foreground_seed.reshape(-1)
    background_flat = background_seed.reshape(-1)
    initial[foreground_flat] = 1.0
    initial[background_flat] = 0.0
    calibrated = initial.copy()
    for _ in range(int(iterations)):
        propagated = transition @ calibrated
        calibrated = (
            float(restart_beta) * propagated + (1.0 - float(restart_beta)) * initial
        )
        calibrated[foreground_flat] = 1.0
        calibrated[background_flat] = 0.0
    calibrated = calibrated.reshape(height, width).astype(np.float32)
    calibrated = (calibrated - calibrated.min()) / (
        calibrated.max() - calibrated.min() + 1e-08
    )
    diagnostics = {
        "foreground_seed": foreground_seed,
        "background_seed": background_seed,
        "initial_evidence": initial.reshape(height, width),
        "affinity_indices": indices,
        "affinity_weights": weights,
    }
    return (calibrated, diagnostics)
