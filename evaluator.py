import torch
import torch.nn.functional as F

# --------------
# Helpers
# --------------
def _to_tensor(x, device):
    if torch.is_tensor(x):
        return x.to(device, dtype=torch.float32, non_blocking=True)
    # as_tensor 支援 list/np.ndarray，能少一次拷貝
    x = torch.as_tensor(x, dtype=torch.float32)
    return x.to(device, non_blocking=True)

@torch.no_grad()
def _forward_logits(model, x):
    out = model(x)
    return out[-1] if isinstance(out, (tuple, list)) else out

# --------------
# TTA variants
# --------------
@torch.no_grad()
def _tta_logits_flips(model, x):
    # horizontal / vertical / both flips; average logits
    flips = [
        lambda z: z,
        lambda z: torch.flip(z, dims=[-1]),      # H flip
        lambda z: torch.flip(z, dims=[-2]),      # V flip
        lambda z: torch.flip(z, dims=[-2, -1]),  # HV flip
    ]
    s = 0
    for g in flips:
        lg = _forward_logits(model, g(x))
        s += g(lg)  # flip back
    return s / len(flips)

@torch.no_grad()
def _tta_logits_rot8(model, x):
    # 0°, H, V, HV, + 90°/180°/270°、以及 rot90+V；全部用轉置/翻轉，避免插值
    def rot90(z):  return z.transpose(-2, -1).flip(-2)
    def rot180(z): return z.flip(-2).flip(-1)
    def rot270(z): return z.transpose(-2, -1).flip(-1)

    transforms = [
        lambda z:z,
        lambda z:torch.flip(z, dims=[-1]),         # H
        lambda z:torch.flip(z, dims=[-2]),         # V
        lambda z:torch.flip(z, dims=[-2, -1]),     # HV
        rot90, rot180, rot270,
        lambda z: torch.flip(rot90(z), dims=[-2])  # rot90 + V
    ]
    inv = [
        lambda z:z,
        lambda z:torch.flip(z, dims=[-1]),
        lambda z:torch.flip(z, dims=[-2]),
        lambda z:torch.flip(z, dims=[-2, -1]),
        lambda z: rot270(z), lambda z: rot180(z), lambda z: rot90(z),
        lambda z: rot270(torch.flip(z, dims=[-2]))
    ]
    s = 0
    for g, ginv in zip(transforms, inv):
        lg = _forward_logits(model, g(x))
        s += ginv(lg)
    return s / len(transforms)

# --------------
# Evaluator
# --------------
@torch.no_grad()
def evaluate(model, loader, device, thr=0.5, use_tta=False, tta_mode="flips",
             postprocess=None, metric_fn=None):
    """
    model      : segmentation model; if returns tuple/list, last item is used as logits
    loader     : yields (image, mask) where image ∈ [B,3,H,W], mask ∈ [B,1,H,W]
    thr        : binarization threshold (applied after postprocess if provided)
    use_tta    : whether to apply test-time augmentation
    tta_mode   : "flips" or "rot8"
    postprocess: optional callable probs -> probs' (e.g., small CC removal)
    metric_fn  : optional callable (yt, yp) -> dict or list of metrics; if None, a default IoU/F1/P/R is used
    """
    model.eval()
    totals = {"Jaccard":0.0, "F1":0.0, "Precision":0.0, "Recall":0.0}
    n = 0

    for image, mask in loader:
        image = _to_tensor(image, device)
        mask  = _to_tensor(mask,  device)

        if not use_tta:
            logits = _forward_logits(model, image)
        else:
            if tta_mode == "rot8":
                logits = _tta_logits_rot8(model, image)
            else:
                logits = _tta_logits_flips(model, image)

        probs = torch.sigmoid(logits)

        if postprocess is not None:
            probs = postprocess(probs)

        preds = (probs > thr).float()

        if metric_fn is not None:
            # Expect metric_fn returns either dict or sequence in (IoU,F1,Recall,Precision, ...)
            # We'll try to support both.
            batch_J = batch_F1 = batch_P = batch_R = 0.0
            bs = preds.shape[0]
            for yt, yp in zip(mask, preds):
                m = metric_fn(yt, yp)
                if isinstance(m, dict):
                    batch_J += float(m.get("Jaccard", m.get("IoU", 0.0)))
                    batch_F1 += float(m.get("F1", m.get("Dice", 0.0)))
                    batch_P += float(m.get("Precision", 0.0))
                    batch_R += float(m.get("Recall", 0.0))
                else:
                    # assume list/tuple: (IoU, F1, Recall, Precision, Acc, F2)
                    batch_J += float(m[0]) if len(m) > 0 else 0.0
                    batch_F1+= float(m[1]) if len(m) > 1 else 0.0
                    batch_R += float(m[2]) if len(m) > 2 else 0.0
                    batch_P += float(m[3]) if len(m) > 3 else 0.0
            totals["Jaccard"]  += batch_J / max(1, bs)
            totals["F1"]       += batch_F1/ max(1, bs)
            totals["Precision"]+= batch_P / max(1, bs)
            totals["Recall"]   += batch_R / max(1, bs)
        else:
            # Default metrics
            inter = (preds*mask).sum(dim=(1,2,3))
            union = ((preds+mask)>0).float().sum(dim=(1,2,3))
            pred_pos = preds.sum(dim=(1,2,3))
            gt_pos   = mask.sum(dim=(1,2,3))

            iou = (inter + 1e-7) / (union + 1e-7)
            f1  = (2*inter + 1e-7) / (pred_pos + gt_pos + 1e-7)
            prec= (inter + 1e-7) / (pred_pos + 1e-7)
            rec = (inter + 1e-7) / (gt_pos + 1e-7)

            totals["Jaccard"]  += iou.mean().item()
            totals["F1"]       += f1.mean().item()
            totals["Precision"]+= prec.mean().item()
            totals["Recall"]   += rec.mean().item()

        n += 1

    for k in totals: totals[k] /= max(1, n)
    return totals

# --------------
# Threshold sweep
# --------------
@torch.no_grad()
def find_best_threshold(model, loader, device, use_tta=True, tta_mode="flips",
                        grid=None, postprocess=None, metric_fn=None,
                        metric_key="F1"):
    """
    Sweep thresholds on validation set with a fixed TTA mode and postprocess.
    Returns (best_th, best_val).
    """
    grid = grid or [i/100.0 for i in range(30, 81, 5)]  # 0.30..0.80 step 0.05
    best_th, best_val = 0.5, -1.0
    for th in grid:
        m = evaluate(model, loader, device, thr=th, use_tta=use_tta,
                     tta_mode=tta_mode, postprocess=postprocess, metric_fn=metric_fn)
        val = float(m.get(metric_key, 0.0))
        if val > best_val:
            best_val, best_th = val, th
    return best_th, best_val
