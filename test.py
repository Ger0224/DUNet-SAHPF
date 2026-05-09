
import os
import time
import numpy as np
import cv2
from tqdm import tqdm
import torch
import torch.nn.functional as F
from model6 import build_doubleunet
from utils import create_dir, seeding, calculate_metrics
from train import load_data
from operator import add
import shutil

def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

def estimate_flops(model, size, device):
    # --- 方案 A：THOP（精確、最省事） ---
    try:
        from thop import profile
        model.eval()
        dummy = torch.randn(1, 3, size[0], size[1], device=device)
        dummy, padH, padW = _pad_to_multiple(dummy, multiple=32)  # 與模型前向對齊
        flops, _ = profile(model, inputs=(dummy,), verbose=False)
        return int(flops)  # 單位：FLOPs
    except Exception:
        pass

    # --- 方案 B：近似計數（只算 Conv2d/Linear 的乘加；其餘忽略） ---
    flops = 0
    hooks = []

    def conv_hook(m, inp, out):
        # out: [N, C_out, H, W]
        c_out, h, w = out.shape[1:]
        k_h, k_w = m.kernel_size
        c_in = m.in_channels // m.groups
        macs = c_out * h * w * k_h * k_w * c_in
        nonlocal flops
        flops += macs * 2  # 乘+加 視為 2 FLOPs

    def linear_hook(m, inp, out):
        nonlocal flops
        macs = m.in_features * m.out_features
        flops += macs * 2

    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, torch.nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))

    model.eval()
    with torch.no_grad():
        dummy = torch.randn(1, 3, size[0], size[1], device=device)
        dummy, padH, padW = _pad_to_multiple(dummy, multiple=32)
        _ = model(dummy)  # 跑一次前向以觸發 hooks

    for h in hooks:
        h.remove()

    return flops  # 近似 FLOPs

# -------------------------
# Dataset profile for evaluation (keep mean/std consistent with training)
# -------------------------
DATASET_NAME = "CVC"   # Must match the dataset used for training

PROFILES = {
    "CVC":       {"mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225)}
}

IMAGENET_MEAN = np.array(PROFILES[DATASET_NAME]["mean"], dtype=np.float32)
IMAGENET_STD  = np.array(PROFILES[DATASET_NAME]["std"],  dtype=np.float32)

@torch.inference_mode()
def calibrate_postproc(model, valid_x, valid_y, size, th,
                       device,
                       fusion_alpha: float = 0.20,
                       scales=(0.75, 1.0, 1.25, 1.5, 1.75),
                       use_amp: bool = False):
    """
    在驗證集上掃描 (min_cc_area, morph_k, use_largest) 的網格，
    使用和 evaluate() 一致的預測路徑（TTA + y1 融合），回傳最佳組合。
    也會把參數寫到 files/postproc.txt 方便下次直接讀。
    """
    from utils import calculate_metrics

    grid_area = [0, 16, 36, 64, 144, 196, 256]
    grid_k    = [0, 3, 5]         # 0 表示不做形態學閉運算
    grid_lg   = [False, True]

    best_f1 = 0.0
    best    = (64, 3, False)      # (area, k, use_largest)

    for area in grid_area:
        for k in grid_k:
            for lg in grid_lg:
                s = 0.0
                for x_path, y_path in zip(valid_x, valid_y):
                    # 準備影像/標註
                    _, image = _prep_image(x_path, size); image = image.to(device)
                    mask = _prep_mask(y_path, size)
                    mask_t = torch.from_numpy((mask[None, None] / 255.0).astype(np.float32)).to(device)

                    # ---- 機率：TTA + y1 融合（與 evaluate 保持一致）----
                    y_prob = tta_logits_average(model, image, scales=scales, use_amp=use_amp)
                    x_pad, padH, padW = _pad_to_multiple(image, multiple=32)
                    with torch.amp.autocast('cuda', enabled=(use_amp and device.type=='cuda')):
                        y1_logit, _ = model(x_pad)
                    y1_logit = _unpad(y1_logit, padH, padW)
                    y1_prob  = torch.sigmoid(y1_logit)
                    y_prob = fusion_alpha * y1_prob + (1.0 - fusion_alpha) * y_prob

                    # ---- 二值化 + 候選後處理 ----
                    pred = binarize_from_prob(y_prob, th=th)
                    if k > 0:
                        pred = morph_close(pred, k=k, iters=1)
                    if area > 0:
                        pred = remove_small(pred, min_area=area)
                    if lg:
                        pred = keep_largest_component(pred)

                    # 用 F1 當目標
                    f1 = float(calculate_metrics(mask_t, torch.from_numpy(pred[None,None]/255.0).to(device))[1])
                    s += f1

                mean_f1 = s / len(valid_x)
                if mean_f1 > best_f1:
                    best_f1 = mean_f1
                    best = (area, k, lg)

    a, k, lg = best
    os.makedirs("files", exist_ok=True)
    with open("files/postproc.txt", "w") as f:
        f.write(f"{a},{k},{int(lg)}")

    return best_f1, a, k, lg



@torch.inference_mode()

def calibrate_best_th(model, valid_x, valid_y, size,
                      device, fusion_alpha=0.25, scales=(1.0,),
                      ths=None, save_file="files/best_th.txt", use_amp: bool = False):
    """Calibrate threshold on VALID split (optimize F1 on binarized mask, without postproc)."""
    if ths is None:
        # 0.30~0.70 step 0.02 (21 values)
        ths = [0.30 + 0.02*i for i in range(21)]
    best_f1, best_th = -1.0, 0.5

    for th in ths:
        metrics_score = [0.0]*7
        for x_path, y_path in zip(valid_x, valid_y):
            image = _prep_image(x_path, size)[1].to(device)
            mask = _prep_mask(y_path, size)
            mask_t = torch.from_numpy((mask[None, None].astype(np.float32))/255.0).to(device)

            # fused prob (same pipeline as test, but no postproc)
            y2_prob = tta_logits_average(model, image, scales=scales, use_amp=use_amp)
            x_pad, padH, padW = _pad_to_multiple(image, multiple=32)
            with torch.amp.autocast('cuda', enabled=(use_amp and device.type=='cuda')):
                y1_logit, _ = model(x_pad)
            y1_logit = _unpad(y1_logit, padH, padW)
            y1_prob = torch.sigmoid(y1_logit)

            y_prob = fusion_alpha * y1_prob + (1.0 - fusion_alpha) * y2_prob
            pred = binarize_from_prob(y_prob, th=float(th))
            pred_t = torch.from_numpy((pred[None, None].astype(np.float32))/255.0).to(device)

            score = calculate_metrics(mask_t, pred_t)
            metrics_score = list(map(add, metrics_score, score))

        f1 = metrics_score[1] / max(1, len(valid_x))
        if f1 > best_f1:
            best_f1, best_th = float(f1), float(th)

    # save
    try:
        os.makedirs(os.path.dirname(save_file), exist_ok=True)
        with open(save_file, "w") as f:
            f.write(f"{best_th:.4f}")
    except Exception:
        pass
    return best_f1, best_th

def calibrate_fusion_alpha(model, valid_x, valid_y, size, th,
                           device,
                           alphas=None,
                           scales=(0.75, 1.0, 1.25, 1.5, 1.75),
                           save_file="files/fusion.txt",
                           use_amp: bool = False):
    """Scan fusion_alpha on VALID split.

    We use the same prediction path as evaluate():
      - y_prob from TTA logits average (stage2)
      - y1_prob from stage1 logit
      - fuse: y = a*y1 + (1-a)*y2
      - binarize with threshold `th`
    Objective: mean F1 on VALID.

    Returns: (best_f1, best_alpha)
    """
    from utils import calculate_metrics

    if alphas is None:
        # a in [0, 0.4] step 0.05
        alphas = [i * 0.05 for i in range(0, 9)]

    best_f1 = -1.0
    best_a = float(alphas[0])

    for a in alphas:
        s = 0.0
        for x_path, y_path in zip(valid_x, valid_y):
            _, image = _prep_image(x_path, size); image = image.to(device)
            mask = _prep_mask(y_path, size)
            mask_t = torch.from_numpy((mask[None, None] / 255.0).astype(np.float32)).to(device)

            # stage2 prob (TTA)
            y_prob = tta_logits_average(model, image, scales=scales, use_amp=use_amp)

            # stage1 prob
            x_pad, padH, padW = _pad_to_multiple(image, multiple=32)
            with torch.amp.autocast('cuda', enabled=(use_amp and device.type=='cuda')):
                y1_logit, _ = model(x_pad)
            y1_logit = _unpad(y1_logit, padH, padW)
            y1_prob = torch.sigmoid(y1_logit)

            # fuse
            y_prob = float(a) * y1_prob + (1.0 - float(a)) * y_prob

            # binarize (no extra postproc here; postproc will be calibrated after alpha is fixed)
            pred = binarize_from_prob(y_prob, th=th)
            pred_t = torch.from_numpy((pred[None, None] / 255.0).astype(np.float32)).to(device)

            f1 = float(calculate_metrics(mask_t, pred_t)[1])
            s += f1

        mean_f1 = s / max(1, len(valid_x))
        print(f"[Fusion] alpha={a:.2f}  mean_F1={mean_f1:.4f}")

        if mean_f1 > best_f1:
            best_f1 = mean_f1
            best_a = float(a)

    os.makedirs(os.path.dirname(save_file) or ".", exist_ok=True)
    with open(save_file, "w") as f:
        f.write(str(best_a))

    print(f"[Fusion] Best alpha={best_a:.3f} (mean_F1={best_f1:.4f}) -> saved to {save_file}")
    return best_f1, best_a


def _prep_image(x_path, size):
    # Read BGR -> resize -> RGB -> normalize -> CHW
    image_bgr = cv2.imread(x_path, cv2.IMREAD_COLOR)
    image_bgr = cv2.resize(image_bgr, size, interpolation=cv2.INTER_LINEAR)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image = image_rgb.astype(np.float32) / 255.0
    image = (image - IMAGENET_MEAN) / IMAGENET_STD
    image = np.transpose(image, (2,0,1))[None]
    return image_bgr, torch.from_numpy(image)

def _prep_mask(y_path, size):
    mask = cv2.imread(y_path, cv2.IMREAD_GRAYSCALE)
    mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    return mask

def binarize_from_prob(y_prob, th=0.5):
    # y_prob: [1,1,H,W] in [0,1]
    y = (y_prob.detach()[0].cpu().numpy() > th).astype(np.uint8)  # [1,H,W]
    y = np.squeeze(y, axis=0) * 255
    return y

def morph_close(mask, k=3, iters=1):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k,k))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=iters)

def keep_largest_component(mask):
    m = (mask > 127).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return (m*255).astype(np.uint8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_id = 1 + np.argmax(areas)
    kept = (labels == largest_id).astype(np.uint8) * 255
    return kept.astype(np.uint8)

def remove_small(mask, min_area=64):
    m = (mask > 127).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    kept = np.zeros_like(m)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            kept[labels == i] = 1
    return (kept*255).astype(np.uint8)

def _pad_to_multiple(x, multiple=32):
    """Pad tensor (N,C,H,W) on right & bottom to multiples of `multiple`."""
    H, W = x.shape[-2:]
    newH = (H + multiple - 1) // multiple * multiple
    newW = (W + multiple - 1) // multiple * multiple
    padH, padW = newH - H, newW - W
    if padH or padW:
        x = F.pad(x, (0, padW, 0, padH), mode='constant', value=0)
    return x, padH, padW

def _unpad(x, padH, padW):
    if padH or padW:
        x = x[..., :x.shape[-2]-padH, :x.shape[-1]-padW]
    return x

@torch.no_grad()
def tta_logits_average(model, image, scales=(1.0,), use_amp: bool = False):
    def rotate(x, angle):
        if angle == 90:  return x.transpose(2,3).flip(2)
        if angle == 180: return x.flip(2).flip(3)
        if angle == 270: return x.transpose(2,3).flip(3)
        return x
    def inv_rotate(x, angle):
        if angle == 90:  return x.flip(2).transpose(2,3)
        if angle == 180: return x.flip(2).flip(3)
        if angle == 270: return x.flip(3).transpose(2,3)
        return x

    H, W = image.shape[2], image.shape[3]
    logits_all = []

    aug_fns = [
        lambda x: x,
        lambda x: torch.flip(x, dims=[2]),
        lambda x: torch.flip(x, dims=[3]),
        lambda x: torch.flip(x, dims=[2,3]),
        lambda x: rotate(x, 90),
        lambda x: rotate(x, 180),
        lambda x: rotate(x, 270),
        lambda x: torch.flip(rotate(x, 90), dims=[2]),
    ]
    inv_fns = [
        lambda x: x,
        lambda x: torch.flip(x, dims=[2]),
        lambda x: torch.flip(x, dims=[3]),
        lambda x: torch.flip(x, dims=[2,3]),
        lambda x: inv_rotate(x, 90),
        lambda x: inv_rotate(x, 180),
        lambda x: inv_rotate(x, 270),
        lambda x: inv_rotate(torch.flip(x, dims=[2]), 90),
    ]

    for s in scales:
        if s != 1.0:
            newH = int(round(H * s)); newW = int(round(W * s))
            img_s = F.interpolate(image, size=(newH,newW), mode='bilinear', align_corners=False)
        else:
            img_s = image

        for fwd, inv in zip(aug_fns, inv_fns):
            x_aug = fwd(img_s)
            # ---- pad to multiple-of-32 BEFORE model ----
            x_pad, padH, padW = _pad_to_multiple(x_aug, multiple=32)

            with torch.amp.autocast('cuda', enabled=(use_amp and device.type=='cuda')):
                _, y2 = model(x_pad)  # logits

            # ---- unpad in the augmented frame ----
            y2 = _unpad(y2, padH, padW)
            # ---- invert augmentation ----
            y2 = inv(y2)

            # resize back to base HxW if scaled
            if s != 1.0:
                y2 = F.interpolate(y2, size=(H,W), mode='bilinear', align_corners=False)

            logits_all.append(y2)

    mean_logits = torch.mean(torch.stack(logits_all, dim=0), dim=0)
    return torch.sigmoid(mean_logits)

@torch.inference_mode()
def evaluate(model, save_path, test_x, test_y, size, best_th=0.5,
             min_cc_area=64, use_largest=False, use_morph=True, morph_k=3,
             use_amp: bool = False):

    metrics_score = [0.0]*7
    time_taken = []

    for x_path, y_path in tqdm(list(zip(test_x, test_y)), total=len(test_x)):
        name = f"{os.path.basename(os.path.dirname(x_path))}_{os.path.basename(x_path)}"

        # image & gt
        save_img, image = _prep_image(x_path, size)
        mask = _prep_mask(y_path, size)
        save_mask = np.stack([mask]*3, axis=-1)

        image = image.to(device)
        mask_t = torch.from_numpy((mask[None, None].astype(np.float32))/255.0).to(device)

        start_time = time.time()
        y_prob = tta_logits_average(model, image, scales=(0.75, 1.0, 1.25, 1.5, 1.75), use_amp=use_amp)
        #較快
        #y_prob = tta_logits_average(model, image, scales=(1.0,), use_amp=use_amp)
        x_pad, padH, padW = _pad_to_multiple(image, multiple=32)
        with torch.amp.autocast('cuda', enabled=(use_amp and device.type=='cuda')):
            y1_logit, _ = model(x_pad)
        y1_logit = _unpad(y1_logit, padH, padW)
        y1_prob = torch.sigmoid(y1_logit)

        y_prob = fusion_alpha * y1_prob + (1.0 - fusion_alpha) * y_prob
        time_taken.append(time.time() - start_time)

        # threshold first so reported TEST metrics follow the same binary rule as VALID
        pred = binarize_from_prob(y_prob, th=best_th)
        pred_t_raw = torch.from_numpy((pred[None, None].astype(np.float32))/255.0).to(device)
        raw_score = calculate_metrics(mask_t, pred_t_raw)
        metrics_score = list(map(add, metrics_score, raw_score))

        # optional post-processing for exported masks / optional final masks
        if use_morph and morph_k > 0:
            pred = morph_close(pred, k=morph_k, iters=1)
        pred = remove_small(pred, min_area=min_cc_area)
        if use_largest:
            pred = keep_largest_component(pred)

        pred3 = np.repeat(pred[..., None], 3, axis=2)

        line = np.ones((size[0], 10, 3), dtype=np.uint8) * 255
        cat = np.concatenate([save_img, line, save_mask, line, pred3], axis=1)
        cv2.imwrite(f"{save_path}/joint/{name}", cat)
        cv2.imwrite(f"{save_path}/mask/{name}", pred3)

    total, trainable = count_params(model)
    flops = estimate_flops(model, size, device)
    jaccard  = metrics_score[0]/len(test_x)
    f1       = metrics_score[1]/len(test_x)
    recall   = metrics_score[2]/len(test_x)
    precision= metrics_score[3]/len(test_x)
    acc      = metrics_score[4]/len(test_x)
    f2       = metrics_score[5]/len(test_x)
    print(f"Params: {total / 1e6:.3f}M")
    print(f"FLOPs: {flops / 1e9:.2f} GFLOPs")
    print(f"Jaccard: {jaccard:1.4f} - F1: {f1:1.4f} - Recall: {recall:1.4f} - Precision: {precision:1.4f} - Acc: {acc:1.4f} - F2: {f2:1.4f}  [thresholded metrics]")

    mean_fps = 1 / np.mean(time_taken)
    print("Mean FPS: ", mean_fps)

if __name__ == "__main__":
    seeding(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    USE_AMP_EVAL = False  # keep VAL/TEST deterministic & stable

    # model & weights
    model = build_doubleunet().to(device)
    model.load_state_dict(torch.load("files/checkpoint.pth", map_location=device))
    model.eval()

    # calibrated threshold
    best_th = 0.5

    if os.path.exists("files/best_th.txt"):
        try:
            with open("files/best_th.txt", "r") as f:
                best_th = float(f.read().strip())
        except Exception:
            pass


    fusion_alpha = 0.25
    if os.path.exists("files/fusion.txt"):
        try:
            with open("files/fusion.txt", "r") as f:
                fusion_alpha = float(f.read().strip() or 0.2)
        except Exception:
            pass


    # data
    dataset_path = r"C:/Users/user/Desktop/Doubleunet_pytorch1/cvc-clinicdb"
    (train_x, train_y), (valid_x, valid_y), (test_x, test_y) = load_data(dataset_path)
    size = (288, 288)
    # best threshold (once) - calibrate on VALID if missing
    th_path = "files/best_th.txt"
    if not os.path.exists(th_path):
        print("[TH] Calibrating best_th on VALID split ...")
        best_f1, best_th = calibrate_best_th(
            model, valid_x, valid_y, size,
            device=device, fusion_alpha=fusion_alpha,
            scales=(0.75, 1.0, 1.25, 1.5, 1.75),
            save_file=th_path, use_amp=USE_AMP_EVAL
        )
        print(f"[TH] best F1={best_f1:.4f} @ th={best_th:.3f}")
    else:
        # re-read to be safe (in case previous block failed)
        try:
            with open(th_path, "r") as f:
                best_th = float(f.read().strip())
        except Exception:
            pass

    save_path = "results"

    if os.path.exists(save_path):
        shutil.rmtree(save_path)

    for folder in ["mask", "joint"]:
        create_dir(f"{save_path}/{folder}")



    # fusion alpha (stage1 + stage2)
    fusion_path = "files/fusion.txt"
    if os.path.exists(fusion_path):
        pass  # 不要印 Loaded
    else:
        print("[Fusion] Calibrating fusion_alpha on VALID split ...")
        best_f1, best_a = calibrate_fusion_alpha(
            model, valid_x, valid_y, size, best_th,
            device=device,
            alphas=[i * 0.05 for i in range(0, 9)],  # 0.00~0.40
            scales=(0.75, 1.0, 1.25, 1.5, 1.75),
            save_file=fusion_path,
            use_amp=USE_AMP_EVAL
        )
        fusion_alpha = float(best_a)
        print(f"[Fusion] best F1={best_f1:.4f} @ alpha={fusion_alpha:.3f}")


    post_path = "files/postproc.txt"
    if os.path.exists(post_path):
        with open(post_path, "r") as f:
            a, k, lg = f.read().strip().split(",")
        min_cc_area, morph_k, use_largest = int(a), int(k), bool(int(lg))
    else:
        print("[Postproc] Calibrating on VALID split ...")
        best_f1, min_cc_area, morph_k, use_largest = calibrate_postproc(
            model, valid_x, valid_y, size, best_th,
            device=device, fusion_alpha=fusion_alpha, scales=(0.75, 1.0, 1.25, 1.5, 1.75),
            use_amp=USE_AMP_EVAL
        )
        print(f"[Postproc] best F1={best_f1:.4f} @ area={min_cc_area}, k={morph_k}, largest={use_largest}")
    evaluate(model, save_path, test_x, test_y, size, best_th=best_th,
             min_cc_area=min_cc_area, use_largest=use_largest,
             use_morph=(morph_k > 0), morph_k=morph_k, use_amp=USE_AMP_EVAL)
