
import os
import random
import time
import datetime
import numpy as np
import albumentations as A
import cv2
from glob import glob
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from utils import seeding, create_dir, print_and_save, shuffling, epoch_time
from model6 import build_doubleunet
from metrics import DiceBCELoss
import timm

# -----------------------------
# Reproducible DataLoader workers (Windows spawn-safe)
# -----------------------------
SEED = 42

def seed_worker(worker_id: int):
    """Seed numpy/random in each DataLoader worker (must be top-level for Windows spawn)."""
    import numpy as np
    import random
    import torch
    worker_seed = (torch.initial_seed() + worker_id) % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# -------------------------
# Dataset profiles (single-dataset training)
IMG_SIZE = 288

# 用網格遮擋替代 Cutout/CoarseDropout（版本相容）
try:
    cd = A.GridDropout(p=0.2)
except Exception:
    cd = A.NoOp()

maybe_shadow = A.RandomBrightnessContrast(0.1, 0.1, p=0.15)


DATASET_NAME = "POLYP"

PROFILES = {
    "POLYP": {
        "mean": (0.485, 0.456, 0.406),
        "std":  (0.229, 0.224, 0.225),
        "transform": A.Compose([
            A.CropNonEmptyMaskIfExists(IMG_SIZE, IMG_SIZE, p=0.8),
            A.Affine(
                scale=(0.90, 1.10),
                translate_percent={"x": (-0.05, 0.05), "y": (-0.05, 0.05)},
                rotate=(-15, 15),
                # 你這版 Albumentations 不吃 mode 參數，就拿掉；避免黑邊可加 fit_output=True
                fit_output=False,
                p=0.9
            ),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.2),
            A.OneOf([
                A.RandomBrightnessContrast(0.25, 0.25, p=1.0),
                A.RandomGamma((70, 130), p=1.0),
                A.ColorJitter(0.15, 0.15, 0.10, 0.02, p=1.0),
            ], p=0.7),
            maybe_shadow,
            A.ImageCompression(quality_range=(60, 100), compression_type='jpeg', p=0.2),
            A.OneOf([
                A.GaussianBlur(blur_limit=(3, 7), p=1.0),
                A.MotionBlur(blur_limit=(3, 7), p=1.0),
            ], p=0.2),
            cd,
        ]),
        "valid_transform": A.Compose([]),
    },
}

# 方便取用
CFG = PROFILES[DATASET_NAME]

# Default TTA scales used for validation/test
TTA_SCALES = (0.75, 1.0, 1.25, 1.5, 1.75)
# --- 放在 train.py 開頭區（imports 後） ---
def soft_iou_loss(logits, targets, eps=1e-7):
    p = torch.sigmoid(logits)
    inter = (p * targets).sum(dim=(1,2,3))
    union = (p + targets - p * targets).sum(dim=(1,2,3))
    return 1.0 - ((inter + eps) / (union + eps)).mean()


# -----------------------------
# Data loading
# -----------------------------
def load_data(path):
    img_list  = sorted(glob(os.path.join(path, "images", "*.*")))
    mask_list = sorted(glob(os.path.join(path, "masks",  "*.*")))
    if len(img_list) != len(mask_list):
        raise RuntimeError(f"[load_data] images ({len(img_list)}) != masks ({len(mask_list)}). Check filenames.")

    train_x_all, test_x, train_y_all, test_y = train_test_split(
        img_list, mask_list, test_size=0.10, random_state=42, shuffle=True
    )
    train_x, valid_x, train_y, valid_y = train_test_split(
        train_x_all, train_y_all, test_size=0.1111, random_state=42, shuffle=True
    )
    return (train_x, train_y), (valid_x, valid_y), (test_x, test_y)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

class DATASET(Dataset):
    def __init__(self, images_path, masks_path, size, transform=None):
        super().__init__()
        self.images_path = images_path
        self.masks_path = masks_path
        self.size = size  # (W, H)
        self.transform = transform
        self.n_samples = len(images_path)

    def __getitem__(self, index):
        # Read BGR image & gray mask
        image = cv2.imread(self.images_path[index], cv2.IMREAD_COLOR)
        mask  = cv2.imread(self.masks_path[index],  cv2.IMREAD_GRAYSCALE)

        # Albumentations (works with BGR fine)
        if self.transform is not None:
            aug = self.transform(image=image, mask=mask)
            image, mask = aug["image"], aug["mask"]

        # Resize
        image = cv2.resize(image, self.size, interpolation=cv2.INTER_LINEAR)
        mask  = cv2.resize(mask,  self.size, interpolation=cv2.INTER_NEAREST)  # keep labels crisp

        # Convert BGR -> RGB to match timm pretrained backbones
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # To float [0,1]
        image = image.astype(np.float32) / 255.0
        # Normalize with ImageNet stats for ConvNeXtV2
        image = (image - IMAGENET_MEAN) / IMAGENET_STD
        # HWC -> CHW
        image = np.transpose(image, (2, 0, 1))

        # Mask to {0,1} and add channel dim
        mask = (mask.astype(np.float32) / 255.0)[None, :, :]

        return image, mask

    def __len__(self):
        return self.n_samples

# -----------------------------
# EMA
# -----------------------------
from copy import deepcopy
class ModelEMA:
    def __init__(self, model, decay=0.999):
        self.ema = deepcopy(model).eval()
        for p in self.ema.parameters(): p.requires_grad_(False)
        self.decay = decay
    @torch.no_grad()
    def update(self, model):
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            v.copy_(v * self.decay + msd[k] * (1. - self.decay))


@torch.no_grad()
def _pad_to_multiple(x, multiple=32):
    # x: (B,C,H,W)
    B, C, H, W = x.shape
    padH = (multiple - H % multiple) % multiple
    padW = (multiple - W % multiple) % multiple
    if padH or padW:
        x = F.pad(x, (0, padW, 0, padH), value=0.0)
    return x, padH, padW

def _unpad(x, padH, padW):
    if padH or padW:
        return x[..., :-padH if padH else None, :-padW if padW else None]
    return x

_SOBEL_KX = torch.tensor([[[[-1,0,1],[-2,0,2],[-1,0,1]]]], dtype=torch.float32)
_SOBEL_KY = torch.tensor([[[[-1,-2,-1],[0,0,0],[1,2,1]]]], dtype=torch.float32)

def edge_map(x):
    # x: [B,1,H,W] or [B,1,H,W] prob/mask
    kx = _SOBEL_KX.to(device=x.device, dtype=x.dtype)
    ky = _SOBEL_KY.to(device=x.device, dtype=x.dtype)
    gx = torch.nn.functional.conv2d(x, kx, padding=1)
    gy = torch.nn.functional.conv2d(x, ky, padding=1)
    return torch.clamp((gx.abs() + gy.abs()), 0, 1)


# -----------------------------
# Train / Eval
# -----------------------------
def train_one_epoch(model, ema, loader, optimizer, loss_fn, device,
                    scaler=None, max_norm: float = 1.0,
                    aux_w: float = 0.3, grad_accum_steps: int = 1,
                    iou_w: float = 0.2):
    model.train()

    from utils import calculate_metrics
    import numpy as _np

    epoch_loss = 0.0
    epoch_jac = 0.0
    epoch_f1 = 0.0
    epoch_recall = 0.0
    epoch_precision = 0.0

    optimizer.zero_grad(set_to_none=True)

    num_batches = len(loader)

    for step, (x, y) in enumerate(loader, start=1):
        x = torch.as_tensor(x, dtype=torch.float32, device=device)
        y = torch.as_tensor(y, dtype=torch.float32, device=device)

        with torch.amp.autocast('cuda', enabled=(scaler is not None and scaler.is_enabled())):
            p1, p2 = model(x)
            loss_main = aux_w * loss_fn(p1, y) + (1.0 - aux_w) * loss_fn(p2, y)
            if iou_w > 0.0:
                loss_main = loss_main + iou_w * soft_iou_loss(p2, y)
             # <<< 在這裡加入 boundary loss>>>
            pb = torch.sigmoid(p2)
            eb, et = edge_map(pb), edge_map(y.to(dtype=pb.dtype))
            loss_main = loss_main + 0.15 * torch.nn.functional.l1_loss(eb, et)

        epoch_loss += loss_main.detach().item()

        loss_back = loss_main / max(1, grad_accum_steps)
        if scaler is not None:
            scaler.scale(loss_back).backward()
        else:
            loss_back.backward()

        # ---- 這段改了：不要解包，容錯各種回傳格式 ----
        with torch.no_grad():
            p2_prob = torch.sigmoid(p2)
            bs_j, bs_f1, bs_rec, bs_pre = [], [], [], []
            for yt, yp in zip(y, p2_prob):
                score = calculate_metrics(yt, yp)
                if isinstance(score, dict):
                    j  = float(score.get('jaccard', score.get('iou', 0.0)))
                    f1 = float(score.get('f1', score.get('dice', 0.0)))
                    re = float(score.get('recall', 0.0))
                    pr = float(score.get('precision', 0.0))
                else:
                    # 允許回傳長度 > 4，只取前四個 (Jaccard/F1/Recall/Precision)
                    j, f1, re, pr = map(float, list(score)[:4])
                bs_j.append(j); bs_f1.append(f1); bs_rec.append(re); bs_pre.append(pr)
            epoch_jac       += float(_np.mean(bs_j))
            epoch_f1        += float(_np.mean(bs_f1))
            epoch_recall    += float(_np.mean(bs_rec))
            epoch_precision += float(_np.mean(bs_pre))
        # --------------------------------------------------

        if step % max(1, grad_accum_steps) == 0:
            if scaler is not None:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            if scaler is not None:
                scaler.step(optimizer); scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if ema is not None:
                ema.update(model)

    remainder = num_batches % max(1, grad_accum_steps)
    if remainder != 0:
        if scaler is not None:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        if scaler is not None:
            scaler.step(optimizer); scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if ema is not None:
            ema.update(model)

    n = num_batches
    return (epoch_loss / n, [epoch_jac / n, epoch_f1 / n, epoch_recall / n, epoch_precision / n])


@torch.no_grad()
def val_prob(xb, model, fusion_alpha: float = 0.20, scales=TTA_SCALES, use_amp: bool = False):
    # y2：多尺度 TTA
    B, C, H, W = xb.shape
    acc = None
    for s in scales:
        Hs, Ws = int(round(H*s)), int(round(W*s))
        xs = F.interpolate(xb, size=(Hs, Ws), mode="bilinear", align_corners=False)
        xs, padH, padW = _pad_to_multiple(xs, multiple=32)
        with torch.amp.autocast('cuda', enabled=(use_amp and torch.cuda.is_available())):
            y1_logit_s, y2_logit_s = model(xs)
        y2_logit_s = _unpad(y2_logit_s, padH, padW)
        y2_prob_s  = torch.sigmoid(y2_logit_s)
        y2_prob_s  = F.interpolate(y2_prob_s, size=(H, W), mode="bilinear", align_corners=False)
        acc = y2_prob_s if acc is None else (acc + y2_prob_s)
    y2_prob = acc / float(len(scales))

    # y1：單次 forward（原尺寸）
    xpad, padH, padW = _pad_to_multiple(xb, multiple=32)
    with torch.amp.autocast('cuda', enabled=(use_amp and torch.cuda.is_available())):
        y1_logit, _ = model(xpad)
    y1_prob = torch.sigmoid(_unpad(y1_logit, padH, padW))

    return fusion_alpha * y1_prob + (1.0 - fusion_alpha) * y2_prob


@torch.no_grad()
def evaluate(model, loader, loss_fn, device, use_amp: bool = False,
             fusion_alpha: float = 0.25, scales=TTA_SCALES, thr: float = 0.5):
    model.eval()
    epoch_loss = 0.0
    epoch_jac = 0.0
    epoch_f1 = 0.0
    epoch_recall = 0.0
    epoch_precision = 0.0

    for x, y in loader:
        x = x.to(device, dtype=torch.float32)
        y = y.to(device, dtype=torch.float32)

        with torch.amp.autocast('cuda', enabled=use_amp):
            p1, p2 = model(x)
            loss = loss_fn(p1, y) + loss_fn(p2, y)

        epoch_loss += loss.item()

        prob = val_prob(x, model, fusion_alpha=fusion_alpha, scales=scales, use_amp=use_amp)
        pred = (prob > float(thr)).float()

        inter = (pred * y).sum(dim=(1, 2, 3))
        union = ((pred + y) > 0).float().sum(dim=(1, 2, 3))
        pred_pos = pred.sum(dim=(1, 2, 3))
        gt_pos = y.sum(dim=(1, 2, 3))

        batch_jac = (inter + 1e-7) / (union + 1e-7)
        batch_f1 = (2 * inter + 1e-7) / (pred_pos + gt_pos + 1e-7)
        batch_recall = (inter + 1e-7) / (gt_pos + 1e-7)
        batch_precision = (inter + 1e-7) / (pred_pos + 1e-7)

        epoch_jac += float(batch_jac.mean().item())
        epoch_f1 += float(batch_f1.mean().item())
        epoch_recall += float(batch_recall.mean().item())
        epoch_precision += float(batch_precision.mean().item())

    n = len(loader)
    return (epoch_loss/n, [epoch_jac/n, epoch_f1/n, epoch_recall/n, epoch_precision/n])
# -----------------------------
# Threshold calibration (on valid set) — maximizes F1
# -----------------------------
@torch.no_grad()
def calibrate_threshold(model, loader, device,
                        fusion_alpha: float = 0.25,
                        scales=(0.75, 1.0, 1.25, 1.5),
                        ths=np.linspace(0.40, 0.60, 21)):
    """
    在 VALID 上校準「融合後機率」的最佳二值化門檻（只掃 threshold）：
      - y2：多尺度 TTA 平均
      - y1：單次 forward（原尺寸）
      - prob = fusion_alpha * y1_prob + (1 - fusion_alpha) * y2_prob
    回傳：best_th, best_f1（與原簽名一致，不動主流程）
    """
    model.eval()
    best_th = 0.5
    best_f1 = -1.0

    for th in ths:
        TP = FP = FN = 0.0
        for xb, yb in loader:
            xb = torch.as_tensor(xb, dtype=torch.float32, device=device)  # (B,C,H,W) 已經是標準化後的 tensor 資料
            yb = torch.as_tensor(yb, dtype=torch.float32, device=device)  # (B,1,H,W)

            # ---- y2：多尺度 TTA 平均（與 test 邏輯對齊）----
            B, C, H, W = xb.shape
            acc = None
            for s in scales:
                Hs, Ws = int(round(H * s)), int(round(W * s))
                xs = F.interpolate(xb, size=(Hs, Ws), mode="bilinear", align_corners=False)
                xs, padH, padW = _pad_to_multiple(xs, multiple=32)
                with torch.amp.autocast('cuda', enabled=True):
                    y1_logit_s, y2_logit_s = model(xs)
                y2_logit_s = _unpad(y2_logit_s, padH, padW)
                y2_prob_s  = torch.sigmoid(y2_logit_s)
                y2_prob_s  = F.interpolate(y2_prob_s, size=(H, W), mode="bilinear", align_corners=False)
                acc = y2_prob_s if acc is None else (acc + y2_prob_s)
            y2_prob = acc / float(len(scales))

            # ---- y1：單次 forward（原尺寸，與 test 對齊）----
            xpad, padH, padW = _pad_to_multiple(xb, multiple=32)
            with torch.amp.autocast('cuda', enabled=True):
                y1_logit, _ = model(xpad)
            y1_logit = _unpad(y1_logit, padH, padW)
            y1_prob  = torch.sigmoid(y1_logit)

            # ---- 融合 + 門檻 ----
            prob = fusion_alpha * y1_prob + (1.0 - fusion_alpha) * y2_prob
            pred = (prob > th).float()

            TP += (pred * yb).sum().item()
            FP += (pred * (1.0 - yb)).sum().item()
            FN += ((1.0 - pred) * yb).sum().item()

        f1 = (2 * TP) / (2 * TP + FP + FN + 1e-7)
        if f1 > best_f1:
            best_f1 = f1
            best_th = float(th)

    return best_th, best_f1

def set_backbone_trainable(model, trainable: bool):
    # Freeze or unfreeze ConvNeXtV2 backbone in encoder1
    for p in model.e1.backbone.parameters():
        p.requires_grad_(trainable)

# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    seeding(42)
    create_dir("files")

    train_log_path = "files/train_log.txt"
    if not os.path.exists(train_log_path):
        with open(train_log_path, "w") as f:
            f.write("\n")

    datetime_object = str(datetime.datetime.now())
    print_and_save(train_log_path, datetime_object)
    print("")

    # Hyperparameters
    image_size = IMG_SIZE
    size = (image_size, image_size)
    batch_size = 4
    num_epochs = 150
    lr = 2e-4
    weight_decay = 1e-4
    early_stopping_patience = 500
    freeze_backbone_epochs = 5
    use_amp = True
    checkpoint_path = "files/checkpoint.pth"
    dataset_path = r"C:/Users/user/Desktop/Doubleunet_pytorch1/cvc-clinicdb"
    data_str = f"Image Size: {size}\nBatch Size: {batch_size}\nLR: {lr}\nWeight Decay: {weight_decay}\nEpochs: {num_epochs}\n"
    data_str += f"Early Stopping Patience: {early_stopping_patience}\nFreeze Backbone (epochs): {freeze_backbone_epochs}\n"
    print_and_save(train_log_path, data_str)

    # Read fusion alpha (y1/y2 blending) if provided
    fusion_alpha = 0.0
    if os.path.exists("files/fusion.txt"):
        try:
            with open("files/fusion.txt", "r") as f:
                fusion_alpha = float(f.read().strip() or 0.25)
        except Exception:
            pass

    # Dataset
    (train_x, train_y), (valid_x, valid_y), (test_x, test_y) = load_data(dataset_path)
    train_x, train_y = shuffling(train_x, train_y)
    data_str = f"Dataset Size:\nTrain: {len(train_x)} - Valid: {len(valid_x)} - Test: {len(test_x)}\n"
    print_and_save(train_log_path, data_str)

    # Override normalization constants as well (used in DATASET.__getitem__)
    IMAGENET_MEAN = np.array(CFG["mean"], dtype=np.float32)
    IMAGENET_STD = np.array(CFG["std"], dtype=np.float32)

    train_transform = CFG["transform"]
    valid_transform = CFG["valid_transform"]
    # Datasets & Loaders
    train_dataset = DATASET(train_x, train_y, size, transform=train_transform)
    valid_dataset = DATASET(valid_x, valid_y, size, transform=valid_transform)

    # ===== 固定 DataLoader worker seed（Windows：seed_worker 必須在檔案最上層）=====
    g = torch.Generator()
    g.manual_seed(SEED)
    # ==========================================================
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        drop_last=True,
        worker_init_fn=seed_worker,
        generator=g
    )

    valid_loader = DataLoader(
        dataset=valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        worker_init_fn=seed_worker,
        generator=g
    )

    # Model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_doubleunet().to(device)

    # EMA
    ema = ModelEMA(model, decay=0.999)

    # Optionally freeze backbone at start
    set_backbone_trainable(model, False)

    # 兩組學習率：backbone 用較小 LR
    backbone_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("e1.backbone") or ".e1.backbone." in name:
            backbone_params.append(p)
        else:
            head_params.append(p)

    if len(backbone_params) == 0:
        # fallback: 單組參數（以防命名不符）
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        optimizer = torch.optim.AdamW(
            [{'params': backbone_params, 'lr': lr * 0.25, 'weight_decay': weight_decay},
             {'params': head_params, 'lr': lr, 'weight_decay': weight_decay}]
        )

    # scheduler 盯 F1（mode='max'）
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=5)
    loss_fn = DiceBCELoss()

    # New AMP API
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    print_and_save(train_log_path, "Optimizer: AdamW (two-group LR)\nLoss: BCEWithLogits + Dice\n")

    best_valid_f1 = None
    early_stopping_count = 0

    lr_hist = []  # [(epoch, val_f1, lr_backbone, lr_head)]
    err_hist = []  # [(epoch, train_err, val_err)]

    for epoch in range(num_epochs):
        if epoch == freeze_backbone_epochs:
            set_backbone_trainable(model, True)
        # ----- gate warm-up schedule -----
        # 例：前 5 個 epoch 全放行；第 6~15 個 epoch 緩慢打開；之後全開
        if epoch < 5:
            s = 0.0
        elif epoch < 15:
            s = (epoch - 5) / 10.0
        else:
            s = 1.0

        model.gate_strength = float(s)
        # EMA 模型也要同步（因為你用 ema.ema 做 validation）:contentReference[oaicite:5]{index=5}
        ema.ema.gate_strength = float(s)
        # --------------------------------

        start_time = time.time()
        aux_w = 0.5 if epoch < 10 else (0.3 if epoch < 30 else 0.2)
        iou_w = 0.2  # 先用 0.2，觀察如有過擬合再降到 0.1
        train_loss, train_metrics = train_one_epoch(
            model, ema, train_loader, optimizer, loss_fn, device,
            scaler=scaler, max_norm=1.0, aux_w=aux_w, iou_w=iou_w,
            grad_accum_steps=4
        )
        # 先在 VALID 上校準 threshold，再用同一套 threshold 規則做 validation
        valid_best_th, _ = calibrate_threshold(
            ema.ema, valid_loader, device,
            fusion_alpha=fusion_alpha, scales=TTA_SCALES
        )
        valid_loss, valid_metrics = evaluate(
            ema.ema, valid_loader, loss_fn, device,
            use_amp=False, fusion_alpha=fusion_alpha, scales=TTA_SCALES,
            thr=valid_best_th
        )
        scheduler.step(valid_metrics[1])  # 盯 threshold-calibrated VALID F1

        # 取目前 optimizer 的 lr（ReduceLROnPlateau 用 param_groups 看最準）
        if len(optimizer.param_groups) >= 2:
            lr_bb = optimizer.param_groups[0]["lr"]  # backbone lr
            lr_hd = optimizer.param_groups[1]["lr"]  # head lr
        else:
            lr_bb = lr_hd = optimizer.param_groups[0]["lr"]

        lr_msg = f"\tLR: backbone={lr_bb:.3e}, head={lr_hd:.3e} | val_th={valid_best_th:.3f}\n"
        print_and_save(train_log_path, lr_msg)
        lr_hist.append((epoch + 1, float(valid_metrics[1]), lr_bb, lr_hd))
        train_err = 1.0 - float(train_metrics[1])  # 1 - train F1
        val_err = 1.0 - float(valid_metrics[1])  # 1 - val F1
        err_hist.append((epoch + 1, train_err, val_err))

        cur_f1 = float(valid_metrics[1])
        if best_valid_f1 is None or cur_f1 > best_valid_f1:
            if best_valid_f1 is None:
                msg = f"First validation: F1={cur_f1:.4f}. Saving checkpoint: {checkpoint_path}"
            else:
                msg = f"Valid F1 improved from {best_valid_f1:.4f} to {cur_f1:.4f}. Saving checkpoint: {checkpoint_path}"
            print_and_save(train_log_path, msg)

            best_valid_f1 = cur_f1
            torch.save(ema.ema.state_dict(), checkpoint_path)
            early_stopping_count = 0
        else:
            early_stopping_count += 1

        end_time = time.time()
        epoch_mins = int((end_time - start_time)//60)
        epoch_secs = int((end_time - start_time)%60)
        data_str = (f"Epoch: {epoch+1:02} | Epoch Time: {epoch_mins}m {epoch_secs}s\n"
                    f"\tTrain Loss: {train_loss:.4f} - Jaccard: {train_metrics[0]:.4f} - F1: {train_metrics[1]:.4f} - Recall: {train_metrics[2]:.4f} - Precision: {train_metrics[3]:.4f}\n"
                    f"\t Val. Loss: {valid_loss:.4f} - Jaccard: {valid_metrics[0]:.4f} - F1: {valid_metrics[1]:.4f} - Recall: {valid_metrics[2]:.4f} - Precision: {valid_metrics[3]:.4f}\n")
        print_and_save(train_log_path, data_str)

        if early_stopping_count >= early_stopping_patience:
            print_and_save(train_log_path, f"Early stopping after {early_stopping_patience} epochs without F1 improvement.\n")
            break

    # ===== Save LR history =====
    import csv

    csv_path = "files/lr_history.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "val_f1", "lr_backbone", "lr_head"])
        w.writerows(lr_hist)

    # 畫圖（如果環境沒有 matplotlib，至少 CSV 也會留下來）
    try:
        import matplotlib.pyplot as plt

        epochs = [r[0] for r in lr_hist]
        lr_bb_list = [r[2] for r in lr_hist]
        lr_hd_list = [r[3] for r in lr_hist]

        plt.figure()
        plt.plot(epochs, lr_bb_list, label="backbone LR")
        plt.plot(epochs, lr_hd_list, label="head LR")
        plt.yscale("log")
        plt.xlabel("Epoch")
        plt.ylabel("Learning rate (log scale)")
        plt.title("Learning rate curve")
        plt.legend()
        plt.tight_layout()
        plt.savefig("files/lr_curve.png", dpi=200)
        plt.close()
    except Exception as e:
        print_and_save(train_log_path, f"[LR Plot] matplotlib not available or failed: {e}\n")

    # ===== Save Error history (1 - F1) =====
    import csv

    csv_path = "files/err_history.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_err(1-f1)", "val_err(1-f1)"])
        w.writerows(err_hist)

    try:
        import matplotlib.pyplot as plt

        epochs = [r[0] for r in err_hist]
        tr = [r[1] for r in err_hist]
        va = [r[2] for r in err_hist]

        plt.figure()
        plt.plot(epochs, tr, label="train error (1-F1)")
        plt.plot(epochs, va, label="val error (1-F1)")
        plt.xlabel("Epoch")
        plt.ylabel("Error")
        plt.title("Error curve (1 - F1)")
        plt.legend()
        plt.tight_layout()
        plt.savefig("files/err_curve.png", dpi=200)
        plt.close()
    except Exception as e:
        print_and_save(train_log_path, f"[Err Plot] failed: {e}\n")

    # 門檻校準（用 EMA 權重）
    ema.ema.load_state_dict(torch.load(checkpoint_path, map_location=device))
    best_th, best_f1 = calibrate_threshold(ema.ema, valid_loader, device, fusion_alpha=fusion_alpha, scales=TTA_SCALES)
    with open("files/best_th.txt", "w") as f:
       f.write(str(best_th))
    print_and_save(train_log_path, f"[Calibrate] best_th={best_th:.2f}, Val F1={best_f1:.4f}\n")
