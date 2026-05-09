import torch
import torch.nn as nn
import torch.nn.functional as F

""" Loss Functions -------------------------------------- """
def _dice_loss_from_probs(probs, targets, smooth: float = 1e-6, per_image: bool = True):
    """
    probs:  (B,1,H,W) in [0,1]
    targets:(B,1,H,W) in {0,1}
    """
    if per_image:
        dims = (1, 2, 3)
        intersection = (probs * targets).sum(dims)
        union = probs.sum(dims) + targets.sum(dims)
        dice = (2.0 * intersection + smooth) / (union + smooth)
        return 1.0 - dice.mean()
    else:
        intersection = (probs * targets).sum()
        union = probs.sum() + targets.sum()
        dice = (2.0 * intersection + smooth) / (union + smooth)
        return 1.0 - dice

class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1e-6, per_image: bool = True):
        super().__init__()
        self.smooth = smooth
        self.per_image = per_image

    def forward(self, inputs, targets):
        # inputs are logits; dice uses probabilities
        probs = torch.sigmoid(inputs)
        return _dice_loss_from_probs(probs, targets, smooth=self.smooth, per_image=self.per_image)

class DiceBCELoss(nn.Module):
    """
    AMP-safe: BCEWithLogits + Dice (on probs). Keeps the original class name.
    """
    def __init__(self, bce_weight: float = 1.0, dice_weight: float = 1.0,
                 smooth: float = 1e-6, per_image: bool = True):
        super().__init__()
        self.bce_w = bce_weight
        self.dice_w = dice_weight
        self.smooth = smooth
        self.per_image = per_image

    def forward(self, inputs, targets):
        # BCE on logits (safe with autocast)
        bce = F.binary_cross_entropy_with_logits(inputs, targets, reduction='mean')
        # Dice on probabilities
        probs = torch.sigmoid(inputs)
        dice = _dice_loss_from_probs(probs, targets, smooth=self.smooth, per_image=self.per_image)
        return self.bce_w * bce + self.dice_w * dice


def dice_loss(logits, targets, eps: float = 1e-7):
    p = torch.sigmoid(logits)
    inter = (p * targets).sum(dim=(1,2,3))
    den   = p.sum(dim=(1,2,3)) + targets.sum(dim=(1,2,3))
    dice  = (2*inter + eps) / (den + eps)
    return 1.0 - dice.mean()


""" Metrics ------------------------------------------ """
def precision(y_true, y_pred):
    intersection = (y_true * y_pred).sum()
    return (intersection + 1e-15) / (y_pred.sum() + 1e-15)

def recall(y_true, y_pred):
    intersection = (y_true * y_pred).sum()
    return (intersection + 1e-15) / (y_true.sum() + 1e-15)

def F2(y_true, y_pred, beta=2):
    p = precision(y_true,y_pred)
    r = recall(y_true, y_pred)
    return (1+beta**2.) *(p*r) / float(beta**2*p + r + 1e-15)

def dice_score(y_true, y_pred):
    return (2 * (y_true * y_pred).sum() + 1e-15) / (y_true.sum() + y_pred.sum() + 1e-15)

def jac_score(y_true, y_pred):
    intersection = (y_true * y_pred).sum()
    union = y_true.sum() + y_pred.sum() - intersection
    return (intersection + 1e-15) / (union + 1e-15)


