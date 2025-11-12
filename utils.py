import torch


def dice_loss_from_logits(logits, targets, eps=1e-6):
    """
    Calculate Dice loss from model logits.
    
    Args:
        logits: Raw model outputs (before sigmoid)
        targets: Ground truth masks (0/1)
        eps: Small value to avoid division by zero
        
    Returns:
        Scalar tensor: Average Dice loss over batch
    """
    probs = torch.sigmoid(logits)
    targets = targets.float()
    
    dims = (1, 2, 3)
    intersection = (probs * targets).sum(dims)
    union = probs.sum(dims) + targets.sum(dims)
    dice = (2.0 * intersection + eps) / (union + eps)
    
    return 1.0 - dice.mean()


@torch.no_grad()
def dice_score_from_logits(logits, targets, eps=1e-6):
    """
    Calculate Dice score from model logits for evaluation.
    Uses hard threshold (>0.5) for predictions.
    
    Args:
        logits: Raw model outputs (before sigmoid)
        targets: Ground truth masks (0/1)
        eps: Small value to avoid division by zero
        
    Returns:
        Float: Average Dice score over batch
    """
    probs = torch.sigmoid(logits)
    preds = (probs > 0.5).float()
    targets = targets.float()
    
    dims = (1, 2, 3)
    intersection = (preds * targets).sum(dims)
    union = preds.sum(dims) + targets.sum(dims)
    dice = (2.0 * intersection + eps) / (union + eps)
    
    return dice.mean().item()
