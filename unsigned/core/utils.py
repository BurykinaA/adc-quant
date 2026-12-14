import torch


def compute_kurtosis_loss(weight: torch.Tensor, target_kurtosis: float = 1.8) -> torch.Tensor:
    # Kurtosis of the weights, E[((W - mean) / std)^4] (Eq. 6)
    mean_w = weight.mean()
    std_w = weight.std()
    std_w = torch.clamp(std_w, min=1e-6)
    
    normalized = (weight - mean_w) / std_w
    kurtosis = (normalized ** 4).mean()
    
    loss = (kurtosis - target_kurtosis) ** 2
    return loss
    