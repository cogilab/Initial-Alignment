import torch
import numpy as np

def initialization(model: torch.nn.Module,
                   angle: float) -> torch.nn.Module:
    """
    Initialize the model with aligning forward with backward weights.
    Args:
        model: The model to initialize.
        angle: The alignment angle in degrees.
    Returns:
        model: The initialized model with aligned weights.
    """
    for m in model.modules():
        if not hasattr(m, 'weight'):
            continue
        if hasattr(m, 'weight_backward'):
            b = m.weight_backward.data.clone()
        elif hasattr(m, 'weight_fa'):
            b = m.weight_fa.data.clone()
        else:
            continue

        w = m.weight.data.clone()
        # new_w = w * np.sin(np.deg2rad(angle)) + b * np.cos(np.deg2rad(angle))
        # m.weight.data.copy_(new_w)
        new_b = w * np.cos(np.deg2rad(angle)) + b * np.sin(np.deg2rad(angle))
        if hasattr(m, 'weight_fa'):
            m.weight_fa.data.copy_(new_b)
        elif hasattr(m, 'weight_backward'):
            m.weight_backward.data.copy_(new_b)

    return model

def initialize_angles(model_ifa: list, init_angles: list, num_net: int) -> list:
    """
    Initialize a list of models with different angles.
    Args:
        models: List of models to initialize.
        angles: List of angles for initialization.
    Returns:
        initialized_models: List of initialized models.
    """
    for angle_idx, angle in enumerate(init_angles):
        for net_idx in range(num_net):
            initialization(model_ifa[angle_idx][net_idx], angle)

            # Check the initial angle between forward and backward weights
            if net_idx == 0:
                model = model_ifa[angle_idx][net_idx]
                for layer in model.modules():
                    if hasattr(layer, 'weight') and (hasattr(layer, 'weight_fa') or hasattr(layer, 'weight_backward')):
                        w = layer.weight.data.clone().view(-1)
                        if hasattr(layer, 'weight_fa'):
                            b = layer.weight_fa.data.clone().view(-1)
                        else:
                            b = layer.weight_backward.data.clone().view(-1)
                
                cos_theta = torch.nn.functional.cosine_similarity(w, b, dim=0)
                theta = torch.acos(cos_theta) * 180 / np.pi
                print(f"Initial angle {angle}: {np.mean(theta.cpu().numpy()):.2f} degrees")
    
    return model_ifa