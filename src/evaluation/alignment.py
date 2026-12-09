import numpy as np


def vector_angle(v: np.ndarray,
                 w: np.ndarray) -> float:
    """
    Calculate the angle in degrees between two vectors.
    Args:
        v: First vector.
        w: Second vector.
    Returns:
        angle: Angle in degrees between the two vectors.
    """
    angle = np.rad2deg(np.arccos(v.dot(w)/(np.linalg.norm(v)*np.linalg.norm(w))))
    if np.isnan(angle):
        angle = 0
    return angle


def weight_protractor(w: np.ndarray,
                      b: np.ndarray,
                      layer: int) -> np.ndarray:
    """
    Calculate the angle between the forward and backward weights of a specific layer across multiple epochs.
    Args:
        w: Forward weights of the model across epochs.
        b: Fixed backward weights.
        layer: Index of the layer for which to calculate the angles.
    Returns:
        result: A 2D array where each row corresponds to a neuron and each column corresponds to an epoch,
                containing the angle between the forward and backward weights for that neuron in that epoch.
    """
    input_size = w[0][layer].shape[-1]
    epochs_len = len(w)
    
    result = np.zeros((input_size, epochs_len))

    for neuron_idx in range(input_size):
        for epoch in range(epochs_len):
            tmp_w = w[epoch][layer][:,neuron_idx]
            tmp_b = b[layer][:,neuron_idx]
            tmp_angle = vector_angle(tmp_b, tmp_w)
            result[neuron_idx, epoch] = tmp_angle
            
    return result
