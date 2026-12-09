import numpy as np
import copy
import torch

def get_params(model_orig: torch.nn.Module,
               model_perb: torch.nn.Module,
               direction: np.ndarray,
               alpha: float) -> torch.nn.Module:
    """
    Perturb the parameters of the model using the given direction and alpha.
    Args:
        model_orig: The original model whose parameters are used as a base.
        model_perb: The model to be perturbed.
        direction: The direction in which to perturb the parameters.
        alpha: The scaling factor for the perturbation.
    Returns:
        model_perb: The perturbed model with updated parameters.
    """
    
    direction_idx = 0
    for name_orig, param_orig in model_orig.named_parameters():
        if name_orig.split(".")[-1] in ["weight", "bias"]:
            for name_perb, param_perb in model_perb.named_parameters():
                if name_orig == name_perb:
                    param_perb.data = param_orig.data + alpha * direction[direction_idx]
                    direction_idx += 1

    return model_perb


def get_3d_loss_landscape(model: torch.nn.Module,
                          top_eigvecs: np.ndarray,
                          inputs: torch.Tensor,
                          targets: torch.Tensor,
                          criterion: torch.nn.Module,
                          num_points: int,
                          alphas: list,
                          betas: list) -> np.ndarray:
    """
    Generate a 3D loss landscape by perturbing the model parameters in two directions.
    Args:
        model: The original model.
        top_eigvecs: The top eigenvectors used for perturbation.
        inputs: Input data for the model.
        targets: Target labels for the input data.
        criterion: Loss function to compute the loss.
        num_points: Number of points in each direction for the grid.
        alphas: List of alpha values for perturbation in the first direction.
        betas: List of beta values for perturbation in the second direction.
    Returns:
        loss_landscape: A 2D array representing the loss landscape.
    """

    loss_landscape = np.zeros((num_points, num_points))
    orig_state = copy.deepcopy(model.state_dict())

    for i, alpha in enumerate(alphas):
        for j, beta in enumerate(betas):
            perturbed_model1 = copy.deepcopy(model)
            perturbed_model1 = get_params(model, perturbed_model1, top_eigvecs[0], alpha)
            perturbed_model2 = copy.deepcopy(perturbed_model1)
            perturbed_model2 = get_params(perturbed_model1, perturbed_model2, top_eigvecs[1], beta)
            
            outputs = perturbed_model2(inputs)
            loss_val = criterion(outputs, targets)
            loss_landscape[i, j] = loss_val.item()

    model.load_state_dict(orig_state)
    return loss_landscape


def get_2d_loss_landscape(model,
                          top_eigvecs,
                          inputs,
                          targets,
                          criterion,
                          num_points,
                          alphas):
    """
    Generate a 2D loss landscape by perturbing the model parameters in one direction.
    Args:
        model: The original model.
        top_eigvecs: The top eigenvectors used for perturbation.
        inputs: Input data for the model.
        targets: Target labels for the input data.
        criterion: Loss function to compute the loss.
        num_points: Number of points in the direction for the grid.
        alphas: List of alpha values for perturbation.
    Returns:
        loss_landscape: A 1D array representing the loss landscape.
    """

    loss_landscape = np.zeros(num_points)
    orig_state = copy.deepcopy(model.state_dict())

    for i, alpha in enumerate(alphas):
        perturbed_model1 = copy.deepcopy(model)
        perturbed_model1 = get_params(model, perturbed_model1, top_eigvecs[0], alpha)
        
        outputs = perturbed_model1(inputs)
        loss_val = criterion(outputs, targets)
        loss_landscape[i] = loss_val.item()

    model.load_state_dict(orig_state)
    return loss_landscape


def gaussian(x: np.ndarray,
             x0: float,
             sigma_squared: float) -> np.ndarray:
    """
    Compute the Gaussian function for a given point x0 and a set of points x.
    Args:
        x: Array of points where the Gaussian is evaluated.
        x0: The center of the Gaussian.
        sigma_squared: The variance of the Gaussian.
    Returns:
        A numpy array containing the Gaussian values at each point in x.
    """
    return np.exp(-(x0 - x)**2 /
                  (2.0 * sigma_squared)) / np.sqrt(2 * np.pi * sigma_squared)


def density_generate(eigenvalues: np.ndarray,
                     weights: np.ndarray,
                     num_bins: int = 10000,
                     sigma_squared: float = 1e-5,
                     overhead: float = 0.01) -> tuple:
    """
    Generate a density estimate from eigenvalues and weights using Gaussian kernel density estimation.
    Args:
        eigenvalues: A 2D numpy array of eigenvalues, shape (num_runs, num_eigenvalues).
        weights: A 2D numpy array of weights corresponding to the eigenvalues, shape (num_runs, num_eigenvalues).
        num_bins: Number of bins for the histogram.
        sigma_squared: Variance for the Gaussian kernel.
        overhead: A small value added to the maximum and minimum eigenvalues to avoid numerical issues.
    Returns:
        density: A 1D numpy array representing the estimated density.
        grids: A 1D numpy array of grid points where the density is evaluated.
    """

    eigenvalues = np.array(eigenvalues)
    weights = np.array(weights)

    lambda_max = np.mean(np.max(eigenvalues, axis=1), axis=0) + overhead
    lambda_min = np.mean(np.min(eigenvalues, axis=1), axis=0) - overhead

    grids = np.linspace(lambda_min, lambda_max, num=num_bins)
    sigma = sigma_squared * max(1, (lambda_max - lambda_min))

    num_runs = eigenvalues.shape[0]
    density_output = np.zeros((num_runs, num_bins))

    for i in range(num_runs):
        for j in range(num_bins):
            x = grids[j]
            tmp_result = gaussian(eigenvalues[i, :], x, sigma)
            density_output[i, j] = np.sum(tmp_result * weights[i, :])
    density = np.mean(density_output, axis=0)
    normalization = np.sum(density) * (grids[1] - grids[0])
    density = density / normalization
    return density, grids
