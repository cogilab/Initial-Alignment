import numpy as np
import torch
import copy
from sklearn.decomposition import PCA

from test import test


def get_flat_params(model: torch.nn.Module) -> np.ndarray:
    """
    Get the flattened parameters of the model as a numpy array.
    Args:
        model: The model whose parameters are to be flattened.
    Returns:
        flat_params: A numpy array containing the flattened parameters of the model.
    """

    return np.concatenate([p.detach().cpu().view(-1).numpy() for p in model.parameters()])


def set_flat_params(model: torch.nn.Module,
                    flat_params: np.ndarray) -> None:
    """
    Set the model parameters from a flattened numpy array.
    Args:
        model: The model whose parameters are to be set.
        flat_params: A numpy array containing the flattened parameters to set.
    """

    flat_params = torch.from_numpy(flat_params).float()
    pointer = 0
    for p in model.parameters():
        numel = p.numel()
        p.data.copy_(flat_params[pointer:pointer+numel].view_as(p))
        pointer += numel


def project_trajectory(model_hist: list) -> tuple:
    """
    Project the trajectory of model parameters onto the first two principal components.
    Args:
        model_hist: A list of models representing the trajectory of training.
    Returns:
        proj: A 2D array containing the projections of the model parameters onto the first two principal components.
        info: A list containing information about the principal components.
        last_model: The last model in the trajectory.
    """

    theta_list = []
    for i in range(len(model_hist)):
        model = model_hist[i]
        theta_list.append(get_flat_params(model))

    theta_list = np.stack(theta_list)           # shape: (n_epochs, n_params)
    theta_n    = theta_list[-1]          

    diffs = theta_list - theta_n                # (n_epochs, n_params)
    pca   = PCA(n_components=2)
    pca.fit(diffs)
    d1, d2 = pca.components_
    w1, w2 = pca.explained_variance_ratio_      

    info = [
        {'direction': d1, 'weight': w1},
        {'direction': d2, 'weight': w2},
    ]

    proj = diffs.dot(np.vstack([d1, d2]).T)     # (n_epochs, 2)

    return proj, info, model_hist[-1]


def plot_loss_landscape(proj: np.ndarray,
                        info: list,
                        last_model: torch.nn.Module,
                        dataloader: torch.utils.data.DataLoader,
                        criterion: torch.nn.Module,
                        n_points: int = 31,
                        k: float = 0.3):
    """
    Generate a loss landscape by evaluating the model on a grid of points in the parameter space.
    Args:
        proj: The projected model parameters onto the first two principal components.
        info: Information about the principal components.
        last_model: The last model in the trajectory.
        dataloader: DataLoader for the dataset to evaluate the model.
        criterion: Loss function to compute the loss.
        n_points: Number of points in each direction for the grid.
        k: Scaling factor for padding the grid.
    Returns:
        loss_surface: A 2D array representing the loss landscape.
        alphas: The alpha values for the grid.
        betas: The beta values for the grid.
    """

    xmin, xmax = proj[:, 0].min(), proj[:, 0].max()
    ymin, ymax = proj[:, 1].min(), proj[:, 1].max()

    Lx = xmax - xmin
    Ly = ymax - ymin
    side = max(Lx, Ly) * (1 + k)

    dx = (side - Lx) / 2.0
    dy = (side - Ly) / 2.0

    xmin_, xmax_ = int(xmin - dx), int(xmax + dx)
    ymin_, ymax_ = int(ymin - dy), int(ymax + dy)

    alphas = np.linspace(xmin_, xmax_, n_points)
    betas  = np.linspace(ymin_, ymax_, n_points)

    loss_surface = np.zeros((n_points, n_points))

    base_params = get_flat_params(last_model)
    d1 = info[0]['direction']
    d2 = info[1]['direction']

    model = copy.deepcopy(last_model)
    model.eval()
    with torch.no_grad():
        for i, a in enumerate(alphas):
            for j, b in enumerate(betas):
                # θ = θ_n + a d1 + b d2
                new_params = base_params + a * d1 + b * d2
                set_flat_params(model, new_params)
                train_loss, train_acc = test(model, dataloader, criterion)
                loss_surface[j, i] = train_loss.item()

    set_flat_params(model, base_params)
    return loss_surface, alphas, betas
