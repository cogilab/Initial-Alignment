import torch
import numpy as np
from torch.autograd import Variable


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train(model: torch.nn.Module,
          train_loader: torch.utils.data.DataLoader,
          optimizer: torch.optim.Optimizer,
          criterion: torch.nn.Module,
          scheduler: torch.optim.lr_scheduler._LRScheduler = None,
          dfa=False,
          wm=False) -> tuple:
    """
    Train the model for one epoch.
    Args:
        model (torch.nn.Module): The model to train.
        train_loader (torch.utils.data.DataLoader): DataLoader for training data.
        optimizer (torch.optim.Optimizer): Optimizer for updating model parameters.
        criterion (torch.nn.Module): Loss function to compute the loss.
        scheduler (torch.optim.lr_scheduler._LRScheduler, optional): Learning rate scheduler.
    Returns:
        tuple: A tuple containing the average loss and accuracy for the epoch.
    """

    model.train()

    running_loss = []
    running_acc = []

    for i, (inputs, labels) in enumerate(train_loader):
        # layer = model.module.conv1
        # fwd_weight = layer.weight.data.clone().view(layer.weight.size(0), -1)
        # bwd_weight = layer.weight_backward.data.clone().view(layer.weight_backward.size(0), -1)
        # cos_theta = torch.nn.functional.cosine_similarity(fwd_weight, bwd_weight, dim=1)
        # fwd_weight_norm = torch.norm(fwd_weight, dim=1)
        # bwd_weight_norm = torch.norm(bwd_weight, dim=1)

        # print(f"Layer: {layer}, Cosine Similarity: {cos_theta.mean().item()}, "
        #       f"Fwd Norm: {fwd_weight_norm.mean().item()}, Bwd Norm: {bwd_weight_norm.mean().item()}")

        inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        optimizer.zero_grad()

        if dfa:
            outputs = model(inputs, targets=labels, loss_function=criterion)
        else:
            outputs = model(inputs)
        loss = criterion(outputs, labels)
        _, preds = torch.max(outputs.data, 1)

        loss.backward()
        optimizer.step()

        if wm:
            model.mirror(eta_B=1e-1, batch_size=128, lambda_WM=5e-1)

        running_loss.append(loss.item())
        running_acc.append((torch.sum(preds == labels.data)/len(preds)).item())

    epoch_loss = np.mean(running_loss)
    epoch_acc = np.mean(running_acc)

    if scheduler is not None:
        scheduler.step()
    return epoch_loss, epoch_acc


def validation(model: torch.nn.Module,
               test_loader: torch.utils.data.DataLoader,
               criterion: torch.nn.Module) -> tuple:
    """
    Validate the model on the validation set.
    Args:
        model (torch.nn.Module): The model to validate.
        test_loader (torch.utils.data.DataLoader): DataLoader for validation data.
        criterion (torch.nn.Module): Loss function to compute the loss.
    Returns:
        tuple: A tuple containing the average loss and accuracy for the validation set.
    """

    model.eval()

    running_loss = []
    running_acc = []

    with torch.no_grad():
        for i, data in enumerate(test_loader):
            inputs, labels = data
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            _, preds = torch.max(outputs.data, 1)
            running_loss.append(loss.item())
            running_acc.append((torch.sum(preds == labels.data) / len(preds)).item())

    epoch_loss = np.mean(running_loss)
    epoch_acc = np.mean(running_acc)
    
    return epoch_loss, epoch_acc
