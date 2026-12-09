import torch
import numpy as np
from torch.autograd import Variable


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test(model: torch.nn.Module,
         test_loader: torch.utils.data.DataLoader,
         criterion: torch.nn.Module) -> tuple:
    """
    Evaluate the model on the test dataset.
    Args:
        model: The trained model to evaluate.
        test_loader: DataLoader for the test dataset.
        criterion: Loss function to compute the loss.
    Returns:
        epoch_loss: Average loss over the test dataset.
        epoch_acc: Average accuracy over the test dataset.
    """

    model.eval()
    running_loss = []
    running_acc = []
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
