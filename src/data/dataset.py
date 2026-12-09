from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
import numpy as np


class CorruptedCIFAR10(Dataset):
    """
    A PyTorch Dataset for the Corrupted CIFAR-10 dataset with specified corruptions and severity levels.
    """
    def __init__(self,
                 root: str,
                 corruption: str,
                 severity: int = 1,
                 transform: transforms.Compose = None):
        """
        Args:
            root (str): Root directory of the dataset.
            corruption (str): Type of corruption to apply (e.g., 'gaussian_noise', 'shot_noise').
            severity (int): Severity level of the corruption (1-5).
            transform (transforms.Compose, optional): Transformations to apply to the images.
        """
        self.image_file = os.path.join(root, f"{corruption}.npy")
        self.label_file = os.path.join(root, "labels.npy")
        
        if not os.path.exists(self.image_file):
            raise FileNotFoundError(f"{self.image_file} File not exist.")
        if not os.path.exists(self.label_file):
            raise FileNotFoundError(f"{self.label_file} File not exist.")
        
        all_data = np.load(self.image_file)
        all_labels = np.load(self.label_file).astype(np.int64)
        
        images_per_severity = 10000
        start_idx = (severity - 1) * images_per_severity
        end_idx = severity * images_per_severity
        
        self.data = all_data[start_idx:end_idx]
        self.labels = all_labels[start_idx:end_idx]
        
        self.transform = transform

    def __getitem__(self, index):
        image = self.data[index]  # numpy array (H, W, C)
        label = int(self.labels[index])
        
        image = Image.fromarray(image)
        if self.transform is not None:
            image = self.transform(image)
            
        return image, label

    def __len__(self):
        return len(self.labels)
    