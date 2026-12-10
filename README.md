## One-Time Initial Alignment Enables Resilient Learning without Weight Transport

40th Conference on Neural Information Processing Systems (NeurIPS 2026)  
Jeonghwan Cheon, Jaehyuk Bae, and Se-Bum Paik  
Department of Brain and Cognitive Sciences, Korea Advanced Institute of Science and Technology (KAIST)

### Associated article

This repository accompanies the manuscript *One-Time Initial Alignment Enables Resilient Learning without Weight Transport*. It contains the PyTorch implementation of initial feedback alignment (IFA) and code for image-classification experiments.

[OpenReview](https://openreview.net/forum?id=AvMF6ujTNu) | [NeurIPS Slides](https://neurips.cc/media/neurips-2026/Slides/154791.pdf) | [NeurIPS Poster](https://neurips.cc/media/PosterPDFs/NeurIPS%202026/154791.png)

#### Abstract

Backpropagation is the cornerstone of deep learning, but its reliance on repeated synchronization between forward and backward pathways makes it computationally expensive. Feedback alignment offers a promising alternative by approximating error gradients through fixed random feedback, thereby avoiding symmetric weight transport. However, this approach often struggles with poor learning performance and instability, especially in deep networks. Here, we investigate the practical effectiveness of aligning forward and feedback weights once at initialization while keeping feedback fixed throughout training. In large language model fine-tuning tasks, standard feedback alignment diverged, whereas feedback alignment with initial alignment enabled stable learning and performance comparable to backpropagation. Controlled network experiments further show that this simple initialization condition guides stable error minimization in the loss landscape, improving network trainability. Spectral analyses reveal that initial alignment promotes smoother gradient flow and convergence to flatter minima, resulting in better generalization and robustness. Together, our results suggest that one-time initial alignment provides a simple strategy for extending fixed-feedback learning to practical learning tasks without repeated forward-to-feedback weight transport.

#### Research highlights

- Aligns forward and feedback weights once at initialization and keeps feedback fixed throughout training.
- Stabilizes Qwen3 fine-tuning and achieves accuracy comparable to backpropagation on the evaluated tasks.
- Improves trainability in CIFAR-10 multilayer perceptrons at greater depths and with limited training data.
- Leads to flatter minima and improves robustness to common image corruptions in controlled experiments.

### Simulations and experiments

The basic training script compares backpropagation, two feedback initialization conditions, and sign-symmetry. A nominal setting of 0° initializes the feedback weights from the corresponding forward weights. A nominal setting of 90° retains the random feedback initialization.

The core implementation is in [`src/models/`](src/models/), with dataset loaders in [`src/data/`](src/data/), training and validation loops in [`src/training/`](src/training/), and analysis routines in [`src/evaluation/`](src/evaluation/). Plotting utilities are in [`custom/figure/`](custom/figure/).

#### Prerequisites

- Python 3.12 and Poetry 2
- PyTorch 2.6 and torchvision 0.21. The project configuration selects CUDA 11.8 wheels. The script uses CUDA when available and falls back to CPU.

From the repository root, install the dependencies.

```powershell
poetry install --no-root
```

**Run the MNIST example**

Replace the contents of [`scripts/configs/configs.toml`](scripts/configs/configs.toml) with the following settings for a single run of each condition and one training epoch.

```toml
[model]
model_type = "Linear"
structure = [784, 128, 10]

[training]
dataset = "MNIST"
batch_size = 128
learning_rate = 1e-4
epochs = 1

[experiment]
num_net = 1
init_angles = [0, 90]

[path]
dataset = "./dataset"
results = "./results"
figures = "./figures"
```

Run the experiment from the repository root.

```powershell
poetry run python scripts/training.py
```

Torchvision downloads MNIST into `dataset/` when needed. The script writes model checkpoints and loss and accuracy histories to `results/training/` with the paths above.

The current `dfa/` outputs come from a second run of the backpropagation model and optimizer. Use the `bp/`, `ifa/`, and `ss/` outputs for the baseline comparison.

The `EfficientNetB0` experiment in the original configuration requires the separate `scripts/training_biotorch.py` entry point and the project's modified BioTorch checkout.

### Citation

```bibtex
@misc{cheon2026onetime,
  title = {One-Time Initial Alignment Enables Resilient Learning without Weight Transport},
  author = {Cheon, Jeonghwan and Bae, Jaehyuk and Paik, Se-Bum},
  year = {2026},
  note = {NeurIPS 2026 manuscript}
}
```
