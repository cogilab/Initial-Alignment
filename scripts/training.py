import sys
sys.path.append('./')

import pickle
import os
import copy
import torch

from src.models.create_network import create_network
from src.models.initial_alignment import initialize_angles
from src.training.train import train, validation
from src.utils.config_loader import load_config
from src.data.load_dataset import load_dataset

config = load_config('scripts/configs/configs.toml')
dataset_path = config["path"]["dataset"]
results_path = os.path.join(config["path"]["results"], "training")
os.makedirs(results_path, exist_ok=True)

# Load dataset
dataset_name = config["training"]["dataset"]
train_loader, test_loader = load_dataset(dataset_name)


# Initialize the model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model_bp, model_fa, model_ifa, model_dfa, model_ss = create_network(config)

num_net = config["experiment"]["num_net"]
init_angles = config["experiment"]["init_angles"]

lr = config["training"]["learning_rate"]
epochs = config["training"]["epochs"]


# Initial alignment between forward and backward weights
init_angles = [0, 90]
model_ifa = initialize_angles(model_ifa, init_angles, num_net)


# Optimizers
optimizer_bp = [torch.optim.Adam(model_bp[net_idx].parameters(), lr=lr, weight_decay=1e-4)
                for net_idx in range(num_net)]
optimizer_ifa = [[torch.optim.Adam(model_ifa[angle_idx][net_idx].parameters(), lr=lr, weight_decay=1e-4)
                for net_idx in range(num_net)]
                for angle_idx in range(len(init_angles))]
optimizer_dfa = [torch.optim.Adam(model_dfa[net_idx].parameters(), lr=lr, weight_decay=1e-4)
                for net_idx in range(num_net)]
optimizer_ss = [torch.optim.Adam(model_ss[net_idx].parameters(), lr=lr, weight_decay=1e-4)
                for net_idx in range(num_net)]

loss_cross_entropy = torch.nn.CrossEntropyLoss()


# Training and validation
info_template = {"train_loss" : [], "train_acc" : [],
                 "val_loss" : [], "val_acc" : []}

info_bp = [copy.deepcopy(info_template) for _ in range(num_net)]
info_ifa = [[copy.deepcopy(info_template) for _ in range(num_net)] for _ in range(len(init_angles))]
info_dfa = [copy.deepcopy(info_template) for _ in range(num_net)]
info_ss = [copy.deepcopy(info_template) for _ in range(num_net)]

# BP training loop
results_path_bp = os.path.join(results_path, "bp")
os.makedirs(results_path_bp, exist_ok=True)

for net_idx in range(num_net):
    print(f"Training network {net_idx+1}/{num_net} with BP")

    best_acc = 0

    for epoch in range(epochs+1):
        if epoch == 0:
            train_loss, train_acc = validation(model_bp[net_idx],
                                               train_loader,
                                               loss_cross_entropy)
        else:
            train_loss, train_acc = train(model_bp[net_idx],
                                          train_loader,
                                          optimizer_bp[net_idx],
                                          loss_cross_entropy)
            
        val_loss, val_acc = validation(model_bp[net_idx],
                                       test_loader,
                                       loss_cross_entropy)

        info_bp[net_idx]["train_loss"].append(train_loss)
        info_bp[net_idx]["train_acc"].append(train_acc)
        info_bp[net_idx]["val_loss"].append(val_loss)
        info_bp[net_idx]["val_acc"].append(val_acc)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model_bp[net_idx].state_dict(),
                       os.path.join(results_path_bp, f"{net_idx}_best_net.pth"))
            
        torch.save(model_bp[net_idx].state_dict(),
                   os.path.join(results_path_bp, f"{net_idx}_{epoch}.pth"))

        print(f"Epoch {epoch}/{epochs} - "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

bp_train_loss, bp_train_acc = train_loss, train_acc
bp_test_loss, bp_test_acc = val_loss, val_acc
    
# IFA training loop
results_path_ifa = os.path.join(results_path, "ifa")
os.makedirs(results_path_ifa, exist_ok=True)

for angle_idx, angle in enumerate(init_angles):
    for net_idx in range(num_net):
        print(f"Training network {net_idx+1}/{num_net} with initial angle {angle} degrees")

        best_acc = 0

        for epoch in range(epochs+1):
            if epoch == 0:
                train_loss, train_acc = validation(model_ifa[angle_idx][net_idx],
                                                   train_loader,
                                                   loss_cross_entropy)
            else:
                train_loss, train_acc = train(model_ifa[angle_idx][net_idx],
                                              train_loader,
                                              optimizer_ifa[angle_idx][net_idx],
                                              loss_cross_entropy)
                
            val_loss, val_acc = validation(model_ifa[angle_idx][net_idx],
                                           test_loader,
                                           loss_cross_entropy)

            info_ifa[angle_idx][net_idx]["train_loss"].append(train_loss)
            info_ifa[angle_idx][net_idx]["train_acc"].append(train_acc)
            info_ifa[angle_idx][net_idx]["val_loss"].append(val_loss)
            info_ifa[angle_idx][net_idx]["val_acc"].append(val_acc)

            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(model_ifa[angle_idx][net_idx].state_dict(),
                           os.path.join(results_path_ifa, f"{init_angles[angle_idx]}_{net_idx}_best_net.pth"))

            if angle_idx == 0 or angle_idx == len(init_angles) - 1:
                torch.save(model_ifa[angle_idx][net_idx].state_dict(),
                           os.path.join(results_path_ifa, f"{init_angles[angle_idx]}_{net_idx}_{epoch}.pth"))

            print(f"Epoch {epoch}/{epochs} - "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
        torch.save(model_ifa[angle_idx][net_idx].state_dict(),
                   os.path.join(results_path_ifa, f"{init_angles[angle_idx]}_{net_idx}_{epoch}.pth"))
    
    if angle == 0:
        ifa_train_loss, ifa_train_acc = train_loss, train_acc
        ifa_test_loss, ifa_test_acc = val_loss, val_acc
    if angle == 90:
        fa_train_loss, fa_train_acc = train_loss, train_acc
        fa_test_loss, fa_test_acc = val_loss, val_acc

# DFA training loop
result_path_dfa = os.path.join(results_path, "dfa")
os.makedirs(result_path_dfa, exist_ok=True)

for net_idx in range(num_net):
    print(f"Training network {net_idx+1}/{num_net} with DFA")

    best_acc = 0

    for epoch in range(epochs+1):
        if epoch == 0:
            train_loss, train_acc = validation(model_bp[net_idx],
                                               train_loader,
                                               loss_cross_entropy)
        else:
            train_loss, train_acc = train(model_bp[net_idx],
                                          train_loader,
                                          optimizer_bp[net_idx],
                                          loss_cross_entropy)
            
        val_loss, val_acc = validation(model_bp[net_idx],
                                       test_loader,
                                       loss_cross_entropy)

        info_dfa[net_idx]["train_loss"].append(train_loss)
        info_dfa[net_idx]["train_acc"].append(train_acc)
        info_dfa[net_idx]["val_loss"].append(val_loss)
        info_dfa[net_idx]["val_acc"].append(val_acc)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model_bp[net_idx].state_dict(),
                       os.path.join(result_path_dfa, f"{net_idx}_best_net.pth"))
            
        torch.save(model_bp[net_idx].state_dict(),
                   os.path.join(result_path_dfa, f"{net_idx}_{epoch}.pth"))

        print(f"Epoch {epoch}/{epochs} - "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
dfa_train_loss, dfa_train_acc = train_loss, train_acc
dfa_test_loss, dfa_test_acc = val_loss, val_acc


# Sign-Symmetry training loop
result_ss_path = os.path.join(results_path, "ss")
os.makedirs(result_ss_path, exist_ok=True)

for net_idx in range(num_net):
    print(f"Training network {net_idx+1}/{num_net} with Sign-Symmetry")

    best_acc = 0

    for epoch in range(epochs+1):
        if epoch == 0:
            train_loss, train_acc = validation(model_ss[net_idx],
                                               train_loader,
                                               loss_cross_entropy)
        else:
            train_loss, train_acc = train(model_ss[net_idx],
                                          train_loader,
                                          optimizer_ss[net_idx],
                                          loss_cross_entropy)
            
        val_loss, val_acc = validation(model_ss[net_idx],
                                       test_loader,
                                       loss_cross_entropy)

        info_ss[net_idx]["train_loss"].append(train_loss)
        info_ss[net_idx]["train_acc"].append(train_acc)
        info_ss[net_idx]["val_loss"].append(val_loss)
        info_ss[net_idx]["val_acc"].append(val_acc)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model_ss[net_idx].state_dict(),
                       os.path.join(result_ss_path, f"{net_idx}_best_net.pth"))
            
        torch.save(model_ss[net_idx].state_dict(),
                   os.path.join(result_ss_path, f"{net_idx}_{epoch}.pth"))

        print(f"Epoch {epoch}/{epochs} - "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
ss_train_loss, ss_train_acc = train_loss, train_acc
ss_test_loss, ss_test_acc = val_loss, val_acc

# Print the final results
print("Training completed.\n"
      f"BP Train Loss: {bp_train_loss:.4f}, Train Acc: {bp_train_acc:.4f}, "
      f"Test Loss: {bp_test_loss:.4f}, Test Acc: {bp_test_acc:.4f}\n"
      f"FA Train Loss: {fa_train_loss:.4f}, Train Acc: {fa_train_acc:.4f}, "
      f"Test Loss: {fa_test_loss:.4f}, Test Acc: {fa_test_acc:.4f}\n"
      f"IFA Train Loss: {ifa_train_loss:.4f}, Train Acc: {ifa_train_acc:.4f}, "
      f"Test Loss: {ifa_test_loss:.4f}, Test Acc: {ifa_test_acc:.4f}\n"
      f"DFA Train Loss: {dfa_train_loss:.4f}, Train Acc: {dfa_train_acc:.4f}, "
      f"Test Loss: {dfa_test_loss:.4f}, Test Acc: {dfa_test_acc:.4f}\n"
      f"SS Train Loss: {ss_train_loss:.4f}, Train Acc: {ss_train_acc:.4f}, "
      f"Test Loss: {ss_test_loss:.4f}, Test Acc: {ss_test_acc:.4f}"
      )


# Save the training information
model_type = config["model"]["model_type"]
with open(os.path.join(results_path, f"{model_type}_info_bp.pkl"), 'wb') as f:
    pickle.dump(info_bp, f)

with open(os.path.join(results_path, f"{model_type}_info_ifa.pkl"), 'wb') as f:
    pickle.dump(info_ifa, f)

with open(os.path.join(results_path, f"{model_type}_info_dfa.pkl"), 'wb') as f:
    pickle.dump(info_dfa, f)

with open(os.path.join(results_path, f"{model_type}_info_ss.pkl"), 'wb') as f:
    pickle.dump(info_ss, f)