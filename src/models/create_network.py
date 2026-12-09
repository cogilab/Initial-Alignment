import torch
from .networks import LinearNetwork, LeNet, AlexNet
import copy

def create_network(config):
    """
    Function to create a network model.
    
    This function initializes and returns a network model object.
    It can be customized to include specific layers, activation functions,
    and other parameters as needed for the application.
    
    Returns:
        model (object): An instance of the network model.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model_type = config["model"]["model_type"]
    structure = config["model"]["structure"]
    num_net = config["experiment"]["num_net"]
    init_angles = config["experiment"]["init_angles"]

    if model_type == "Linear":
        model_bp = [LinearNetwork(in_features=structure[0],
                                num_layers=len(structure)-1,
                                num_hidden_list = structure[1:],
                                mode='BP').to(device) for _ in range(num_net)]
        model_fa = [LinearNetwork(in_features=structure[0],
                                num_layers=len(structure)-1,
                                num_hidden_list = structure[1:],
                                mode='FA').to(device) for _ in range(num_net)]
        model_ifa = [copy.deepcopy(model_fa) for _ in range(len(init_angles))]
        model_dfa = [LinearNetwork(in_features=structure[0],
                                num_layers=len(structure)-1,
                                num_hidden_list = structure[1:],
                                mode='DFA').to(device) for _ in range(num_net)]
        model_ss = [LinearNetwork(in_features=structure[0],
                                num_layers=len(structure)-1,
                                num_hidden_list = structure[1:],
                                mode='SS').to(device) for _ in range(num_net)]

    elif model_type == "LeNet":
        model_bp = [LeNet(mode='BP').to(device) for _ in range(num_net)]
        model_fa = [LeNet(mode='FA').to(device) for _ in range(num_net)]
        model_ifa = [copy.deepcopy(model_fa) for _ in range(len(init_angles))]
        model_dfa = [LeNet(mode='DFA').to(device) for _ in range(num_net)]
        model_ss = [LeNet(mode='SS').to(device) for _ in range(num_net)]

    elif model_type == "AlexNet":
        model_bp = [AlexNet(mode='BP').to(device) for _ in range(num_net)]
        model_fa = [AlexNet(mode='FA').to(device) for _ in range(num_net)]
        model_ifa = [copy.deepcopy(model_fa) for _ in range(len(init_angles))]
        model_dfa = [AlexNet(mode='DFA').to(device) for _ in range(num_net)]
        model_ss = [AlexNet(mode='SS').to(device) for _ in range(num_net)]
    
    return model_bp, model_fa, model_ifa, model_dfa, model_ss