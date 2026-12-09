import torch
import torch.nn.functional as F
import torch.nn as nn
from torch import autograd
from torch.autograd import Variable, Function
import copy
import numpy as np


weight_storage = {}
b_storage = {}


class LinearFunction(Function):

    @staticmethod
    def forward(ctx, input, weight, bias=None):
        ctx.save_for_backward(input, weight, bias)
        output = input.matmul(weight.t())
        if bias is not None:
            output += bias.unsqueeze(0).expand_as(output)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        input, weight, bias = ctx.saved_tensors
        grad_input = grad_weight = grad_bias = None
        if ctx.needs_input_grad[0]:
            grad_input = grad_output.matmul(weight)
        if ctx.needs_input_grad[1]:
            grad_weight = grad_output.t().matmul(input)
        if bias is not None and ctx.needs_input_grad[2]:
            grad_bias = grad_output.sum(0).squeeze(0)
        return grad_input, grad_weight, grad_bias


class LinearFAFunction(Function):

    @staticmethod
    def forward(ctx, input, weight, weight_fa, bias=None):
        ctx.save_for_backward(input, weight, weight_fa, bias)
        output = input.matmul(weight.t())
        if bias is not None:
            output += bias.unsqueeze(0).expand_as(output)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        input, weight, weight_fa, bias = ctx.saved_tensors
        grad_input = grad_weight = grad_weight_fa = grad_bias = None

        if ctx.needs_input_grad[0]:
            grad_input = grad_output.matmul(weight_fa.to(grad_output.device))
        if ctx.needs_input_grad[1]:
            grad_weight = grad_output.t().matmul(input)
        if bias is not None and ctx.needs_input_grad[3]:
            grad_bias = grad_output.sum(0).squeeze(0)
        return grad_input, grad_weight, grad_weight_fa, grad_bias
    
class LinearDFAFunction(Function):

    @staticmethod
    def forward(ctx, input, weight, weight_fa, bias=None, error_signal=None):
        ctx.save_for_backward(input, weight, weight_fa, bias, error_signal)
        output = input.matmul(weight.t())
        if bias is not None:
            output += bias.unsqueeze(0).expand_as(output)
        return output
    
    @staticmethod
    def backward(ctx, grad_output):
        input, weight, weight_fa, bias, error_signal = ctx.saved_tensors
        grad_input = grad_weight = grad_weight_fa = grad_bias = None

        if ctx.needs_input_grad[0]:
            grad_input = error_signal.matmul(weight_fa.to(error_signal.device))
        if ctx.needs_input_grad[1]:
            grad_weight = error_signal.t().matmul(input)
        if bias is not None and ctx.needs_input_grad[3]:
            grad_bias = error_signal.sum(0).squeeze(0)
        return grad_input, grad_weight, grad_weight_fa, grad_bias, None


class LinearSSFunction(Function):
    @staticmethod
    def forward(ctx, input, weight, bias=None):
        sign_feedback = torch.sign(weight).detach()
        ctx.save_for_backward(input, weight, sign_feedback, bias)
        output = input.matmul(weight.t())
        if bias is not None:
            output += bias.unsqueeze(0).expand_as(output)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        input, weight, sign_feedback, bias = ctx.saved_tensors
        grad_input = grad_weight = grad_bias = None

        if ctx.needs_input_grad[0]:
            grad_input = grad_output.matmul(sign_feedback.to(grad_output.device))

        if ctx.needs_input_grad[1]:
            grad_weight = grad_output.t().matmul(input)

        if bias is not None and ctx.needs_input_grad[2]:
            grad_bias = grad_output.sum(0).squeeze(0)
        return grad_input, grad_weight, grad_bias


class Linear(nn.Module):
    def __init__(self, input_features, output_features, bias, mode, layer, w_seed=-1, b_seed=-1, num_classes=10):
        super(Linear, self).__init__()
        self.input_features = input_features
        self.output_features = output_features
        self.mode = mode

        if layer not in weight_storage.keys():
            weight_storage[layer] = {}
        if layer not in b_storage.keys() and mode == "FA":
            b_storage[layer] = {}

        # Initialize weight (He Initialization)
        if w_seed == -1:
            initial_weight = np.random.normal(0.0, np.sqrt(2 / input_features), (output_features, input_features))
        else:
            if w_seed in weight_storage[layer].keys():
                initial_weight = copy.deepcopy(weight_storage[layer][w_seed])
            else:
                initial_weight = np.random.normal(0.0, np.sqrt(2 / input_features), (output_features, input_features))
                weight_storage[layer][w_seed] = copy.deepcopy(initial_weight)
        self.weight = nn.Parameter(torch.Tensor(initial_weight))

        # Initialize bias
        if bias:
            self.bias = nn.Parameter(torch.Tensor(output_features))
            torch.nn.init.constant_(self.bias, 0.0)
        else:
            self.register_parameter('bias', None)

        # Initialize B matrix if needed
        match self.mode:
            case "BP":
                pass
            case "SS":
                pass
            case "FA":
                if b_seed == -1:
                    initial_weight_fa = np.random.normal(0.0, np.sqrt(2 / input_features), (output_features, input_features))
                else:
                    if b_seed in b_storage[layer].keys():
                        initial_weight_fa = copy.deepcopy(b_storage[layer][b_seed])
                    else:
                        initial_weight_fa = np.random.normal(0.0, np.sqrt(2 / input_features), (output_features, input_features))
                        b_storage[layer][b_seed] = copy.deepcopy(initial_weight_fa)

                self.weight_fa = nn.Parameter(torch.Tensor(initial_weight_fa), requires_grad=False)
            case "DFA":
                assert num_classes is not None, \
                    "num_classes must be specified for DFA mode"
                dim_in = num_classes
                
                if b_seed == -1:
                    initial_weight_fa = np.random.normal(0.0, np.sqrt(2 / dim_in), (output_features, dim_in))
                else:
                    if b_seed in b_storage[layer].keys():
                        initial_weight_fa = copy.deepcopy(b_storage[layer][b_seed])
                    else:
                        initial_weight_fa = np.random.normal(0.0, np.sqrt(2 / dim_in), (output_features, dim_in))
                        b_storage[layer][b_seed] = copy.deepcopy(initial_weight_fa)
                self.weight_fa = nn.Parameter(torch.Tensor(initial_weight_fa), requires_grad=False)


    def forward(self, input, error_signal=None):
        match self.mode:
            case "BP":
                return LinearFunction.apply(input, self.weight, self.bias)
            case "FA":
                return LinearFAFunction.apply(input, self.weight, self.weight_fa, self.bias)
            case "DFA":
                if error_signal is None:
                    raise ValueError("error_signal must be provided for DFA mode")
                return LinearDFAFunction.apply(input, self.weight, self.weight_fa, self.bias, error_signal)
            case "SS":
                return LinearSSFunction.apply(input, self.weight, self.bias)


#%% Custom Conv2d Layer
class Conv2dFunction(Function):
    
    @staticmethod
    def forward(ctx, input, weight, stride, padding, dilation, groups, bias=None):
        ctx.save_for_backward(input, weight, bias)
        ctx.stride, ctx.padding, ctx.dilation, ctx.groups = stride, padding, dilation, groups
        output = F.conv2d(input, weight, bias, stride, padding, dilation, groups)
        if bias is not None:
            output += bias.view(1, -1, 1, 1).expand_as(output)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        input, weight, bias = ctx.saved_tensors
        stride, padding, dilation, groups = ctx.stride, ctx.padding, ctx.dilation, ctx.groups
        grad_input = grad_weight = grad_bias = None
        
        if ctx.needs_input_grad[0]:
            grad_input = F.conv_transpose2d(grad_output, weight, None, stride, padding, 0, groups, dilation)
        if ctx.needs_input_grad[1]:
            grad_weight = torch.nn.grad.conv2d_weight(
                input, weight.shape, grad_output, stride, padding, dilation, groups
            )
        if bias is not None and ctx.needs_input_grad[2]:
            grad_bias = grad_output.sum((0, 2, 3))
        
        return grad_input, grad_weight, grad_bias, None, None, None, None, None

class Conv2dFAFunction(Function):
    
    @staticmethod
    def forward(ctx, input, weight, weight_fa, stride, padding, dilation, groups, bias=None):
        ctx.save_for_backward(input, weight, weight_fa, bias)
        ctx.stride, ctx.padding, ctx.dilation, ctx.groups = stride, padding, dilation, groups
        output = F.conv2d(input, weight, bias, stride, padding, dilation, groups)
        if bias is not None:
            output += bias.view(1, -1, 1, 1).expand_as(output)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        input, weight, weight_fa, bias = ctx.saved_tensors
        stride, padding, dilation, groups = ctx.stride, ctx.padding, ctx.dilation, ctx.groups
        grad_input = grad_weight = grad_weight_fa = grad_bias = None

        if ctx.needs_input_grad[0]:
            grad_input = F.conv_transpose2d(grad_output, weight_fa, None, stride, padding, 0, groups, dilation)
        if ctx.needs_input_grad[1]:
            grad_weight = torch.nn.grad.conv2d_weight(
                input, weight.shape, grad_output, stride, padding, dilation, groups
            )
        if bias is not None and ctx.needs_input_grad[2]:
            grad_bias = grad_output.sum((0, 2, 3))

        return grad_input, grad_weight, grad_weight_fa, grad_bias, None, None, None, None, None

class Conv2dDFAFunction(Function):

    @staticmethod
    def forward(ctx, input, weight, weight_fa, stride, padding, dilation, groups, bias=None, error_signal=None):
        ctx.save_for_backward(input, weight, weight_fa, bias, error_signal)
        ctx.stride, ctx.padding, ctx.dilation, ctx.groups = stride, padding, dilation, groups
        output = F.conv2d(input, weight, bias, stride, padding, dilation, groups)
        if bias is not None:
            output += bias.view(1, -1, 1, 1).expand_as(output)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        input, weight, weight_fa, bias, error_signal = ctx.saved_tensors
        stride, padding, dilation, groups = ctx.stride, ctx.padding, ctx.dilation, ctx.groups
        grad_input = grad_weight = grad_weight_fa = grad_bias = None

        if ctx.needs_input_grad[0]:
            grad_input = F.conv_transpose2d(error_signal, weight_fa, None, stride, padding, 0, groups, dilation)
        if ctx.needs_input_grad[1]:
            grad_weight = torch.nn.grad.conv2d_weight(
                input, weight.shape, error_signal, stride, padding, dilation, groups
            )
        if bias is not None and ctx.needs_input_grad[2]:
            grad_bias = error_signal.sum((0, 2, 3))

        return grad_input, grad_weight, grad_weight_fa, grad_bias, None, None, None, None, None

class Conv2dSSFunction(Function):
    @staticmethod
    def forward(ctx, input, weight, stride, padding, dilation, groups, bias=None):
        sign_feedback = torch.sign(weight).detach()
        ctx.save_for_backward(input, weight, sign_feedback, bias)
        ctx.stride, ctx.padding, ctx.dilation, ctx.groups = stride, padding, dilation, groups
        output = F.conv2d(input, weight, bias, stride, padding, dilation, groups)
        if bias is not None:
            output += bias.view(1, -1, 1, 1).expand_as(output)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        input, weight, sign_feedback, bias = ctx.saved_tensors
        stride, padding, dilation, groups = ctx.stride, ctx.padding, ctx.dilation, ctx.groups
        grad_input = grad_weight = grad_bias = None

        if ctx.needs_input_grad[0]:
            grad_input = F.conv_transpose2d(grad_output, sign_feedback.to(grad_output.device), None, stride, padding, 0, groups, dilation)
        if ctx.needs_input_grad[1]:
            grad_weight = torch.nn.grad.conv2d_weight(
                input, weight.shape, grad_output, stride, padding, dilation, groups
            )
        if bias is not None and ctx.needs_input_grad[2]:
            grad_bias = grad_output.sum((0, 2, 3))

        return grad_input, grad_weight, grad_bias, None, None, None, None


class Conv2d(nn.Module):
    def __init__(self, input_features, output_features, bias, mode, kernel_size, 
                 layer, w_seed=-1, b_seed=-1,
                 stride=1, padding=0, dilation=1, groups=1,
                 num_classes=10):
        super().__init__()
        self.input_features = input_features
        self.output_features = output_features
        self.stride, self.padding = stride, padding
        self.dilation, self.groups = dilation, groups
        self.mode = mode

        kernel_size = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
        
        # Initialize weight (He Initialization)
        if w_seed == -1:
            initial_weight = np.random.normal(0.0, np.sqrt(2 / (input_features // groups * kernel_size[0] * kernel_size[1])), 
                                              (output_features, input_features // groups, *kernel_size))
        else:
            if w_seed in weight_storage[layer].keys():
                initial_weight = copy.deepcopy(weight_storage[layer][w_seed])
            else:
                initial_weight = np.random.normal(0.0, np.sqrt(2 / (input_features // groups * kernel_size[0] * kernel_size[1])), 
                                                  (output_features, input_features // groups, *kernel_size))
                weight_storage[layer][w_seed] = copy.deepcopy(initial_weight)
        self.weight = nn.Parameter(torch.Tensor(initial_weight))

        # Initialize bias
        if bias:
            self.bias = nn.Parameter(torch.zeros(output_features))
            torch.nn.init.constant_(self.bias, 0.0)
        else:
            self.register_parameter('bias', None)

        # Initialize B matrix if needed
        match self.mode:
            case "BP":
                pass
            case "SS":
                pass
            case "FA":
                if b_seed == -1:
                    initial_weight_fa = np.random.normal(0.0, np.sqrt(2 / (input_features // groups * kernel_size[0] * kernel_size[1])), 
                                                          (output_features, input_features // groups, *kernel_size))
                else:
                    if b_seed in b_storage[layer].keys():
                        initial_weight_fa = copy.deepcopy(b_storage[layer][b_seed])
                    else:
                        initial_weight_fa = np.random.normal(0.0, np.sqrt(2 / (input_features // groups * kernel_size[0] * kernel_size[1])), 
                                                              (output_features, input_features // groups, *kernel_size))
                        b_storage[layer][b_seed] = copy.deepcopy(initial_weight_fa)
                
                self.weight_fa = nn.Parameter(torch.Tensor(initial_weight_fa), requires_grad=False)
            case "DFA":
                assert num_classes is not None, \
                    "num_classes must be specified for DFA mode"
                dim_in = num_classes
                
                if b_seed == -1:
                    initial_weight_fa = np.random.normal(0.0, np.sqrt(2 / (dim_in * kernel_size[0] * kernel_size[1])), 
                                                          (output_features, dim_in, *kernel_size))
                else:
                    if b_seed in b_storage[layer].keys():
                        initial_weight_fa = copy.deepcopy(b_storage[layer][b_seed])
                    else:
                        initial_weight_fa = np.random.normal(0.0, np.sqrt(2 / (dim_in * kernel_size[0] * kernel_size[1])), 
                                                              (output_features, dim_in, *kernel_size))
                        b_storage[layer][b_seed] = copy.deepcopy(initial_weight_fa)
                self.weight_fa = nn.Parameter(torch.Tensor(initial_weight_fa), requires_grad=False)


    def forward(self, x, error_signal=None):
        match self.mode:
            case "BP":
                return Conv2dFunction.apply(
                    x, self.weight,
                    self.stride, self.padding, self.dilation, self.groups,
                    self.bias
                )
            case "FA":
                return Conv2dFAFunction.apply(
                    x, self.weight, self.weight_fa,
                    self.stride, self.padding, self.dilation, self.groups,
                    self.bias
                )
            case "DFA":
                if error_signal is None:
                    raise ValueError("error_signal must be provided for DFA mode")
                return Conv2dDFAFunction.apply(
                    x, self.weight, self.weight_fa,
                    self.stride, self.padding, self.dilation, self.groups,
                    self.bias, error_signal
                )
            case "SS":
                return Conv2dSSFunction.apply(
                    x, self.weight,
                    self.stride, self.padding, self.dilation, self.groups,
                    self.bias
                )