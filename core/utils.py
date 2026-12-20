
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
)


def data_format(DNA_Seq, DNA_Shape, device):
    """Format input data for model processing"""
    # Reshape DNA sequence to [batch_size, 4, seq_len]
    DNA_Seq_ = DNA_Seq.view(DNA_Seq.size(0), -1, 4).transpose(1, 2)

    # Reshape DNA shape features to [batch_size, 14, shape_len]
    DNA_Shape_ = DNA_Shape.transpose(1, 2)

    # Get sequence and shape feature lengths
    seq_len = DNA_Seq_.shape[-1]
    shape_len = DNA_Shape_.shape[-1]

    DNA_Shape_ = DNA_Shape_.to(device)
    # Add zero padding if shape feature length differs from sequence length
    if seq_len != shape_len:
        padding_size = seq_len - shape_len
        if padding_size > 0:
            # Create padding for the end
            zero_padding = torch.zeros(DNA_Shape.size(0), 14, padding_size).to(device)

            # Apply padding (append to end only)
            DNA_Shape_ = torch.cat([DNA_Shape_, zero_padding], dim=2)

    # Move data to specified device
    return DNA_Seq_.to(device), DNA_Shape_.to(device)


def Performance_Monitor(y_pred, y_true):
    """Monitor model performance"""
    acc, auc, ap = 0, 0, 0
    num_task = len(y_pred)
    j = 0

    for i in range(num_task):
        y_true_ = y_true.cpu().numpy()[:, i]
        y_pred_ = y_pred[i].cpu().detach().numpy()
        y_pred_binary = np.array([0 if instance < 0.5 else 1 for instance in y_pred_])

        # Compute accuracy.
        acc += np.mean(y_pred_binary == y_true_)

        # Compute the area under the ROC curve.
        try:
            auc += roc_auc_score(y_true_, y_pred_)
        except ValueError:
            pass

        # Calculate AP
        try:
            if sum(y_true_) > 0:  # Only calculate AP when positive examples exist
                ap += average_precision_score(y_true_, y_pred_)
                j += 1
        except ValueError:
            pass

    # Calculate and return averages
    return acc / num_task, auc / num_task, ap / (j + 0.001)


def cal_loss_weight(dataset, beta=0.99999):
    """Calculate loss weights"""
    # Get dataset labels
    label = torch.as_tensor(dataset.train_label, dtype=torch.float32)
    num_task = label.shape[1]

    if (label.sum(0) == 0).any():
        raise ValueError("Each training task needs a positive example")
    # Count samples for each class
    labels_dict = dict(zip(range(num_task), [torch.sum(label[:, i]) for i in range(num_task)]))
    keys = labels_dict.keys()
    class_weight = dict()

    # Calculate weight for each class
    for key in keys:
        effective_num = 1.0 - beta ** labels_dict[key]
        weights = (1.0 - beta) / effective_num
        class_weight[key] = weights

    # Normalize weights
    weights_sum = sum(class_weight.values())
    for key in keys:
        class_weight[key] = class_weight[key] / weights_sum * num_task

    return class_weight


def loss_function(y_pred, y_true, loss_weight=None, ohem=False, focal=False):
    """Calculate loss function"""
    num_task = y_true.shape[-1]
    num_examples = y_true.shape[0]
    k = 0.7  # Proportion of hard examples to keep in OHEM

    def binary_cross_entropy(x, y, focal=False):
        """Binary cross entropy loss"""
        alpha = 0.75  # Alpha parameter in Focal Loss
        gamma = 2  # Gamma parameter in Focal Loss

        x = x.clamp(1e-7, 1 - 1e-7)
        # Calculate pt and at
        pt = x * y + (1 - x) * (1 - y)
        at = alpha * y + (1 - alpha) * (1 - y)

        # Choose loss calculation method based on whether to use Focal Loss
        if focal:
            loss = -at * (1 - pt) ** gamma * (torch.log(x) * y + torch.log(1 - x) * (1 - y))
        else:
            loss = -(torch.log(x) * y + torch.log(1 - x) * (1 - y))
        return loss

    # Calculate loss for each sample
    loss_output = y_true.new_zeros(num_examples)
    for i in range(num_task):
        if loss_weight:
            out = loss_weight[i] * binary_cross_entropy(y_pred[i], y_true[:, i], focal)
            loss_output += out
        else:
            loss_output += binary_cross_entropy(y_pred[i], y_true[:, i], focal)

    # Online Hard Example Mining: keep only top k% samples with highest loss
    if ohem:
        val, idx = torch.topk(loss_output, max(1, int(k * num_examples)))
        loss_output[loss_output < val[-1]] = 0

    # Calculate total loss
    loss = torch.sum(loss_output)
    return loss


def get_activation_function(activation):
    """Get activation function"""
    activation_dict = {
        "elu": F.elu,
        "gelu": F.gelu,
        "hardshrink": F.hardshrink,
        "hardtanh": F.hardtanh,
        "leakyrelu": F.leaky_relu,
        "prelu": F.prelu,
        "relu": F.relu,
        "rrelu": F.rrelu,
        "tanh": F.tanh,
    }
    return activation_dict[activation]
