import csv
import math
from time import time

import pytorch_lightning as pl
import torch
import torch.autograd
import torch.nn.functional as F
from MLPProcess import MLPEncoder
from torch import nn
from torch.optim import Adam, lr_scheduler
from utils import Performance_Monitor, data_format, loss_function


class Attention(nn.Module):
    """Attention mechanism module for dynamic convolution kernel generation in ODConv1d"""

    def __init__(
        self,
        in_planes,
        out_planes,
        kernel_size,
        groups=1,
        reduction=0.0625,
        kernel_num=4,
        min_channel=16,
    ):
        super(Attention, self).__init__()
        attention_channel = max(int(in_planes * reduction), min_channel)
        self.kernel_size = kernel_size
        self.kernel_num = kernel_num
        self.temperature = 1.0

        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Conv1d(in_planes, attention_channel, 1, bias=False)
        self.bn = nn.BatchNorm1d(attention_channel)
        self.relu = nn.ReLU(inplace=True)

        self.channel_fc = nn.Conv1d(attention_channel, in_planes, 1, bias=True)
        self.func_channel = self.get_channel_attention

        if in_planes == groups and in_planes == out_planes:
            self.func_filter = self.skip
        else:
            self.filter_fc = nn.Conv1d(attention_channel, out_planes, 1, bias=True)
            self.func_filter = self.get_filter_attention

        if kernel_size == 1:
            self.func_spatial = self.skip
        else:
            self.spatial_fc = nn.Conv1d(attention_channel, kernel_size, 1, bias=True)
            self.func_spatial = self.get_spatial_attention

        if kernel_num == 1:
            self.func_kernel = self.skip
        else:
            self.kernel_fc = nn.Conv1d(attention_channel, kernel_num, 1, bias=True)
            self.func_kernel = self.get_kernel_attention

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            if isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def update_temperature(self, temperature):
        self.temperature = temperature

    @staticmethod
    def skip(_):
        return 1.0

    def get_channel_attention(self, x):
        channel_attention = torch.sigmoid(
            self.channel_fc(x).view(x.size(0), -1, 1) / self.temperature
        )
        return channel_attention

    def get_filter_attention(self, x):
        filter_attention = torch.sigmoid(
            self.filter_fc(x).view(x.size(0), -1, 1) / self.temperature
        )
        return filter_attention

    def get_spatial_attention(self, x):
        spatial_attention = self.spatial_fc(x).view(x.size(0), 1, 1, 1, self.kernel_size)
        spatial_attention = torch.sigmoid(spatial_attention / self.temperature)
        return spatial_attention

    def get_kernel_attention(self, x):
        kernel_attention = self.kernel_fc(x).view(x.size(0), -1, 1, 1, 1)
        kernel_attention = F.softmax(kernel_attention / self.temperature, dim=1)
        return kernel_attention

    def forward(self, x):
        x = self.avgpool(x)
        x = self.fc(x)
        x = self.bn(x)
        x = self.relu(x)
        return self.func_channel(x), self.func_filter(x), self.func_spatial(x), self.func_kernel(x)


class ODConv1d(nn.Module):
    """Dynamic convolution module that dynamically generates convolution kernels based on input features"""

    def __init__(
        self,
        in_planes,
        out_planes,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        reduction=0.0625,
        kernel_num=4,
    ):
        super(ODConv1d, self).__init__()
        self.in_planes = in_planes
        self.out_planes = out_planes
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.kernel_num = kernel_num

        self.attention = Attention(
            in_planes,
            out_planes,
            kernel_size,
            groups=groups,
            reduction=reduction,
            kernel_num=kernel_num,
        )

        self.weight = nn.Parameter(
            torch.randn(kernel_num, out_planes, in_planes // groups, kernel_size),
            requires_grad=True,
        )
        self._initialize_weights()

        if self.kernel_size == 1 and self.kernel_num == 1:
            self._forward_impl = self._forward_impl_pw1x
        else:
            self._forward_impl = self._forward_impl_common

    def _initialize_weights(self):
        for i in range(self.kernel_num):
            nn.init.kaiming_normal_(self.weight[i], mode="fan_out", nonlinearity="relu")

    def update_temperature(self, temperature):
        self.attention.update_temperature(temperature)

    def _forward_impl_common(self, x):
        channel_attention, filter_attention, spatial_attention, kernel_attention = self.attention(x)
        batch_size, in_planes, length = x.size()

        x = x * channel_attention
        x = x.reshape(1, -1, length)

        aggregate_weight = spatial_attention * kernel_attention * self.weight.unsqueeze(dim=0)
        aggregate_weight = torch.sum(aggregate_weight, dim=1).view(
            [-1, self.in_planes // self.groups, self.kernel_size]
        )

        output = F.conv1d(
            x,
            weight=aggregate_weight,
            bias=None,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups * batch_size,
        )
        output = output.view(batch_size, self.out_planes, output.size(-1))

        output = output * filter_attention
        return output

    def _forward_impl_pw1x(self, x):
        channel_attention, filter_attention, spatial_attention, kernel_attention = self.attention(x)
        x = x * channel_attention
        output = F.conv1d(
            x,
            weight=self.weight.squeeze(dim=0),
            bias=None,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )
        output = output * filter_attention
        return output

    def forward(self, x):
        return self._forward_impl(x)


class ODCTFBS(pl.LightningModule):
    """ODCTFBS: ODConv_Seq & Conv_Shape > CubeMLP > FC"""

    def __init__(
        self,
        args,
        data,
        loss_weight,
        logfile,
        activate="gelu",
        time_len=100,
        d_common=128,
        d_hiddens=[[10, 2, 64], [5, 3, 32]],
        d_outs=[[10, 2, 64], [5, 3, 32]],
        dropout_mlp=[0.5, 0.5, 0.5],
        bias="store_true",
        ln_first="store_true",
        res_project=[[1, 1, 1], [1, 1, 1]],
    ):
        super(ODCTFBS, self).__init__()

        # Basic parameter settings
        self.num_task = args.num_task
        self.seq_len = args.length
        self.data = data
        self.args = args
        self.loss_weight = loss_weight
        self.logfile = logfile

        # Performance monitoring variables
        self.valid_loss = 0.0
        self.train_loss = 0.0
        self.metrics_dict = {"acc": 0.0, "auc": 0.0, "ap": 0.0}
        self.best_val_acc = 0
        self.best_val_auc = 0
        self.best_val_loss = 50
        self.time = time()

        # Collection of output during the training process
        self.valid_step_outputs = []
        self.test_step_outputs = []
        self.class_names = []

        # The pooled width is 23 for 101 bp and 248 for 1,001 bp. Both project to 100 features.
        # The number of TF heads follows the dataset label columns independently.
        # Determine feature dimensions based on sequence length
        if self.seq_len == 51:
            in_feature = 11
        elif self.seq_len == 101:
            in_feature = 23
        elif self.seq_len == 201:
            in_feature = 48
        elif self.seq_len == 1001:
            in_feature = 248
        else:
            print("Message: seq len must be 51/101/201/1001")

        # Model architecture definition
        # ODConv extracts sequence features: Input [B, 4, seq_1en] ->Output [B, 128, 100]
        self.ODConv_Seq = nn.Sequential(
            ODConv1d(in_planes=4, out_planes=64, kernel_size=13, stride=2, padding=0),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            ODConv1d(in_planes=64, out_planes=128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.MaxPool1d(kernel_size=2, padding=1),
            nn.Linear(in_features=in_feature, out_features=100),
        )

        # Conv extracts shape features: Input [B, 14, seq_1en] ->Output [B, 128, 100]
        self.Conv_Shape = nn.Sequential(
            nn.Conv1d(in_channels=14, out_channels=64, kernel_size=13, stride=2, padding=0),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.MaxPool1d(kernel_size=2, padding=1),
            nn.Linear(in_features=in_feature, out_features=100),
        )

        # CubeMLP combines two features: input [B, 100, 3, 128] ->output [B, 5, 3, 32]
        self.CubeMLP = MLPEncoder(
            activate=activate,
            d_in=[time_len, 3, d_common],
            d_hiddens=d_hiddens,
            d_outs=d_outs,
            dropouts=dropout_mlp,
            bias=bias,
            ln_first=ln_first,
            res_project=res_project,
        )

        # Num_task FC layers: Input [B, 480] ->Output [num_task, B]
        for i in range(self.num_task):
            setattr(
                self,
                "FC%d" % i,
                nn.Sequential(
                    nn.Linear(
                        in_features=d_outs[1][0] * d_outs[1][1] * d_outs[1][2], out_features=64
                    ),
                    nn.ReLU(),
                    nn.Dropout(),
                    nn.Linear(in_features=64, out_features=1),
                    nn.Sigmoid(),
                ),
            )

    def forward(self, x_onehot, x_3D):
        x1 = self.ODConv_Seq(x_onehot)  # [B, 128, 100]
        x2 = self.Conv_Shape(x_3D)  # [B, 128, 100]

        batch_size1, features1, seq_len1 = x1.size()
        x1 = x1.view(batch_size1, seq_len1, features1)  # [B, 100, 128]

        batch_size2, features2, seq_len2 = x2.size()
        x2 = x2.view(batch_size2, seq_len2, features2)  # [B, 100, 128]

        x = torch.stack([x1, x2, x1], dim=2)  # [B, 100, 3, 128]
        x = self.CubeMLP(x, mask=None)  # [B, 5, 3, 32]
        x = x.reshape(x.shape[0], -1)  # [B, 480]

        outs = []
        for i in range(self.num_task):
            FClayer = getattr(self, "FC%d" % i)
            y = FClayer(x)
            y = torch.squeeze(y, dim=-1)
            outs.append(y)

        return outs  # [num_task, B]

    def configure_optimizers(self):
        """Set optimizer and LR scheduler"""
        self.optimizer = Adam(self.parameters(), lr=self.args.lr)

        # Cosine annealing scheduler
        lf = lambda x: (
            ((1 + math.cos(x * math.pi / self.args.epochs)) / 2) * (1 - self.args.lrf)
            + self.args.lrf
        )
        lr_decay = lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lf)

        return {"optimizer": self.optimizer, "lr_scheduler": lr_decay}

    def training_step(self, batch, batch_idx):
        """Training step"""
        x, y_true, z = batch
        x, z = data_format(x, z, self.args.device)

        # Forward pass
        y_pred = self.forward(x, z)
        y_pred = torch.stack(y_pred)

        # Compute loss
        loss = loss_function(
            y_pred=y_pred,
            y_true=y_true,
            loss_weight=self.loss_weight,
            ohem=self.args.OHEM,
            focal=self.args.focal_loss,
        )

        # Accumulate training loss and save outputs
        self.train_loss += loss.detach()
        return loss

    def on_train_epoch_end(self):
        # Average loss
        self.train_loss = self.train_loss / len(self.data.train_dataset)

        # Write log
        logwriter = csv.DictWriter(
            self.logfile,
            fieldnames=["epoch", "train_loss", "val_loss", "val_acc", "val_auc", "val_ap"],
        )
        logwriter.writerow(
            dict(
                epoch=self.current_epoch,
                train_loss=self.train_loss.detach().cpu().numpy(),
                val_loss=self.valid_loss.detach().cpu().numpy(),
                val_acc=self.metrics_dict["acc"],
                val_auc=self.metrics_dict["auc"],
                val_ap=self.metrics_dict["ap"],
            )
        )

        # Print training status
        print(
            "===>Epoch %02d: train_loss=%.5f, val_loss=%.4f, val_acc=%.4f, val_auc=%.4f, val_ap=%.4f, time=%ds"
            % (
                self.current_epoch,
                self.train_loss,
                self.valid_loss,
                self.metrics_dict["acc"],
                self.metrics_dict["auc"],
                self.metrics_dict["ap"],
                time() - self.time,
            )
        )

        # Save best model
        if self.metrics_dict["auc"] > self.best_val_auc and self.valid_loss < self.best_val_loss:
            self.best_val_auc = self.metrics_dict["auc"]
            self.best_val_loss = self.valid_loss
            torch.save(self.state_dict(), self.args.save_dir + "/ODCTFBS.pkl")
            print("Message: best val_auc increased to %.4f" % self.best_val_auc)

        # Save final model at the last epoch
        if self.current_epoch == self.trainer.max_epochs - 1:
            self.logfile.close()
            torch.save(self.state_dict(), self.args.save_dir + "/finally.pkl")
            print("Message: Trained model saved to '%s/finally.pkl'" % (self.args.save_dir))
            print("Message: Total time = %ds" % (time() - self.time))
            print("-" * 30 + "End Training" + "-" * 30)

        # Reset state
        self.train_loss = 0
        self.valid_loss = 0
        self.valid_step_outputs = []

    def validation_step(self, batch, batch_idx):
        """Validation step"""
        x, y_true, z = batch
        x, z = data_format(x, z, self.args.device)

        # Forward pass
        y_pred = self.forward(x, z)

        # Compute loss
        loss = loss_function(
            y_pred=y_pred,
            y_true=y_true,
            loss_weight=self.loss_weight,
            ohem=self.args.OHEM,
            focal=self.args.focal_loss,
        )

        # Process predictions
        y_pred = torch.stack(y_pred)

        # Save validation loss
        self.log("valid_loss_batch", loss)
        self.valid_loss += loss
        self.valid_step_outputs.append(
            {"valid_loss": loss, "y_pred_valid": y_pred, "y_true_valid": y_true}
        )

        return {"valid_loss": loss, "y_pred_valid": y_pred, "y_true_valid": y_true}

    def on_validation_epoch_end(self):
        """End of validation epoch"""
        # Collect validation results
        y_pred = [output["y_pred_valid"] for output in self.valid_step_outputs]
        y_true = [output["y_true_valid"] for output in self.valid_step_outputs]

        y_pred = torch.cat(y_pred, dim=1)
        y_true = torch.cat(y_true, dim=0)

        # Compute metrics
        acc, auc, ap = Performance_Monitor(y_pred=y_pred, y_true=y_true)
        self.metrics_dict["acc"] = acc
        self.metrics_dict["auc"] = auc
        self.metrics_dict["ap"] = ap

        # Average validation loss
        self.valid_loss /= len(self.data.val_dataset)
        self.valid_step_outputs.clear()
