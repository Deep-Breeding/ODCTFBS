import os

import numpy as np
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset


def Onehot(input_data):
    """Convert DNA sequences to one-hot encoding"""
    bicoding_dict = {
        "A": [1, 0, 0, 0],
        "C": [0, 1, 0, 0],
        "G": [0, 0, 1, 0],
        "T": [0, 0, 0, 1],
        "N": [0, 0, 0, 0],
        "K": [0, 0, 0, 0],
        "W": [0, 0, 0, 0],
        "Y": [0, 0, 0, 0],
        "R": [0, 0, 0, 0],
        "M": [0, 0, 0, 0],
        "S": [0, 0, 0, 0],
    }
    final_bicoding = []
    for each_seq in input_data:
        feat_bicoding = []
        for each_nt in each_seq:
            feat_bicoding += bicoding_dict[str(each_nt)]
        final_bicoding.append(feat_bicoding)
    return final_bicoding


class MyDataset(Dataset):
    """DNA dataset for sequence, label and structure"""

    def __init__(self, data_dir_path, mode):
        """Initialize dataset"""
        super().__init__()
        self.data_dir = data_dir_path
        self.mode = mode
        self._load_data()

    def _load_data(self):
        """Load sequences, labels and DNA shape"""
        mode_prefix = self.mode
        # sequences
        with open(os.path.join(self.data_dir, f"{mode_prefix}_sequence.csv"), "r") as f:
            next(f)
            seq_data = [line.strip().split(",")[2] for line in f]
        if not seq_data or len(set(map(len, seq_data))) != 1:
            raise ValueError("Expected nonempty, equal-length sequences")
        # Read the task columns between metadata and the negative indicator.
        with open(os.path.join(self.data_dir, f"{mode_prefix}_label.txt"), "r") as f:
            label_data = [line.strip().split("\t")[4:-1] for line in f]
        label_data = np.array([list(map(float, x)) for x in label_data])
        seq_oht = np.asarray(Onehot(seq_data), dtype=np.uint8)
        # DNA shape
        dna_shape = np.load(os.path.join(self.data_dir, f"{mode_prefix}_DNA_shape.npy"), mmap_mode="c")
        if len(label_data) != len(seq_data) or dna_shape.shape[0] != len(seq_data):
            raise ValueError("Sequence, label and shape row counts must agree")
        if (
            dna_shape.ndim != 3
            or dna_shape.shape[2] != 14
            or not 0 < dna_shape.shape[1] <= len(seq_data[0])
        ):
            raise ValueError("Expected shape profiles with dimensions N x S x 14, 0 < S <= L")
        if not np.isin(label_data, [0, 1]).all():
            raise ValueError("Expected binary task labels")
        # Save attributes.
        setattr(self, f"{mode_prefix}_seq", seq_data)
        setattr(self, f"{mode_prefix}_label", label_data)
        setattr(self, f"{mode_prefix}_seq_oht", seq_oht)
        setattr(self, f"{mode_prefix}_DNA_shape", dna_shape)

    def __getitem__(self, index):
        """Return one sample (sequence, label, shape)"""
        x = getattr(self, f"{self.mode}_seq_oht")[index, ...]
        y = getattr(self, f"{self.mode}_label")[index, ...]
        z = getattr(self, f"{self.mode}_DNA_shape")[index, ...]
        return (
            torch.from_numpy(x).float(),
            torch.from_numpy(y).float(),
            torch.from_numpy(z).float(),
        )

    def __len__(self):
        """Return dataset size"""
        return getattr(self, f"{self.mode}_label").shape[0]


class ODCTFBSDataset(pl.LightningDataModule):
    """Data module for ODCTFBS"""

    def __init__(self, train_dataset, val_dataset, test_dataset, batch_size):
        """Initialize datamodule"""
        super().__init__()
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.test_dataset = test_dataset
        self.batch_size = batch_size

    def val_dataloader(self):
        print("Message: loading valid data!")
        return DataLoader(dataset=self.val_dataset, batch_size=self.batch_size, shuffle=False)

    def train_dataloader(self):
        print("Message: loading train data!")
        return DataLoader(
            dataset=self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=len(self.train_dataset) % self.batch_size == 1,
        )

    def test_dataloader(self):
        print("Message: loading test data!")
        return DataLoader(dataset=self.test_dataset, batch_size=self.batch_size, shuffle=False)
