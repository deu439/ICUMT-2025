import math
import os

import torch
from torch.utils.data import Dataset
import h5py
import numpy as np


class HDF5Spectra(Dataset):
    def __init__(self, path, transform=None, patch_size=[3, 3], stride=[1, 1], memory_efficient=True, label_key="labels"):
        super(HDF5Spectra, self).__init__()
        self.path = path
        self.transform = transform
        self.stride = stride
        self.eds_raw = None
        self.labels = None
        self.memory_efficient = memory_efficient
        self.label_key = label_key

        print(f"Using key {label_key} for labels.")

        # Determine data dimensions
        with h5py.File(self.path, "r") as h5file:
            #self.msize = [dim+2 for dim in h5file['eds'].shape]
            self.msize = [dim for dim in h5file['eds'].shape]

        if not self.memory_efficient:
            with h5py.File(self.path, "r") as h5file:
                self.eds_raw = np.array(h5file['eds'], dtype=int)
                #self.eds_raw = np.pad(self.eds_raw, [(1, 1), (1, 1), (0, 0)])
                self.labels = np.array(h5file[self.label_key], dtype=int)
                #self.labels = np.pad(self.labels, [(1, 1), (1, 1)])

        # negative patch size indicates full image size
        patch_size = np.array(patch_size, dtype=int)
        patch_size[0] = patch_size[0] if patch_size[0] >= 0 else self.msize[0]
        patch_size[1] = patch_size[1] if patch_size[1] >= 0 else self.msize[1]
        self.patch_size = patch_size
        self.patch_count = np.maximum((self.msize[0:2] - self.patch_size) // self.stride + 1, 0)


    def __len__(self):
        return np.prod(self.patch_count)

    def __getitem__(self, idx):
        # Load data
        if self.eds_raw is None:
            with h5py.File(self.path, "r") as h5file:
                self.eds_raw = np.array(h5file['eds'], dtype=int)
                #self.eds_raw = np.pad(self.eds_raw, [(1, 1), (1, 1), (0, 0)])
                self.labels = np.array(h5file[self.label_key], dtype=int)
                #self.labels = np.pad(self.labels, [(1, 1), (1, 1)])

        # Cut-out the required patch
        row = idx // self.patch_count[1]
        col = idx % self.patch_count[1]
        y0 = row * self.stride[0]
        y1 = y0 + self.patch_size[0]
        x0 = col * self.stride[1]
        x1 = x0 + self.patch_size[1]

        eds_raw = self.eds_raw[y0:y1, x0:x1].copy()
        labels = self.labels[y0:y1, x0:x1].copy()

        labels[labels >= 103] = 0

        if self.transform is not None:
            eds, labels = self.transform(eds_raw, labels)

        else:
            eds = eds_raw

        # Clear memory after loading last sample
        # !! To achive memory deallocation use num_workers=0
        if idx >= (np.prod(self.patch_count) - 1) and self.memory_efficient:
            self.eds_raw = None
            self.labels = None

        if self.memory_efficient:
            return eds, labels, (x0, x1), (y0, y1)
        else:
            return eds, labels, torch.from_numpy(eds_raw), (x0, x1), (y0, y1)

    def matrix_size(self):
        return self.msize

