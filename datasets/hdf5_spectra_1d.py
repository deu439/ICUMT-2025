import torch
from torch.utils.data import Dataset
import h5py
import numpy as np


class Hdf5Spectra1D(Dataset):
    def __init__(self, path, transform=None):
        super(Hdf5Spectra1D, self).__init__()
        self.transform = transform
        self.path = path
        self.eds = None
        self.labels = None

        # Determine data dimensions
        with h5py.File(path, "r") as h5file:
            self.msize = h5file['eds'].shape

    def __len__(self):
        return self.msize[0]*self.msize[1]

    def __getitem__(self, idx):
        row = idx // self.msize[0]
        col = idx % self.msize[0]

        # Load data into memory if needed
        if self.eds is None:
            with h5py.File(self.path, "r") as h5file:
                self.eds = np.array(h5file['eds'], dtype=int)
                self.label = np.array(h5file['labels'], dtype=int)

        # Make a deep copy so that we can free the memory after the last item is loaded
        eds_raw = self.eds[row, col].copy()
        label = self.label[row, col].copy()

        label = label if label < 103 else 0

        # Apply input / output transforms
        if self.transform is not None:
            eds, label = self.transform(eds_raw, np.array([label], dtype=int))

        # Clear memory after loading last sample
        # !! To achive memory deallocation use num_workers=0
        if idx >= (self.__len__() - 1):
            self.eds = None
            self.labels = None

        return eds, int(label), row, col, torch.from_numpy(eds_raw)

    def matrix_size(self):
        return self.msize