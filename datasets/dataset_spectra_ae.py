import os
import glob
import random
import re
import h5py
import matplotlib.pyplot as plt
import path
import numpy as np
import pandas as pd

import torch
from torch.utils.data import Dataset


class CsvSpectraAE(Dataset):
    def __init__(self, root, input_transform=None, output_transform=None):
        super().__init__()
        self.input_transform = input_transform
        self.output_transform = output_transform
        self.files = sorted(glob.glob(path.Path(root) / '*.csv'))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file = self.files[idx]

        # Load spectrum
        eds = pd.read_csv(file, header=None, comment="\"").to_numpy(dtype=int)[:, 1]

        if self.input_transform is not None:
            eds = self.input_transform(eds)

        # Get label
        id_ = int(file.rsplit('_')[-1].split('.')[0])

        if self.output_transform is not None:
            id_ = self.output_transform(id_)

        return eds.reshape(1, -1), int(id_) #, row, col

    # def matrix_size(self):
    #     return (128, 128, 3000)



class HDF5SpectraAE(Dataset):
    def __init__(self, root, refs_set=None, input_transform=None, output_transform=None):
        super().__init__()
        self.input_transform = input_transform
        self.output_transform = output_transform
        self.files = sorted(glob.glob(os.path.join(root, '*.h5')))
        self.refs_dict = None
        if refs_set:
            self.set_refs_set(refs_set)

        # Load spectra
        self.eds_dict = {}
        self.labels_dict = {}
        for file in self.files:
            with h5py.File(file, "r") as h5file:
                self.eds_dict[file] = np.array(h5file['eds'], dtype=int)
                self.labels_dict[file] = np.array(h5file['labels'], dtype=int)

    def set_refs_set(self, refs_set):
        refs = {}
        for i in range(0, len(refs_set)):
            eds, id_ = refs_set[i]
            refs[id_] = eds

        self.refs_dict = refs

    def __len__(self):
        return len(self.files) * 128 * 128

    def __getitem__(self, idx):

        file_id = idx // (128 * 128)
        file = self.files[file_id]
        eds = self.eds_dict[file]
        labels = self.labels_dict[file]

        y0 = (idx % (128 * 128)) // 128
        x0 = (idx % (128 * 128)) % 128
        eds = eds[y0, x0]
        label = labels[y0, x0]

        if label not in self.refs_dict:
            print(f'Label: {label}')
            # raise Exception(f'Wrong label {label}.')
            label = 0

        refs = self.refs_dict[label]

        if self.input_transform is not None:
            eds = self.input_transform(eds)

        if self.output_transform is not None:
            label = self.output_transform(label)

        #if same == 0:
        #    plt.plot(eds)
        #    plt.plot(refs)
        #    plt.show()

        return eds.reshape(1, -1), refs.reshape(1, -1), int(label), file_id, y0, x0

