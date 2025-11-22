import os
import glob
import random
import h5py
import path
import numpy as np
import pandas as pd
from rsciio import msa

import torch
from torch.utils.data import Dataset

from neural_nets.utils.misc_utils import load_phases


class MsaSpectraSiamese(Dataset):
    def __init__(self, root, phases_xml, transform=None):
        super().__init__()
        self.transform = transform
        self.phases = load_phases(phases_xml)
        self.keys = list(self.phases.keys())
        self.keys.sort()
        self.root = root

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        id_ = self.keys[idx]
        file = os.path.join(self.root, self.phases[id_]['spectrum'])

        # Load spectrum
        spectrum = msa.file_reader(file)
        eds = np.array(spectrum[0]['data'], dtype=int)
        if len(eds) != 3000:
            print(f"Reference spectrum for phase {id_} has {len(eds)} bins! Interpolating..")
            eds = np.interp(np.arange(3000), np.arange(len(eds)), eds.astype(float)).astype(int)

        if self.transform is not None:
            eds, id_ = self.transform(eds, id_)

        return eds.reshape(1, -1), int(id_)


class CsvSpectraSiamese(Dataset):
    def __init__(self, root, transform=None):
        super().__init__()
        self.transform = transform
        self.files = sorted(glob.glob(path.Path(root) / '*.csv'))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file = self.files[idx]

        # Load spectrum
        eds = pd.read_csv(file, header=None, comment="\"").to_numpy(dtype=int)[:, 1]

        # Get label
        id_ = int(file.rsplit('_')[-1].split('.')[0])

        if self.transform is not None:
            eds, id_ = self.transform(eds, id_)

        return eds.reshape(1, -1), int(id_) #, row, col

    # def matrix_size(self):
    #     return (128, 128, 3000)


class HDF5SpectraSiamese(Dataset):
    def __init__(self, root, refs_set=None, transform=None):
        super().__init__()
        self.transform = transform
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
        # file_id = random.randint(0, len(self.files)-1)
        # while True:
        file_id = idx // (128 * 128)
        file = self.files[file_id]
        eds = self.eds_dict[file]
        labels = self.labels_dict[file]

        y0 = (idx % (128 * 128)) // 128
        x0 = (idx % (128 * 128)) % 128
        eds = eds[y0, x0]
        label1 = labels[y0, x0]

            # if label == 0: # and label in list(self.refs_dict):
            #     break
            # else:
            #     idx = random.randint(0, self.__len__()-1)

        if label1 not in self.refs_dict:
            print(f'Label: {label1}')
            # raise Exception(f'Wrong label {label}.')
            label1 = 0

        if random.random() < 0.5:
            label2 = label1
            same = 1
        else:
            ids_array = np.array(list(self.refs_dict.keys()))
            ids_array = ids_array[ids_array != label1]
            label2 = np.random.choice(ids_array)
            same = 0

        refs = self.refs_dict[label2]

        if self.transform is not None:
            eds, label1 = self.transform(eds, np.array([label1], dtype=int))

        #if same == 0:
        #    plt.plot(eds)
        #    plt.plot(refs)
        #    plt.show()

        return eds.reshape(1, -1), refs.reshape(1, -1), label1, int(label2), same, file_id, y0, x0

#import matplotlib.pyplot as plt
#dataset = HDF5Spectra('/home/deu/Datasets/Zeminy/Synthetic particles/high_count/train', cut=[4, 4])
#fig, ax = plt.subplots(4, 4)
#for row in range(4):
#    for col in range(4):
#        eds, labels = dataset.__getitem__(row + 4*col)
#        ax[row, col].imshow(eds[:, :, 128])
#plt.show()