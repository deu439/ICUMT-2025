import os
import json
import numpy as np
from math import ceil, floor
import torch
from torch.utils.data import ConcatDataset
import torchvision.transforms.v2 as transforms

from .hdf5_spectra import HDF5Spectra
from .hdf5_spectra_1d import Hdf5Spectra1D


class ToTensor(object):
    def __call__(self, input, target):
        input = input.astype(np.float32)
        if input.ndim > 2:
            input = input.transpose(2, 0, 1)
        return torch.from_numpy(input), torch.from_numpy(target)


class Resample(object):
    def __init__(self, n_samples=1000, retain_sum=False):
        self.n_samples = n_samples
        self.retain_sum = retain_sum

    def resample_0d(self, input):
        den = np.sum(input)
        if np.isclose(den, 0):
            den = 1
        p = input.astype(np.float64) / den
        output = np.random.multinomial(self.n_samples, pvals=p)
        if self.retain_sum:
            output = den * output.astype(np.float32) / self.n_samples

        return output

    def __call__(self, input, target):
        if input.ndim > 1:
            shape = input.shape
            input = input.reshape((-1, shape[-1]))
            output = np.empty_like(input)
            for i in range(len(input)):
                output[i] = self.resample_0d(input[i])
            output = output.reshape(shape)
        else:
            output = self.resample_0d(input)

        return output, target


class Normalize(object):
    def __init__(self, den=None):
        self.den = den

    def __call__(self, input, target):
        den = self.den

        if not self.den:
            den = np.sum(input, axis=-1, keepdims=True)
            input = input.astype('float')
            np.divide(input, den, where=den > 0, out=input)
        else:
            input = input / den

        return input, target

class Normalize01(object):
    def __init__(self):
        pass

    def __call__(self, input, target):
        input = input.astype(np.float32)
        input -= input.min()
        input /= input.max()

        return input, target


class Contamination(object):
    def __init__(self, source, strength=0.05):
        self.source = source
        self.strength = strength

    def __call__(self, input, target):
        # Get random spectrum
        idx = np.random.randint(0, self.source.__len__())
        contamination, _, _, _ = self.source.__getitem__(idx)
        return (1-self.strength)*input + self.strength*contamination, target


class Reduce(object):
    def __init__(self, channels=None):
        self.channels = channels

    def __call__(self, input, target):
        if self.channels is None:
            return input, target
        else:
            return input[:, :, self.channels], target


class Flip(object):
    def __init__(self, prob=0.5):
        self.prob = prob

    def __call__(self, input, target):
        if np.random.rand() < self.prob:
            input = np.flip(input, axis=0)
            target = np.flip(target, axis=0)
        if np.random.rand() < self.prob:
            input = np.flip(input, axis=1)
            target = np.flip(target, axis=1)

        # We copy the arrays to avoid negative strides (not supported by torch.from_numpy()
        return input.copy(), target.copy()

class SumPeaks():
    """
    Simulates sum peaks using first-order approximation. The time constant of the detector is defined by tconst. A
    constant rate of 1000 electrons per second is assumed. Larger tconst creates more pronounced sum peaks.
    """
    def __init__(self, tconst=6e-5):
        self.tconst = tconst

    def sumpeaks_0d(self, x):
        N = len(x)  # Number of bins
        M = int(np.sum(x))
        time = M / 1000.0  # Assume 1000/s event rate
        threshold = self.tconst / time

        # Generate random arrival times on [0, 1] and random energies
        t = np.random.rand(M).sort()
        b = np.random.choice(np.arange(N), size=M, p=x / np.sum(x))

        # Threshold time differences
        mask = (t[1:] - t[:-1]) < threshold
        mask_rpad = np.pad(mask, (0, 1))
        mask_lpad = np.pad(mask, (1, 0))
        # Resolved electrons
        mask_nores = mask_rpad | mask_lpad
        b_res = b[~mask_nores]
        # Summed electrons
        b_sum = b[mask_rpad][:-1] + b[mask_lpad][1:]
        # Concatenate and count electrons at each energy bin
        b = np.concatenate((b_res, b_sum))
        y, _ = np.histogram(b, bins=np.arange(N))
        return y

    def __call__(self, input, target):
        if input.ndim > 1:
            shape = input.shape
            input = input.reshape((-1, shape[-1]))
            output = np.empty_like(input)
            for i in range(len(input)):
                output[i] = self.sumpeaks_0d(input[i])
            output = output.reshape(shape)
        else:
            output = self.sumpeaks_0d(input)

        return output, target

class SumRegions:
    def __init__(self, elements=None, first_bin_energy=0, bin_width=10.0):
        """
        From an EDS array computes another array where each channel corresponds to one spectral line.
        :param elements: Elements to be considered.
        :param first_bin_energy: Energy of the first bin (eV)
        :param bin_width: Width of the bins (eV)
        """
        assert elements is None, "Full specification of the energy regions is under a commercial licence."
        self.elements = elements
        self.first_bin_energy = first_bin_energy
        self.bin_width = bin_width
        # Load regions for the elements
        # 1, 3, 5, 6, 8, 9, 11, 12, 13, 14, 15, 16, 17, 19, 20, 22, 24, 25, 26, 27, 28, 29, 30, 33, 38, 39, 40, 41, 42,
        # 50, 51, 56, 57, 58, 60, 62, 64, 66, 68, 70, 72, 73, 78, 79, 80, 82, 83, 90, 92, 113
        with open(os.path.join(os.path.dirname(__file__), "regions.json"), 'r') as f:
            self.regions = json.load(f)

    def one_region(self, data, intervals):
        height, width, _ = data.shape
        result = np.zeros((height, width))
        for interval in intervals:
            i1 = int(floor((interval[0] - self.first_bin_energy) / self.bin_width) + 1)
            i2 = int(ceil((interval[1] - self.first_bin_energy) / self.bin_width))
            result += np.sum(data[:, :, i1:i2 + 1], axis=-1)

        return result

    def __call__(self, input, target):
        result_list = []
        for intervals in self.regions:
            result_list.append(self.one_region(input, intervals))

        return np.dstack(result_list), target


def get_dataset(data_cfg, aug_cfg):
    train_set = []
    valid_set = []

    # Collect all train / valid datasets into lists
    for dset in data_cfg.samples:
        if dset.type == 'hdf5_spectra':
            transform_list = []

            # Augmentation only for training datasets
            if dset.split == 'train':
                if hasattr(aug_cfg, 'resample') and aug_cfg.resample:
                    transform_list += [Resample()]

                if hasattr(aug_cfg, 'sumpeaks') and aug_cfg.sumpeaks:
                    transform_list += [SumPeaks()]

                if hasattr(aug_cfg, 'flip') and aug_cfg.flip:
                    transform_list += [Flip()]

            if hasattr(data_cfg, 'sum_regions') and data_cfg.sum_regions:
                transform_list += [Normalize(), SumRegions(elements=data_cfg.elements), ToTensor()]
            else:
                transform_list += [Normalize(), ToTensor()]

            if hasattr(dset, 'label_key'):
                label_key = dset.label_key
            else:
                label_key = "labels"

            transform = transforms.Compose(transform_list)
            dataset_1 = HDF5Spectra(path=dset.data_path, transform=transform, patch_size=dset.patch_size, stride=dset.stride, label_key=label_key)

            if dset.split == 'valid':
                valid_set += [dataset_1]
            elif dset.split == 'train':
                train_set += [dataset_1]
            else:
                raise ValueError("Undefined dataset split {}".format(dset.split))

        elif dset.type == 'hdf5_spectra_1d':
            transform_list = []
            if hasattr(aug_cfg, 'resample') and aug_cfg.resample:
                transform_list += [Resample()]

            if hasattr(aug_cfg, 'sumpeaks') and aug_cfg.sumpeaks > 0:
                transform_list += [SumPeaks(tconst=aug_cfg.sumpeaks), Normalize(), ToTensor()]
            else:
                transform_list += [Normalize(), ToTensor()]

            transform = transforms.Compose(transform_list)

            if aug_cfg.contamination > 0 and dset.split != 'valid':
                cont_source = Hdf5Spectra1D(path=dset.data_path, transform=transform)
                aug_transform = transforms.Compose([Resample(), Normalize(), ToTensor(),
                                                    Contamination(cont_source, strength=aug_cfg.contamination)])
                dataset_1 = Hdf5Spectra1D(path=dset.data_path, transform=aug_transform)
            else:
                dataset_1 = Hdf5Spectra1D(path=dset.data_path, transform=transform)

            if dset.split == 'valid':
                valid_set += [dataset_1]
            else:
                train_set += [dataset_1]

        else:
            raise NotImplementedError(dset.type)

    # Concatenate the train sets
    if len(train_set) > 0:
        train_set = ConcatDataset(train_set)
    else:
        train_set = None

    # If needed concatenate also the valid sets
    if data_cfg.concatenate_valid:
        valid_set = [ConcatDataset(valid_set), ]

    return train_set, valid_set

if __name__ == '__main__':
    import matplotlib.pyplot as plt
    elements = [1, 3, 5, 6, 8, 9, 11, 12, 13, 14, 15, 16, 17, 19, 20, 22, 24, 25, 26, 27, 28, 29, 30, 33, 38, 39, 40, 41, 42, 50, 51, 56, 57, 58, 60, 62, 64, 66, 68, 70, 72, 73, 78, 79, 80, 82, 83, 90, 92, 113]
    #transform = transforms.Compose([Normalize(), SumRegions(elements=elements)])
    transform = transforms.Compose([Normalize(), ToTensor()])
    path = '/home/deu/Datasets/Zeminy/ENFSI_2019_h5_gt/7067a145-ce6a-4f8c-b79e-727859986d51_C08.hd5'
    dataset = HDF5Spectra(path, transform=transform, patch_size=(30, 30), stride=(30, 30), memory_efficient=False)
    fig, ax = plt.subplots(dataset.patch_count[0], dataset.patch_count[1])
    print(dataset.patch_count)
    for row in range(dataset.patch_count[0]):
        for col in range(dataset.patch_count[1]):
            print("Row, col: ", row, col)
            eds, labels, *_  = dataset.__getitem__(col + dataset.patch_count[1]*row)
            ax[row, col].imshow(eds[25, :, :], cmap='gray')
    plt.tick_params(left = False, right = False , labelleft = False, labelbottom = False, bottom = False)
    plt.show()
