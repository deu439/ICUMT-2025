import glob
import re

import numpy as np
import pandas
import torch
from path import Path
from torch.utils.data import Dataset
from sklearn.mixture import BayesianGaussianMixture


class CsvSpectraGmm(Dataset):
    def __init__(self, root, input_transform=None, output_transform=None, n_samples=1000, n_components=20):
        super(CsvSpectraGmm, self).__init__()
        self.input_transform = input_transform
        self.output_transform = output_transform
        self.files = sorted(glob.glob(Path(root) / '*_id[1-9]*.csv'))
        self.data = self.init_data(n_samples, n_components)

    def init_data(self, n_samples, n_components):
        gmm = BayesianGaussianMixture(n_components=n_components,
                                      weight_concentration_prior_type='dirichlet_process',
                                      max_iter=300, tol=1e-3)

        data = []
        for file in self.files:
            # Load spectrum
            counts = pandas.read_csv(file, comment="\"").to_numpy(dtype=int)[:, 1]

            # Resample
            p = counts / np.sum(counts)
            counts = np.random.multinomial(n_samples, pvals=p)

            # Convert to data points
            x = np.linspace(0, 1, len(counts))
            X = np.repeat(x, counts).reshape([-1, 1])

            # Fit GMM
            gmm.fit(X)
            ind = np.argsort(gmm.means_)
            means = gmm.means_[ind].ravel()
            weights = gmm.weights_[ind].ravel()
            variances = gmm.covariances_[ind].ravel()
            data.append(np.stack([means, weights, variances]))

        return data

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        # Data
        data = self.data[idx]

        if self.input_transform is not None:
            data = self.input_transform(data)

        # Get label
        file = self.files[idx]
        id = re.findall(r"_id(\d+)", file)[0][0]
        id = int(id)

        if self.output_transform is not None:
            id = self.output_transform(id)

        return data, id


#from torchvision.transforms import Compose
#import matplotlib.pyplot as plt
#input_transform = Compose([LogX(), ToTensor()])
#output_transform = Compose([ToTensor()])
#
#dataset = CsvSpectra('/home/deu/Datasets/Zeminy/Synthetic particles/outputs_1',
#                     'Quartz_sand_forensic_test_pisky.xml',
#                     input_transform=input_transform,
#                     output_transform=output_transform)
#eds, label = dataset.__getitem__(100)
#plt.plot(eds)
#plt.show()

