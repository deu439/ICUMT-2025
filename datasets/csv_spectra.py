import glob
import re

import pandas
from path import Path
from torch.utils.data import Dataset


class CsvSpectra(Dataset):
    def __init__(self, root, transform=None):
        super(CsvSpectra, self).__init__()
        self.transform = transform
        self.files = sorted(glob.glob(Path(root) / '*_id[1-9]*.csv'))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file = self.files[idx]

        # Load spectrum
        eds = pandas.read_csv(file, comment="\"").to_numpy(dtype=int)[:, 1]

        # Get label
        match = re.findall(r"\[(\d+),(\d+)\]_id(\d+)", file)[0]
        row = int(match[0])
        col = int(match[1])
        label = int(match[2])

        if self.transform is not None:
            eds, label = self.transform(eds, label)

        return eds, label, row, col

    def matrix_size(self):
        return (128, 128, 2047)


#from torchvision.transforms import Compose
#import matplotlib.pyplot as plt
#input_transform = Compose([Resample(retain_sum=True), LogX(), ToTensor()])
#
#dataset = CsvSpectra('/home/deu/Datasets/Zeminy/Synthetic particles/outputs_1',
#                     input_transform=input_transform)
#eds, id = dataset.__getitem__(10)
#plt.plot(eds)
#plt.show()

