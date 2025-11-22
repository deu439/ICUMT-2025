from .spectra_trainer import SpectraTrainer


def get_trainer(cfg):
    if cfg.type == 'spectra':
        TrainFramework = SpectraTrainer
    else:
        raise NotImplementedError(cfg.type)

    return TrainFramework
