import time
import torch

from utils.misc_utils import AverageMeter
from .base_trainer import BaseTrainer


class SpectraTrainer(BaseTrainer):
    def __init__(self, train_loader, valid_loader, model, loss_func, cfg, _log, _run):
        super(SpectraTrainer, self).__init__(train_loader, valid_loader, model, loss_func, cfg, _log, _run)
        self.num_classes = cfg.num_classes
        self.evaluate_labels_remapped = [self.cfg.labels.index(l) for l in self.cfg.evaluate_labels]

    def _run_one_epoch(self):
        am_batch_time = AverageMeter()
        am_data_time = AverageMeter()

        key_meter_names = ['loss']
        key_meters = AverageMeter(i=len(key_meter_names), precision=4)

        self.model.train()
        end = time.time()

        for i_step, (spectra, labels, *_) in enumerate(self.train_loader):
            if i_step > self.cfg.epoch_size:
                break

            # Move tensors to the configured device
            spectra = spectra.to(self.device)
            labels = labels.to(self.device)

            # measure data loading time
            am_data_time.update(time.time() - end)

            # compute output
            outputs = self.model(spectra)

            # if the network produces smaller tensor, we assume symmetry
            if outputs.ndim > 2:
                vpad = (labels.size(1) - outputs.size(2)) // 2
                hpad = (labels.size(2) - outputs.size(3)) // 2
                if vpad > 0:
                    labels = labels[:, vpad:-vpad]
                if hpad > 0:
                    labels = labels[:, :, hpad:-hpad]

            # Skip labels if needed
            mask = torch.zeros_like(labels, dtype=bool)
            for l in self.cfg.labels:
                mask |= (labels == l)

            if True not in mask:
                continue

            labels = labels[mask]
            outputs = outputs.swapaxes(1, -1)[mask]
            outputs = outputs.swapaxes(-1, 1)

            # Remap labels to [0, n_classes-1]
            labels_remapped = torch.zeros_like(labels)
            for i, l in enumerate(self.cfg.labels):
                labels_remapped[labels == l] = i

            # Compute loss
            loss = self.loss_func(outputs, labels_remapped).sum()

            # update meters
            key_meters.update([loss.item() / labels.numel()], labels.numel())

            # compute gradient and do optimization step
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            # measure elapsed time
            am_batch_time.update(time.time() - end)
            end = time.time()

            if self.i_iter % self.cfg.record_freq == 0:
                for value, name in zip(key_meters.val, key_meter_names):
                    self._run.log_scalar('train_' + name, value, step=self.i_iter)

            if self.i_iter % self.cfg.print_freq == 0:
                istr = '{}:{:04d}/{:04d}'.format(
                    self.i_epoch, i_step, self.cfg.epoch_size) + \
                       ' Time {} Data {}'.format(am_batch_time, am_data_time) + \
                       ' Info {}'.format(key_meters)
                self._log.info(istr)

            self.i_iter += 1
        self.i_epoch += 1

    @torch.no_grad()
    def _validate_with_gt(self):
        batch_time = AverageMeter()

        # only use the first GPU to run validation, multiple GPUs might raise error.
        # https://github.com/Eromera/erfnet_pytorch/issues/2#issuecomment-486142360
        self.model.eval()

        end = time.time()

        all_error_names = []
        all_error_avgs = []

        n_step = 0
        for i_set, loader in enumerate(self.valid_loader):
            error_names = ['loss', 'accuracy'] + [f"accuracy_{l}" for l in self.cfg.evaluate_labels]
            error_meters = AverageMeter(i=len(error_names))
            for i_step, (spectra, labels, *_) in enumerate(loader):

                # Move tensors to the configured device
                spectra = spectra.to(self.device)
                labels = labels.to(self.device)

                # compute output & loss
                outputs = self.model(spectra)

                # if the network produces smaller tensor, we assume symmetry
                if outputs.ndim > 2:
                    vpad = (labels.size(1) - outputs.size(2)) // 2
                    hpad = (labels.size(2) - outputs.size(3)) // 2
                    if vpad > 0:
                        labels = labels[:, vpad:-vpad]
                    if hpad > 0:
                        labels = labels[:, :, hpad:-hpad]

                # Skip labels if needed
                mask = torch.zeros_like(labels, dtype=bool)
                for l in self.cfg.labels:
                    mask |= (labels == l)

                if True not in mask:
                    continue

                labels = labels[mask]
                outputs = outputs.swapaxes(1, -1)[mask]
                outputs = outputs.swapaxes(-1, 1)

                # Remap labels to [0, n_classes-1]
                labels_remapped = torch.zeros_like(labels)
                for i, l in enumerate(self.cfg.labels):
                    labels_remapped[labels == l] = i

                # Compute loss
                loss = self.loss_func(outputs, labels_remapped).sum()

                # Get predictions
                pred_ids = torch.argmax(outputs, dim=1)

                # Calculate overall accuracy
                correct_overall = (pred_ids == labels_remapped).sum().item()
                vals = [loss.item()/labels.numel(), correct_overall/labels.numel()]
                counts = [labels.numel()] * 2

                # Calculate individual accuracy
                correct = [0] * len(self.cfg.evaluate_labels)
                all = [0] * len(self.cfg.evaluate_labels)
                for i, l in enumerate(self.evaluate_labels_remapped):
                    correct[i] = ((pred_ids == labels_remapped) & (labels_remapped == l)).sum().item()
                    all[i] = (labels_remapped == l).sum().item()

                vals += [c / a if a != 0 else 0 for c, a in zip(correct, all)]
                counts += all
                error_meters.update(vals, counts)

                # measure elapsed time
                batch_time.update(time.time() - end)
                end = time.time()

                if i_step % self.cfg.print_freq == 0 or i_step == len(loader) - 1:
                    self._log.info('Test: {0}[{1}/{2}]\t Time {3}\t '.format(
                        i_set, i_step, self.cfg.valid_size, batch_time) + ' '.join(
                        map('{:.2f}'.format, error_meters.avg)))

                if i_step > self.cfg.valid_size:
                    break
            n_step += len(loader)

            # write error to tf board.
            for value, name in zip(error_meters.avg, error_names):
                self._run.log_scalar('valid_{}_{}'.format(name, i_set), value, step=self.i_iter)

            all_error_avgs.extend(error_meters.avg)
            all_error_names.extend(['{}_{}'.format(name, i_set) for name in error_names])

        # In order to reduce the space occupied during debugging,
        # only the model with more than cfg.save_iter iterations will be saved.
        if self.i_iter > self.cfg.save_iter:
            self.save_model(-all_error_avgs[1], name='model')

        return all_error_avgs, all_error_names
