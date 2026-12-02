"""Ultralytics 8.4 detection loss on the supervised part of an augmented view."""

from copy import copy

import torch
from torch.nn.functional import interpolate
from ultralytics.utils.loss import E2ELoss, v8DetectionLoss


class WindowDetectionLoss(v8DetectionLoss):
    def get_assigned_targets_and_loss(self, preds, batch):
        validity = batch.get("valid_pixels")
        if validity is None or validity.all():
            return super().get_assigned_targets_and_loss(preds, batch)
        if validity.ndim != 3 or validity.shape[0] != preds["scores"].shape[0]:
            raise ValueError("Expected one H by W supervision mask per YOLO input")
        first = preds["feats"][0]
        height, width = (int(s * self.stride[0]) for s in first.shape[-2:])
        validity = validity.to(first.device)
        if validity.shape[-2:] != (height, width):
            validity = interpolate(validity[:, None].float(), (height, width), mode="nearest-exact")[:, 0].bool()
        # Native preprocessing, weighting, box losses and denominator stay in
        # Ultralytics. Only the inputs to its assigner and BCE are restricted.
        criterion = copy(self)
        eligible = None

        def assign(scores, boxes, centers, labels, gt_boxes, gt_valid):
            nonlocal eligible
            x, y = centers.long().unbind(1)
            eligible = validity[:, y, x]
            b, n, c = scores.shape
            out_labels = torch.full((b,n), self.nc, dtype=torch.long, device=scores.device)
            out_boxes = torch.zeros_like(boxes)
            out_scores = torch.zeros_like(scores)
            positives = torch.zeros_like(eligible)
            indices = torch.zeros_like(out_labels)
            for i, mask in enumerate(eligible):
                take = torch.where(mask)[0]
                if take.numel() == 0:
                    raise ValueError("Augmented YOLO view has no supervised detector locations")
                assigner = copy(self.assigner)
                assigner.topk = min(assigner.topk, take.numel())
                assigner.topk2 = min(assigner.topk2, take.numel())
                result = assigner(scores[i:i+1, take], boxes[i:i+1, take], centers[take],
                                  labels[i:i+1], gt_boxes[i:i+1], gt_valid[i:i+1])
                for target, values in zip((out_labels, out_boxes, out_scores, positives, indices), result):
                    target[i, take] = values[0].to(target.dtype)
            return out_labels, out_boxes, out_scores, positives, indices

        def score_classes(scores, targets):
            return self.bce(scores, targets).masked_fill(~eligible.unsqueeze(-1), 0)

        criterion.assigner = assign
        criterion.bce = score_classes
        return v8DetectionLoss.get_assigned_targets_and_loss(criterion, preds, batch)


def create_criterion(model, epoch=0):
    if not model.end2end:
        return WindowDetectionLoss(model)
    criterion = E2ELoss(model, loss_fn=WindowDetectionLoss)
    if epoch:
        criterion.updates = epoch
        criterion.o2m = criterion.decay(epoch)
        criterion.o2o = max(criterion.total - criterion.o2m, 0)
    return criterion
