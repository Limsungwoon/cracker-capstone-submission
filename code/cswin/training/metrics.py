"""BCL256 evaluation definitions shared by Validation and Test.

Global classification metrics are micro-averages over every pixel in the split.
Skeleton Recall: GT medial axis, width=2*distance, 1px Chebyshev tolerance
(3x3 square) for a predicted positive pixel.
Hard clDice: binary skeletons from skimage.skeletonize for pred and GT,
with split-level aggregated Tprec and Tsens. Empty/empty = 1 per image.

Gap proxy is included only for backward compatibility with the previous package;
it is NOT a formal Gap Length measurement for research reporting.
"""
import numpy as np
import torch
from torch import nn
from scipy.ndimage import maximum_filter, label, generate_binary_structure
from skimage.morphology import medial_axis, skeletonize

BCE = nn.BCEWithLogitsLoss()
BIN_KEYS = ("le_2", "2_to_4", "4_to_8", "gt_8")


def combined_loss(logits, gt):
    prob = torch.sigmoid(logits)
    p, y = prob.flatten(1), gt.flatten(1)
    dice = (2 * (p * y).sum(1) + 1) / (p.sum(1) + y.sum(1) + 1)
    return BCE(logits, gt) + (1 - dice.mean())


def confusion(logits, gt, threshold=0.5):
    p = torch.sigmoid(logits) > threshold
    y = gt > 0.5
    return tuple(int(v.item()) for v in ((p & y).sum(), (p & ~y).sum(),
                                       (~p & y).sum(), (~p & ~y).sum()))


def global_scores(tp, fp, fn, tn):
    def safe(n, d):
        return float(n / d) if d else 0.
    return {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
            'precision': safe(tp, tp + fp), 'recall': safe(tp, tp + fn),
            'iou': safe(tp, tp + fp + fn), 'dice': safe(2 * tp, 2 * tp + fp + fn)}


def _cldice(tprec_num, tprec_den, tsens_num, tsens_den):
    """If both GT and prediction are empty, score is defined as 1."""
    if tprec_den == 0 and tsens_den == 0:
        return (1., 1., 1.)
    tprec = float(tprec_num / tprec_den) if tprec_den else 0.
    tsens = float(tsens_num / tsens_den) if tsens_den else 0.
    cldice = 2 * tprec * tsens / (tprec + tsens) if (tprec + tsens) else 0.
    return (cldice, tprec, tsens)


class ExtraMetrics:
    """Accumulate thickness-binned skeleton recall + hard clDice for either split."""
    def __init__(self):
        self.hit = np.zeros(4, dtype=np.int64)
        self.total = np.zeros(4, dtype=np.int64)
        self.prec_num = self.prec_den = self.sens_num = self.sens_den = 0
        self.gap_lengths = []
        self.per_image = []

    def add(self, pred, gt, stem):
        """Add one image and return an image-level metrics dictionary."""
        pred, gt = np.asarray(pred, dtype=bool), np.asarray(gt, dtype=bool)
        if pred.shape != gt.shape or pred.ndim != 2:
            raise ValueError(f'pred/GT 2D shape mismatch: {pred.shape} vs {gt.shape}')
        gt_medial, distance = medial_axis(gt, return_distance=True, rng=42)
        pred_skel = skeletonize(pred)
        gt_skel = skeletonize(gt)
        nearby = maximum_filter(pred.astype(np.uint8), size=3, mode='constant') > 0
        hit = nearby & gt_medial
        width = 2.0 * distance
        bins = [gt_medial & (width <= 2),
                gt_medial & (width > 2) & (width <= 4),
                gt_medial & (width > 4) & (width <= 8),
                gt_medial & (width > 8)]
        row = {'filename': stem}
        for i, (key, b) in enumerate(zip(BIN_KEYS, bins)):
            count = int(b.sum())
            hit_count = int((b & hit).sum())
            self.hit[i] += hit_count
            self.total[i] += count
            row[f'skeleton_gt_{key}'] = count
            row[f'skeleton_hit_{key}'] = hit_count
            row[f'skeleton_recall_{key}'] = (hit_count / count if count else None)

        # clDice: foreground precision on predicted skeleton, sensitivity on GT skeleton.
        pnum = int((pred_skel & gt).sum())
        pden = int(pred_skel.sum())
        snum = int((gt_skel & pred).sum())
        sden = int(gt_skel.sum())
        self.prec_num += pnum
        self.prec_den += pden
        self.sens_num += snum
        self.sens_den += sden
        cldice, tprec, tsens = _cldice(pnum, pden, snum, sden)
        row.update(cldice=cldice, cldice_tprec=tprec, cldice_tsens=tsens,
                   pred_skeleton_points=pden, gt_skeleton_points=sden)

        # Optional PROVISIONAL gap proxy; not an accepted formal study metric.
        missed = gt_medial & ~nearby
        components, component_count = label(missed, structure=generate_binary_structure(2, 2))
        lengths = np.bincount(components.flat)[1:].tolist() if component_count else []
        self.gap_lengths.extend(lengths)
        row['missed_medial_pixels_provisional'] = int(missed.sum())
        row['gap_component_count_provisional'] = component_count
        row['gap_component_max_px_provisional'] = max(lengths, default=0)
        self.per_image.append(row)
        return row

    def summary(self):
        vals = [float(h / t) if t else None for h, t in zip(self.hit, self.total)]
        cldice, tprec, tsens = _cldice(self.prec_num, self.prec_den,
                                      self.sens_num, self.sens_den)
        return {
            'skeleton_recall': dict(zip(BIN_KEYS, vals)),
            'skeleton_hit': dict(zip(BIN_KEYS, map(int, self.hit))),
            'skeleton_gt_points': dict(zip(BIN_KEYS, map(int, self.total))),
            'cldice_hard_global': cldice,
            'cldice_tprec_global': tprec,
            'cldice_tsens_global': tsens,
            'cldice_method': 'skimage.skeletonize for GT/pred; global Tprec/Tsens aggregation',
            'cldice_empty_policy': 'both skeletons empty => 1; only one empty => 0',
            'gap_length_definition': 'PROVISIONAL ONLY: 8-connected missed-GT-medial-component pixel counts; not geodesic Gap Length',
            'gap_component_count_provisional': len(self.gap_lengths),
            'gap_component_mean_px_provisional': (float(np.mean(self.gap_lengths)) if self.gap_lengths else 0.),
            'gap_component_max_px_provisional': max(self.gap_lengths, default=0),
        }
