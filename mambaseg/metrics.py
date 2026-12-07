"""Dataset-level confusion matrix; absent-class handling is explicit."""
import numpy as np


class SegmentationMetrics:
    def __init__(self, classes, ignore_index=255):
        self.classes, self.ignore_index = classes, ignore_index
        self.confusion = np.zeros((classes, classes), dtype=np.int64)

    def update(self, prediction, target):
        p, y = np.asarray(prediction), np.asarray(target)
        if p.shape != y.shape:
            raise ValueError('Prediction and target shapes differ')
        valid = y != self.ignore_index
        p, y = p[valid], y[valid]
        if ((y < 0) | (y >= self.classes) | (p < 0) | (p >= self.classes)).any():
            raise ValueError('Invalid class index')
        self.confusion += np.bincount((y * self.classes + p).astype(np.int64), minlength=self.classes**2).reshape(self.classes, self.classes)

    def results(self):
        cm = self.confusion.astype(np.float64)
        tp = np.diag(cm)
        union = cm.sum(0) + cm.sum(1) - tp
        denominator = cm.sum(0) + cm.sum(1)
        iou = np.divide(tp, union, out=np.full_like(tp, np.nan), where=union > 0)
        f1 = np.divide(2 * tp, denominator, out=np.full_like(tp, np.nan), where=denominator > 0)
        values = lambda a: [None if np.isnan(v) else float(v) for v in a]
        return {'oa': float(tp.sum() / cm.sum()) if cm.sum() else None,
                'miou': float(np.nanmean(iou)) if np.isfinite(iou).any() else None,
                'mf1': float(np.nanmean(f1)) if np.isfinite(f1).any() else None,
                'per_class_iou': values(iou), 'per_class_f1': values(f1),
                'valid_pixels': int(cm.sum()), 'confusion': self.confusion.tolist(),
                'absent_class_policy': 'Exclude classes with zero prediction and zero target support from macro means.'}
