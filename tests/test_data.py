import json
import numpy as np
import pytest
from PIL import Image
from mambaseg.data import read_image, read_label, ISPRS_COLORS, load_manifest, assert_disjoint
from mambaseg.metrics import SegmentationMetrics


def test_loveda_ignore_and_isprs_colors(tmp_path):
    p = tmp_path / 'label.png'
    Image.fromarray(np.arange(8, dtype='uint8')[None]).save(p)
    y = read_label(p, 'loveda', 7)
    assert y.tolist() == [[255, 0, 1, 2, 3, 4, 5, 6]]
    Image.fromarray(np.array(ISPRS_COLORS, dtype='uint8')[None]).save(p)
    assert read_label(p, 'isprs', 6).tolist() == [list(range(6))]
    Image.fromarray(np.zeros((2, 2, 3), dtype='uint8')).save(p)
    with pytest.raises(ValueError, match='Unknown'):
        read_label(p, 'isprs', 6)


def test_multiband_channel_order_and_scale(tmp_path):
    p = tmp_path / 'image.npy'
    a = np.zeros((3, 5, 4), dtype='uint16')
    a[:] = [1000, 2000, 3000, 4000]
    np.save(p, a)
    x = read_image(p, [3, 0, 1], 10000)
    np.testing.assert_allclose(x[:, 0, 0], [.4, .1, .2])
    with pytest.raises(ValueError, match='outside'):
        read_image(p, [3, 0, 1], 255)


def test_source_group_and_path_leakage_rejected(tmp_path):
    p = tmp_path / 'manifest.json'
    image, mask = tmp_path / 'x.png', tmp_path / 'y.png'
    Image.new('RGB', (2, 2)).save(image)
    Image.new('L', (2, 2)).save(mask)
    p.write_text(json.dumps([{'image': 'x.png', 'mask': 'y.png', 'group': 'scene01'}]))
    left = load_manifest(p)
    assert left[0]['image'] == str(image.resolve())
    for right in [[{'image': 'other', 'mask': 'other2', 'group': 'scene01'}],
                  [{'image': str(image), 'mask': 'other2', 'group': 'scene02'}]]:
        with pytest.raises(ValueError, match='leakage'):
            assert_disjoint(left, right)


def test_confusion_metrics_use_dataset_totals_and_ignore():
    m = SegmentationMetrics(3)
    m.update(np.array([[0, 1, 0, 2]]), np.array([[0, 0, 1, 255]]))
    r = m.results()
    assert r['valid_pixels'] == 3 and r['oa'] == pytest.approx(1 / 3)
    assert r['per_class_iou'] == [pytest.approx(1 / 3), 0., None]
    assert r['miou'] == pytest.approx(1 / 6)
