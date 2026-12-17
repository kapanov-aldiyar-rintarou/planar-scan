import unittest
import itertools
import numpy as np
from scan import ordered, detect, rectify, enhance
from benchmark import scene, iou


class Tests(unittest.TestCase):
    def test_blank(self):
        self.assertIsNone(detect(np.zeros((500, 600, 3), np.uint8)))

    def test_permutations(self):
        quad = [[0, 0], [20, 2], [19, 20], [1, 19]]
        for order in itertools.permutations(quad):
            np.testing.assert_array_equal(ordered(order), quad)

    def test_pipeline(self):
        image, truth = scene(np.random.default_rng(3), "shadow")
        corners = detect(image)
        self.assertGreater(iou(truth, corners), .94)
        page = enhance(rectify(image, corners))
        self.assertEqual(page.ndim, 2)
        self.assertGreater(page.std(), 5)

    def test_degenerate(self):
        with self.assertRaises(ValueError):
            rectify(np.zeros((5, 5)), np.zeros((4, 2)))
