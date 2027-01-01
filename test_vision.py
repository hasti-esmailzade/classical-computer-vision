import unittest
import numpy as np
from vision_methods import (edges_mine, edges_mine_plus, upscale_mine, upscale_mine_innov, count_mine, count_mine_innov, estimate_illuminant_mine, estimate_illuminant_innov)

class VisionTests(unittest.TestCase):
    def setUp(self):
        self.gray = np.zeros((64,64), dtype=np.float32)
        self.gray[16:48,16:48] = 1
        self.rgb = np.stack([self.gray]*3, axis=-1)

    def test_edges(self):
        for method in (edges_mine, edges_mine_plus):
            result = method(self.rgb)
            self.assertEqual(result.shape, self.gray.shape)
            self.assertTrue(np.isfinite(result).all())

    def test_upscaling(self):
        for method in (upscale_mine, upscale_mine_innov):
            result = method(self.rgb)
            self.assertEqual(result.shape, (128,128,3))
            self.assertTrue(np.isfinite(result).all())

    def test_cell_counting(self):
        for method in (count_mine, count_mine_innov):
            count, mask = method(self.gray)
            self.assertTrue(np.isfinite(count))
            self.assertGreaterEqual(count,0)
            self.assertEqual(mask.shape, self.gray.shape)

    def test_illuminant(self):
        for method in (estimate_illuminant_mine, estimate_illuminant_innov):
            result = method(self.rgb)
            self.assertEqual(result.shape,(3,))
            self.assertAlmostEqual(np.linalg.norm(result),1,places=5)

if __name__ == '__main__':
    unittest.main()
