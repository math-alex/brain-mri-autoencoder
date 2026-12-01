import unittest

import numpy as np

from run import init_params, loss_and_grad, score_masks


class PilotTests(unittest.TestCase):
    def test_gradient_matches_central_difference(self):
        rng = np.random.default_rng(6)
        x = rng.uniform(size=(4, 9))
        params = init_params(rng, 9, hidden=5, latent=2)
        noise = rng.normal(size=(4, 2))
        _, gradients = loss_and_grad(x, params, noise)
        step = 1e-5
        for key, param in params.items():
            for index in (0, param.size - 1):
                original = param.flat[index]
                param.flat[index] = original + step
                plus = loss_and_grad(x, params, noise)[0]
                param.flat[index] = original - step
                minus = loss_and_grad(x, params, noise)[0]
                param.flat[index] = original
                numeric = (plus - minus) / (2 * step)
                self.assertAlmostEqual(numeric, gradients[key].flat[index], places=7)

    def test_dice_pools_slices_within_patient(self):
        truth = np.array([[[1, 0]], [[0, 0]], [[1, 1]], [[0, 0]]], dtype=bool)
        scores = np.array([[[1, 0]], [[1, 0]], [[0, 0]], [[0, 0]]])
        mean, cases = score_masks(scores, truth, np.array(["a", "a", "b", "c"]), 0.5)
        self.assertAlmostEqual(cases[0]["dice"], 2 / 3)
        self.assertEqual(cases[1]["dice"], 0)
        self.assertIsNone(cases[2]["dice"])
        self.assertAlmostEqual(mean, 1 / 3)


if __name__ == "__main__":
    unittest.main()
