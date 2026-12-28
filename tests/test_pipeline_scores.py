import unittest
from importlib.util import find_spec

import numpy as np

from Utils.Scores import decide_scores, score_vector


class ScoreTests(unittest.TestCase):
    def test_inclusive_threshold_in_both_score_ranges(self):
        for cutoff in (0.5, 0.0, -0.5):
            scores = np.array([cutoff + 0.25, cutoff - 0.25, cutoff])
            self.assertEqual(decide_scores(scores, cutoff), [True, False, True])
            self.assertEqual(decide_scores(scores[:, None], cutoff), [True, False, True])

    def test_invalid_inputs_cannot_become_matches(self):
        for scores in ([], [np.nan], [np.inf], [[1, 2]]):
            with self.assertRaises(ValueError):
                decide_scores(scores, 0)
        for cutoff in (np.nan, np.inf, -np.inf):
            with self.assertRaises(ValueError):
                decide_scores([0], cutoff)
        with self.assertRaisesRegex(ValueError, "Expected 2 scores"):
            score_vector([1], expected=2)


@unittest.skipUnless(find_spec("torch") and find_spec("sklearn"), "requires PyTorch and sklearn")
class ClassifierTests(unittest.TestCase):
    def test_svm_uses_signed_decision_function(self):
        from Utils.OCC import SVMOneClassClassifier

        samples = np.array([[0], [1], [2], [3]], dtype=float)
        svm = SVMOneClassClassifier(nu=0.25).fit(samples)
        probes = np.array([[1.5], [20]])
        scores = svm.predict(probes)
        np.testing.assert_array_equal(scores, svm.clf.decision_function(probes))
        self.assertGreater(scores[0], scores[1])
        self.assertTrue(np.isfinite(svm.score(probes[:1], [0])))

    def test_vae_uses_negative_reconstruction_error(self):
        import torch
        from Utils.OCC import VAEOneClassClassifier

        class ReconstructZeros(torch.nn.Module):
            def forward(self, x):
                return torch.zeros_like(x), None, None

        vae = VAEOneClassClassifier(2, device="cpu")
        vae.clf = ReconstructZeros()
        scores = vae.predict(torch.tensor([[0., 0.], [2., 2.], [1., 1.]]))
        self.assertEqual(scores.tolist(), [0., -4., -1.])
        self.assertEqual(decide_scores(scores, -1), [True, False, True])
