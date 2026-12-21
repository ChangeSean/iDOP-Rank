"""Offline regression tests. Run from the repository root with python -m unittest discover -s tests -v."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from infer import infer, load, power
from nominate import nominate
from ranking import graph, idop_rank


EXAMPLE = Path(__file__).resolve().parents[1] / "example"


class TestIDOPRank(unittest.TestCase):
    def test_score_conservation(self):
        edges = pd.DataFrame({"source": list("AABC"), "target": list("BCDD")})
        g = graph(list("ABCDE"), edges)
        prior = np.array([12., 5., 4., 1., 3.])
        score, received, sent = idop_rank(g, prior)
        self.assertAlmostEqual(score.sum(), prior.sum())
        self.assertAlmostEqual(received.sum(), sent.sum())
        np.testing.assert_allclose(score, prior + received - sent, atol=1e-9, rtol=0)
        self.assertAlmostEqual(score[4], prior[4])  # Isolated node

    def test_one_sided_transfer(self):
        g = graph(["A", "B"], pd.DataFrame({"source": ["A"], "target": ["B"]}))
        strength = 0.1
        for a, b in [(11., 1.), (1., 11.), (6., 6.)]:
            with self.subTest(source=a, target=b):
                # For A -> B, f = strength * max((a - f) - (b + f), 0).
                f = strength * max(a - b, 0) / (1 + 2 * strength)
                score, received, sent = idop_rank(g, np.array([a, b]), strength)
                np.testing.assert_allclose(score, [a - f, b + f], atol=1e-9)
                np.testing.assert_allclose(received, [0, f], atol=1e-9)
                np.testing.assert_allclose(sent, [f, 0], atol=1e-9)

    def test_separate_quotas_and_eligibility(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            edges = out / "edges.csv"
            prior = out / "prior.csv"
            edges.write_text("source,target\nH,A\nH,B\nH,C\nH,D\n", encoding="utf-8")
            prior.write_text("gene,abundance,eligible\nH,1,1\nA,2,1\nB,3,1\nC,4,1\nD,100,0\n",
                             encoding="utf-8")
            nominate(edges, prior, hubs=1, low=2, out=out)
            picks = pd.read_csv(out / "nominations.csv")
            self.assertEqual(picks.gene.tolist(), ["H", "C", "B"])
            self.assertEqual(picks.selected_as.tolist(), ["hub", "low_degree", "low_degree"])
            with self.assertRaises(ValueError):
                nominate(edges, prior, hubs=1, low=4, out=out)

    def test_bundled_demo(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            genes, samples, x = load(EXAMPLE / "matrix.csv")
            self.assertEqual(x.shape, (160, 24))
            infer(genes, x, out)
            power(genes, samples, x, out)
            self.assertEqual(len(pd.read_csv(out / "power_fits.csv")), len(genes))
            nominate(out / "edges.csv", EXAMPLE / "prior.csv", hubs=3, low=2, out=out)
            picks = pd.read_csv(out / "nominations.csv")
            self.assertEqual(picks.selected_as.value_counts().to_dict(), {"hub": 3, "low_degree": 2})
            self.assertEqual(picks.loc[picks.low, "low_idop_rank_position"].tolist(), [1, 2])
            transfers = pd.read_csv(out / "transfers.csv.gz")
            self.assertGreater(len(transfers), 0)
            self.assertEqual(len(transfers), len(pd.read_csv(out / "edges.csv")))
            expected = 0.1 * (transfers.source_score - transfers.target_score).clip(lower=0)
            np.testing.assert_allclose(transfers.transfer, expected, atol=1e-12)
