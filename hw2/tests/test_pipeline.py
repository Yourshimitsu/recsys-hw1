"""Миниатюрные примеры с известным ответом, без загрузки Дзена."""

import unittest
from pathlib import Path
import tempfile
import numpy as np
from scipy.sparse import csr_matrix
from models import data
from models.graph import graph_walk, merge
from models.features import pair_dot
from models.rank import observed, group_metrics
from models.users import pool, rank, popular
from models.evaluation import metrics, eligible, check_lists
from models.report import export_top10


class ProtocolTest(unittest.TestCase):
    def test_signed_ids_and_missing_values(self):
        codes = {}
        ids, y = data.parse("{'-9223372036854775808': 0, '9223372036854775807': 1}", codes)
        np.testing.assert_array_equal(ids, [0, 1])
        np.testing.assert_array_equal(y, [1, 2])
        self.assertEqual(list(map(int, codes)), [-(2**63), 2**63 - 1])
        np.testing.assert_array_equal(
            data.positives(csr_matrix([[1, 2, 0]])).toarray(), [[0, 1, 0]]
        )

    def test_split(self):
        split = lambda: data.split_train(31, np.random.default_rng(42))
        a, b = split(), split()
        self.assertEqual(list(map(len, a)), [18, 6, 7])
        np.testing.assert_array_equal(np.concatenate(a), np.concatenate(b))
        np.testing.assert_array_equal(np.sort(np.concatenate(a)), np.arange(31))

    def test_deduplication(self):
        g = np.array([[1, -1], [0, -1], [1, 0]], np.int32)
        t = np.array([[1, 2], [0, 2], [0, 1]], np.int32)
        np.testing.assert_array_equal(merge(g, t, 1), [[1, -1, 2], [0, -1, 2], [1, 0, -1]])

    def test_walk_and_isolated_item(self):
        x = csr_matrix([[1, 1, 0, 0], [1, 1, 0, 0], [0, 1, 1, 0]])
        c, score = graph_walk(x, width=3, k=3, restart=0.4, steps=3)
        self.assertEqual(c[0, 0], 1)
        self.assertEqual(c[0, 1], 2)
        self.assertTrue((c[-1] == -1).all())
        self.assertFalse((np.arange(4)[:, None] == c).any())
        p = np.array([[0, 1, 0, 0], [2 / 3, 0, 1 / 3, 0], [0, 1, 0, 0], [0, 0, 0, 0]])
        e = np.eye(4)[0]
        v = e.copy()
        for _ in range(3):
            v = 0.4 * e + 0.6 * v @ p
        np.testing.assert_allclose(score[0, :2], v[[1, 2]], rtol=1e-5)

    def test_dot(self):
        x = csr_matrix([[1.0, 2.0, 0.0], [3.0, 0.0, 5.0], [0.0, 3.0, 1.0]])
        keys = np.array([[2, 1], [0, 2], [1, -1]], np.int32)
        np.testing.assert_allclose(pair_dot(x, keys), [[6, 3], [3, 5], [5, 0]])

    def test_group_observations(self):
        # Кандидат 3 не оценён, пропуск не становится нулём.
        a = csr_matrix([[1, 0, 0, 0], [1, 0, 0, 0]])
        obs = csr_matrix([[0, 1, 2, 0], [0, 2, 2, 0]])
        c = np.array([[1, 2, 3], [-1] * 3, [-1] * 3, [-1] * 3], np.int32)
        groups = observed(a, obs, c, c >= 0)
        np.testing.assert_array_equal(groups.offsets, [0, 2, 4])
        np.testing.assert_array_equal(groups.y, [0, 1, 1, 1])
        scores = np.zeros_like(c, dtype="f")
        scores[0] = [0.7, 0.4, 0.9]
        ndcg, mixed = group_metrics(groups, scores, c)
        np.testing.assert_allclose(ndcg, [1 / np.log2(3), 1])
        np.testing.assert_array_equal(mixed, [True, False])

    def test_pool_excludes_both_seen_labels(self):
        h = csr_matrix([[2, 1, 2, 0, 0], [0, 0, 0, 0, 0]])
        c = np.array([[1, 2, 3], [0, 2, 3], [4, 3, 1], [0, 1, 2], [1, 2, 3]], np.int32)
        weights = np.ones_like(c, dtype="f")
        ids, agg, counts = pool(h, data.positives(h), c, c >= 0, weights, weights, weights, 3)
        np.testing.assert_array_equal(ids, [[3, 4, -1], [-1, -1, -1]])
        np.testing.assert_array_equal(counts, [2, 0])
        np.testing.assert_array_equal(agg[0, :, 2], [2, 1, 0])
        check_lists(ids, h)
        check_lists(popular(h, 2), h)
        np.testing.assert_array_equal(rank(ids, agg[:, :, 1], 2), [[3, 4], [-1, -1]])

    def test_missed_goals_and_empty_predictions(self):
        h = csr_matrix([[1, 2, 0, 0, 0], [0] * 5, [0] * 5])
        target = csr_matrix([[2, 2, 2, 2, 2], [0, 0, 2, 0, 0], [0, 0, 1, 0, 0]])
        goals, info = eligible(h, target)
        self.assertEqual(info["Уже видимых целей"], 2)
        self.assertEqual(info["Участвуют"], 2)
        self.assertEqual(info["Осталось целей"], 4)
        ids = np.array([[2, -1], [-1, -1], [0, 1]], np.int32)
        result = metrics(goals.indptr, goals.indices, ids, 5)
        np.testing.assert_allclose(result[0], [1 / (1 + 1 / np.log2(3)), 1 / 3])
        np.testing.assert_equal(result[1], [0, 0])
        self.assertTrue(np.isnan(result[2]).all())
        with self.assertRaises(AssertionError):
            check_lists(np.array([[2, 2], [1, 2], [2, 3]]), h)
        with self.assertRaises(AssertionError):
            check_lists(np.array([[0, 4], [1, 2], [2, 3]]), h)

    def test_local_export_does_not_change_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            np.save(directory / "items.npy", np.arange(4) + 100)
            np.save(directory / "users.npy", np.array([-18]))
            preds = {"Популярность": np.array([[2, 3]]), "model": np.array([[2, -1]])}
            self.assertEqual(export_top10(directory, preds, csr_matrix([[1, 2, 0, 0]])), 1)
            self.assertEqual(preds["model"][0, 1], -1)
            self.assertEqual((directory / "top10.csv").read_text().splitlines()[1], "-18,102,103")


if __name__ == "__main__":
    unittest.main()
