import unittest
from unittest.mock import patch

from utils.batch_progress import BatchProgress


class _FakeTqdm:
    instances = []

    def __init__(self, *args, total, **kwargs):
        self.total = total
        self.n = 0
        self.postfix = {}
        self.closed = False
        self.__class__.instances.append(self)

    def set_postfix(self, **kwargs):
        kwargs.pop("refresh", None)
        self.postfix = kwargs

    def update(self, amount):
        self.n += amount

    def close(self):
        self.closed = True

    @staticmethod
    def write(message, file=None):
        del message, file


class BatchProgressTest(unittest.TestCase):
    def setUp(self):
        _FakeTqdm.instances = []

    def test_each_sequence_updates_each_stage_once(self):
        with patch("utils.batch_progress.tqdm", _FakeTqdm):
            progress = BatchProgress("test", 2, evaluate=True)
            progress.optimization_done("success", "a")
            progress.optimization_done("failed", "a")
            progress.optimization_done("failed", "b")
            progress.metric_done("success", "pass", "a")
            progress.metric_done("failed", "unavailable", "a")
            progress.metric_done("not_run", "unavailable", "b")
            progress.close()

        optimization_bar, metric_bar = _FakeTqdm.instances
        self.assertEqual(optimization_bar.n, 2)
        self.assertEqual(metric_bar.n, 2)
        self.assertEqual(optimization_bar.postfix["ok"], 1)
        self.assertEqual(optimization_bar.postfix["failed"], 1)
        self.assertEqual(metric_bar.postfix["ok"], 1)
        self.assertEqual(metric_bar.postfix["skipped"], 1)
        self.assertTrue(optimization_bar.closed)
        self.assertTrue(metric_bar.closed)


if __name__ == "__main__":
    unittest.main()
