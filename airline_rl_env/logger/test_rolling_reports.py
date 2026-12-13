import tempfile
import unittest
from pathlib import Path

from airline_rl_env.logger.experiment_logger import ExperimentLogger, report, training_metrics


class RollingReportTests(unittest.TestCase):
    def test_short_run_and_long_run_get_comparable_charts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folders = []
            for seed, length in enumerate((101, 250)):
                logger = ExperimentLogger(root / str(seed), experiment="E1", config="ppo", seed=seed)
                for episode in range(length):
                    logger.episode((episode, -episode), length=1)
                folders.append(logger.path)
            dest = root / "report"
            summary, _ = report(iter(folders), dest)
            self.assertEqual(set(summary.rolling_window), {20})
            for metric in ("rolling_mean", "rolling_sd"):
                self.assertTrue((dest / f"agents_1_ppo_{metric}.png").is_file())

    def test_only_complete_windows_contribute(self):
        for length, requested, expected in (
            (101, None, 20), (101, 50, 50), (101, 200, 200), (250, None, 200), (1, None, 2),
        ):
            with self.subTest(length=length, requested=requested):
                summary, curves = training_metrics(range(length), window=requested)
                self.assertEqual(summary["rolling_window"], expected)
                for metric in ("rolling_mean", "rolling_sd"):
                    self.assertEqual(curves[metric].count(), max(0, length - expected + 1))
                if length >= expected:
                    self.assertAlmostEqual(curves.rolling_mean.iloc[expected - 1], (expected - 1) / 2)
                    self.assertAlmostEqual(curves.rolling_sd.iloc[expected - 1],
                                           (expected * (expected + 1) / 12) ** 0.5)
