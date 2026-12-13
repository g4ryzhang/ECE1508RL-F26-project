from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from airline_rl_env.airline_env import AirlineEnv, Market
from airline_rl_env.logger.collusion import episode_collusion_indices, estimate_constant_fare_benchmarks
from airline_rl_env.logger.experiment_logger import ExperimentLogger
from airline_rl_env.logger.generate_reports import generate_reports


class CollusionReportTests(unittest.TestCase):
    def test_signed_gains_are_combined_within_each_episode(self):
        revenues = [[10, 20], [20, 40], [0, 100], [0, 0], [50, 100]]
        indices, gains = episode_collusion_indices(revenues, [10, 20], [20, 40])
        np.testing.assert_allclose(indices, [0, 1, 0.25, -1, 4])
        np.testing.assert_array_equal(gains[2], [-1, 4])
        indices, _ = episode_collusion_indices(revenues, [10, 20], [10, 40])
        self.assertTrue(np.isnan(indices).all())

    def test_reports_use_logged_markets_and_share_matching_benchmarks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folders = []
            fares = [175, 200, 225, 250, 275]
            for seed, capacity in enumerate((15, 15, 10)):
                market = Market(capacity=capacity)
                env = AirlineEnv("E1", market)
                env.horizon = 3
                logger = ExperimentLogger(root / str(seed), experiment="E1", config="ppo", seed=seed,
                                          params=dict(market=asdict(market), fares=fares, horizon=3))
                for fare in (175, 225):
                    env.reset(seed=seed)
                    action = env.fares.index(fare)
                    for _ in range(env.horizon):
                        _, _, done, _, info = env.step(action, action)
                        if done:
                            break
                    logger.episode(info["revenue"], length=info["day"])
                env.close()
                folders.append(logger.path)
            with patch("airline_rl_env.logger.collusion.estimate_constant_fare_benchmarks",
                       wraps=estimate_constant_fare_benchmarks) as estimate:
                output = generate_reports(folders, root / "reports") / "E1"
            self.assertEqual(estimate.call_count, 2)
            benchmarks = pd.read_csv(output / "collusion_benchmarks.csv")
            self.assertEqual(benchmarks.benchmark_episodes.tolist(), [1, 1, 1])
            self.assertEqual(benchmarks.status.tolist(), ["ok", "ok", "coincident benchmarks"])
            curves = pd.read_csv(output / "collusion_index.csv")
            for seed in (0, 1):
                run = curves[curves.seed == seed]
                self.assertEqual(run.episode.tolist(), [1, 2])
                np.testing.assert_allclose(run.collusion_index, [0, 1], atol=1e-12)
            self.assertTrue(curves[curves.seed == 2].collusion_index.isna().all())
            self.assertTrue((output / "collusion_index.png").is_file())
