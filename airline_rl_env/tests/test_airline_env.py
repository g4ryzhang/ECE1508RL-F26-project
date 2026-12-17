import unittest

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np

from airline_env import AirlineEnv, FixedOpponentEnv, Market


class GameTests(unittest.TestCase):
    def test_state_and_timing(self):
        g = AirlineEnv()
        obs, _ = g.reset(seed=6)
        np.testing.assert_equal(obs[0], [0, 1, 1, 0, 0])
        obs, _, _, _, info = g.step(0, 14)
        a, b = info['remaining']
        np.testing.assert_allclose(obs[0], [1/30, a/100, b/100, 100/450, 1])
        np.testing.assert_equal(obs[1], obs[0][[0, 2, 1, 4, 3]])

    def test_expected_logit(self):
        g = AirlineEnv('E1')
        for seed in (1, 2):
            g.reset(seed=seed)
            _, r, _, _, i = g.step(6, 6)
            w = np.exp((265 - 250)/55)
            np.testing.assert_allclose(i['sales'], [10*w/(1+2*w)]*2)
            self.assertEqual(r[0], r[1])

    def test_sellout_within_day(self):
        g = AirlineEnv('E1', Market(capacity=1))
        g.reset()
        _, _, done, _, first = g.step(0, 14)
        self.assertFalse(done)
        self.assertEqual(first['active'], (False, True))
        w = np.exp((265 - np.array([100, 450])) / 55)
        cutoff = (1+w.sum())/w[0]
        expected_b = w[1]/w[0] + (10-cutoff)*w[1]/(1+w[1])
        self.assertAlmostEqual(first['sales'][1], expected_b)
        _, r, done, _, second = g.step(14, 0)
        self.assertTrue(done)
        self.assertEqual(r[0], 0)
        self.assertEqual(second['prices'], (None, 100))

    def test_departure_zero_demand(self):
        for e in ('E1', 'E2', 'E3'):
            g = AirlineEnv(e, Market(arrivals=0))
            g.reset()
            for day in range(1, 31):
                _, r, done, trunc, _ = g.step((0, 0))
                self.assertEqual((r, done, trunc), ((0, 0), day == 30, False))
            with self.assertRaises(gym.error.ResetNeeded):
                g.step(1, 1)

    def test_invalid_actions(self):
        g = AirlineEnv()
        with self.assertRaises(gym.error.ResetNeeded):
            g.step(0, 0)
        g.reset()
        for pair in [(1, 15), (-1, 0), (1.2, 3), (100, 250)]:
            with self.assertRaises(ValueError):
                g.step(*pair)
        self.assertEqual(g.day, 0)

    def test_market_accounting(self):
        for e in ('E1', 'E2', 'E3', 'E4'):
            g = AirlineEnv(e)
            for seed in range(10):
                g.reset(seed=seed)
                total = np.zeros(2)
                sold = np.zeros(2)
                for day in range(1, 31):
                    actions = g.action_space.sample()
                    obs, r, done, trunc, i = g.step(actions)
                    self.assertTrue(g.observation_space.contains(obs))
                    self.assertFalse(trunc)
                    q = np.array(i['sales'])
                    if e != 'E1':
                        np.testing.assert_equal(q, q.round())
                    self.assertTrue((q >= 0).all())
                    self.assertAlmostEqual(sum(q)+i['no_purchase'], i['arrivals'])
                    np.testing.assert_allclose(r, q*[g.fares[k] for k in actions])
                    total += r
                    sold += q
                    np.testing.assert_allclose(i['revenue'], total)
                    np.testing.assert_allclose(i['remaining'], 100-sold, atol=1e-9)
                    np.testing.assert_allclose(i['load_factor'], sold/100)
                    self.assertEqual(done, day == 30 or not any(i['active']))
                    if done:
                        break

    def test_segment_boundaries(self):
        g = AirlineEnv('E3', Market(capacity=500, leisure_shares=(1, 0, 1)))
        g.reset(seed=99)
        for d in range(30):
            i = g.step(0, 1)[-1]
            self.assertEqual(i['leisure_arrivals'], 0 if 10 <= d < 20 else i['arrivals'])

    def test_long_horizon_monthly_demand(self):
        for horizon in (90, 180):
            for experiment in ('E1', 'E2', 'E3'):
                with self.subTest(horizon=horizon, experiment=experiment):
                    market = Market(capacity=2_000, leisure_shares=(1, 0, 1))
                    env = AirlineEnv(experiment, market, horizon=horizon)
                    env.reset(seed=99)
                    arrivals = []
                    for day in range(horizon):
                        _, _, done, truncated, info = env.step(14, 14)
                        self.assertEqual(done, day + 1 == horizon)
                        self.assertFalse(truncated)
                        arrivals.append(info['arrivals'])
                        if experiment == 'E3':
                            expected_leisure = 0 if 10 <= day % 30 < 20 else info['arrivals']
                            self.assertEqual(info['leisure_arrivals'], expected_leisure)
                    if experiment == 'E1':
                        self.assertEqual([sum(arrivals[i:i + 30]) for i in range(0, horizon, 30)],
                                         [300] * (horizon // 30))

    def test_matched_evaluation(self):
        def run(e, a):
            g = AirlineEnv(e, Market(capacity=500))
            g.reset(seed=10)
            return [g.step(a, 5)[-1] for _ in range(30)]
        base = run('E3', 0)
        self.assertEqual(base, run('E3', 0))
        self.assertEqual(base, run('E4', 0))
        for i, j in zip(base, run('E3', 14)):
            for key in ('arrivals', 'leisure_arrivals'):
                self.assertEqual(i[key], j[key])

    def test_gym_adapter(self):
        env = FixedOpponentEnv(fixed_fare=275)
        check_env(env, skip_render_check=True)
        env.reset(seed=5)
        _, reward, _, _, i = env.step(0)
        self.assertEqual(i['prices'], (100, 275))
        self.assertEqual(reward, i['revenue'][0])


if __name__ == '__main__':
    unittest.main()
