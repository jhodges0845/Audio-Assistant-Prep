import unittest
import numpy as np
from budget_gate import choose_budget, interpolate


class Budgets(unittest.TestCase):
    def rows(self):
        rs = []
        for i in range(24):
            for g in (0, 0.25, 0.5, 0.75, 1):
                rs.append(
                    dict(
                        direction="1",
                        id=str(i),
                        variant=str(g),
                        envelope_db=4 + 0.08 * g,
                        periodicity_gap=0.15 - 0.003 * g,
                        voiced_upper_db=5 - 2 * g,
                        frication_db=3 - 0.1 * g,
                    )
                )
        return rs

    def test_guards_select_safest_best(self):
        self.assertEqual(choose_budget(self.rows()), 0.5)

    def test_zero_if_periodicity_worsens(self):
        rs = self.rows()
        for r in rs:
            r["periodicity_gap"] = 0.15 + float(r["variant"]) * 0.001
        self.assertEqual(choose_budget(rs), 0)

    def test_requires_complete_validation(self):
        with self.assertRaises(ValueError):
            choose_budget(self.rows()[1:])

    def test_bypass_exact_and_invalid_strength(self):
        a = np.arange(5.0)
        b = a + 1.0
        self.assertIs(interpolate(a, b, 0), a)
        np.testing.assert_array_equal(interpolate(a, b, 0.5), a + 0.5)
        with self.assertRaises(ValueError):
            interpolate(a, b, 0.9)


if __name__ == "__main__":
    unittest.main()
