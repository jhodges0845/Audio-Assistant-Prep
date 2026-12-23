import unittest

from evidence import METRICS, VALIDATION, pair, select_validation


class GateTests(unittest.TestCase):
    def setUp(self):
        self.ids = [f'v{i:02}' for i in range(1, 25)]
        self.rows = [dict(id=i, dir=k, variant=v, **dict.fromkeys(METRICS, '2'))
                     for i in self.ids for k in ('0', '1') for v in VALIDATION]

    def test_order_does_not_affect_selection(self):
        self.assertEqual(select_validation(self.rows[::-1], self.ids)[1], [0, 0])

    def test_primaries_together_and_independent_directions(self):
        for row in self.rows:
            if row['variant'] != 'previous':
                row['slope'] = '1'
                if row['dir'] == '1':
                    row['hnr'] = '1'
        self.assertEqual(select_validation(self.rows, self.ids)[1], [0, .5])
        for row in self.rows:
            if row['variant'] != 'previous':
                row['periodicity'] = '2.01'
        self.assertEqual(select_validation(self.rows, self.ids)[1], [0, 0])

    def test_incomplete_mismatched_duplicate_nonfinite(self):
        cases = [self.rows[1:], self.rows + self.rows[:1]]
        for change in [dict(id='unplanned'), dict(slope='nan'), dict(hnr='inf'), dict(variant='test')]:
            cases.append([dict(self.rows[0], **change)] + self.rows[1:])
        for rows in cases:
            with self.subTest(first=rows[0]), self.assertRaises(ValueError):
                pair(rows, self.ids, VALIDATION)

    def test_duplicate_plan(self):
        with self.assertRaises(ValueError):
            pair(self.rows, self.ids[1:] + self.ids[1:2], VALIDATION)
