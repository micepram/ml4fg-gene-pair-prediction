import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from gpu.common import atomic_json
from gpu.run_final import LAST_FIT_SECONDS, TOTAL_SECONDS, fit_name, jobs, last_fit_ledger, read, reserve, settle, training_protocol


class FinalRunTests(unittest.TestCase):
    def test_schedule_prioritizes_both_models_on_all_first_seed_splits(self):
        schedule = jobs()
        self.assertEqual(len({fit_name(job) for job in schedule}), 20)
        self.assertEqual({job[1] for job in schedule[:10]}, {17})
        self.assertEqual({job[1] for job in schedule[10:]}, {29})
        for a, b in zip(schedule[::2], schedule[1::2]):
            self.assertEqual(a[:2], b[:2])
            self.assertEqual({a[2:], b[2:]}, {('native', 'sum'), ('depmap', 'attention')})

    def test_reduced_schedule_matches_the_original_first_ten_fits(self):
        self.assertEqual(jobs(seed17_only=True), jobs()[:10])
        self.assertEqual(len(jobs(seed17_only=True)), 10)

    def test_launcher_updates_can_resume_but_training_changes_cannot(self):
        old = dict(commit='original', source_hashes={'run_final.py': 'old', 'final_metrics.py': 'old',
                                                     'train.py': 'original', 'model.py': 'original'},
                   input_hashes={'graphs.npz': 'original'})
        new = dict(old, commit='reduced', source_hashes={**old['source_hashes'], 'run_final.py': 'new',
                                                         'final_metrics.py': 'new'})
        self.assertEqual(training_protocol(old), training_protocol(new))
        new['source_hashes']['train.py'] = 'changed'
        self.assertNotEqual(training_protocol(old), training_protocol(new))

    def test_clean_stop_releases_unused_reserved_time(self):
        with tempfile.TemporaryDirectory() as folder:
            ledger = Path(folder) / 'budget.json'
            first = reserve(ledger, 36000, 100)
            settle(ledger, first, 9100)
            second = reserve(ledger, TOTAL_SECONDS, 9200)
            self.assertEqual(second['reserved_seconds'], TOTAL_SECONDS - 9000)
            self.assertEqual(read(ledger)['sessions'][0]['charged_seconds'], 9000)

    def test_a_lost_runtime_cannot_reset_its_reserved_time(self):
        with tempfile.TemporaryDirectory() as folder:
            ledger = Path(folder) / 'budget.json'
            first = reserve(ledger, 36000, 100)
            with self.assertRaisesRegex(RuntimeError, 'previous session'):
                reserve(ledger, 36000, first['deadline'] - 1)
            last = reserve(ledger, TOTAL_SECONDS, first['deadline'])
            self.assertEqual(last['reserved_seconds'], 36000)
            self.assertIsNone(reserve(ledger, 36000, last['deadline']))

    def test_extra_hour_only_allows_the_existing_last_fit(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            original = output / 'session_budget.json'
            reserve(original, TOTAL_SECONDS, 100)
            old_budget = original.read_bytes()
            now = 100 + TOTAL_SECONDS
            atomic_json({}, output / 'protocol.json')
            last_job = jobs(seed17_only=True)[-1]
            final = output / fit_name(last_job)
            final.mkdir()
            with patch('gpu.run_final.find_fit', side_effect=lambda _, __, job: None if job == last_job else output):
                with self.assertRaisesRegex(ValueError, 'existing final fit checkpoint'):
                    last_fit_ledger(output, now)
                for name in ('latest.pt', 'best.pt'):
                    (final / name).touch()
                extra = last_fit_ledger(output, now)
            with patch('gpu.run_final.find_fit', return_value=None):
                with self.assertRaisesRegex(ValueError, 'nine preceding fits'):
                    last_fit_ledger(output, now)
            first = reserve(extra, TOTAL_SECONDS, now, LAST_FIT_SECONDS)
            self.assertEqual(first['reserved_seconds'], LAST_FIT_SECONDS)
            self.assertIsNone(reserve(extra, LAST_FIT_SECONDS, first['deadline'], LAST_FIT_SECONDS))
            self.assertEqual(original.read_bytes(), old_budget)
