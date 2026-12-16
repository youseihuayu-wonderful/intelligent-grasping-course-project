"""Safety checks only: never deserialize or fit a model in tests."""
import unittest
from pathlib import Path
from unittest.mock import patch

import rf_audit_replay as replay


def features():
    row = {name: 0.25 for name in replay.FEATURES}
    row['target'] = 'bowl'
    return [dict(row) for _ in range(640)]


class ReplaySafetyTests(unittest.TestCase):

    def test_labels_and_identities_rejected(self):
        for key in ('success', 'label', 'trial_id', 'group_id', 'p_success'):
            with self.subTest(key=key):
                rows = features()
                rows[0][key] = 1
                with self.assertRaises(ValueError):
                    replay._features(rows)

    def test_wrong_rows_or_nonfinite_rejected(self):
        for rows in (features()[:-1], features() + [features()[0]]):
            with self.assertRaises(ValueError):
                replay._features(rows)
        rows = features()
        rows[0]['scale'] = float('nan')
        with self.assertRaises(ValueError):
            replay._features(rows)

    def test_arbitrary_hash_cannot_authorize_pickle(self):
        spec = {'path': Path('untrusted.joblib'), 'sha256': 'a' * 64, 'max_depth': None}
        with patch.object(Path, 'read_bytes', side_effect=AssertionError('must not read arbitrary artifact')):
            with self.assertRaises(ValueError):
                replay._request('original_published_rf', spec)

    def test_identity_and_depth_are_pinned(self):
        digest, _ = replay.APPROVED['original_published_rf']
        for name, spec in (
            ('unknown', {'path': 'model', 'sha256': digest, 'max_depth': None}),
            ('original_published_rf', {'path': 'model', 'sha256': digest, 'max_depth': 16}),
            ('original_published_rf', {'path': 'model', 'sha256': digest, 'max_depth': None, 'approved': True}),
        ):
            with self.subTest(name=name, spec=spec):
                with self.assertRaises(ValueError):
                    replay._request(name, spec)

    def test_incomplete_or_unknown_model_requests_fail_closed(self):
        for models in ({}, {'unknown': {}}, {'original_published_rf': {}}):
            with self.assertRaises(ValueError):
                replay.replay_models(models, features(), Path('must-not-be-created'))

    def test_worker_rejects_unknown_identity_before_any_io(self):
        with patch.object(Path, 'read_bytes', side_effect=AssertionError('worker must reject first')):
            with self.assertRaises(ValueError):
                replay._worker(['unknown', 'model', 'features', 'output', 'canary', 'forbidden'])

    def test_worker_revalidates_labels_before_model_read(self):
        import json
        from unittest.mock import MagicMock
        rows = features()
        rows[0]['success'] = 1
        probe = MagicMock()
        probe.__enter__.return_value.connect.side_effect = PermissionError('denied')
        with patch.object(Path, 'read_bytes', side_effect=PermissionError('denied')), \
                patch.object(Path, 'open', side_effect=PermissionError('denied')), \
                patch.object(Path, 'read_text', return_value=json.dumps(rows)), \
                patch('socket.socket', return_value=probe):
            with self.assertRaises(ValueError):
                replay._worker(['original_published_rf', 'model', 'features', 'output', 'canary', 'forbidden'])

    def test_diagnostics_redact_paths_and_keep_original_hash(self):
        raw = b'/Users/example/private/module.py: warning\n'
        result = replay._normalized(raw, [])
        self.assertNotIn('/Users/', result['text'])
        self.assertEqual(result['raw_sha256'], replay._digest(raw))
        self.assertTrue(result['normalized'])

    def test_worker_hash_gate_precedes_deserialization_imports(self):
        import json
        import sys
        from unittest.mock import MagicMock
        probe = MagicMock()
        probe.__enter__.return_value.connect.side_effect = PermissionError('denied')
        # Even an otherwise valid request cannot authorize arbitrary pickle bytes.
        with patch.object(Path, 'read_bytes', side_effect=[PermissionError('denied'), b'not a model']), \
                patch.object(Path, 'open', side_effect=PermissionError('denied')), \
                patch.object(Path, 'read_text', return_value=json.dumps(features())), \
                patch('socket.socket', return_value=probe), \
                patch.dict(sys.modules, {'joblib': None}):
            with self.assertRaisesRegex(ValueError, 'not pre-reviewed'):
                replay._worker(['original_published_rf', 'model', 'features', 'output', 'canary', 'forbidden'])



if __name__ == '__main__':
    unittest.main()
