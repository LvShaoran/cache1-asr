import unittest

from complete_english_validation import intervals, verify_response, MODEL, r


class ScopeValidationTests(unittest.TestCase):
    def test_annotation_union_preserves_positive_gaps(self):
        rows = [dict(start_sample=a, end_sample=b) for a, b in [(20, 30), (0, 5), (4, 8), (8, 10)]]
        self.assertEqual(intervals(rows), [[0, 10], [20, 30]])

    def test_common_blocks_cannot_cut_reference_mid_sentence(self):
        rows = [dict(start_sample=10, end_sample=90), dict(start_sample=120, end_sample=150)]
        blocks = r.common_blocks([0, 10, 50, 90, 120, 150, 200], rows)
        self.assertEqual(blocks, [(0, 10), (10, 90), (90, 120), (120, 150), (150, 200)])

    def test_cache_rejects_wrong_audio_and_wrong_language(self):
        import hashlib
        pcm = r.np.array([1, -2, 3], dtype='int16')
        response = dict(request=dict(model=MODEL, language='en', response_format='json'),
                        pcm16le_sha256=hashlib.sha256(pcm.tobytes()).hexdigest())
        verify_response(response, pcm)
        with self.assertRaises(AssertionError):
            verify_response(response, pcm + 1)
        response['request']['language'] = 'zh'
        with self.assertRaises(AssertionError):
            verify_response(response, pcm)

    def test_retry_requires_recorded_penalty(self):
        import hashlib
        pcm = r.np.array([1], dtype='int16')
        response = dict(request=dict(model=MODEL, language='en', response_format='json'),
                        pcm16le_sha256=hashlib.sha256(pcm.tobytes()).hexdigest())
        with self.assertRaises(AssertionError):
            verify_response(response, pcm, 1.1)
        response['request']['repetition_penalty'] = 1.1
        verify_response(response, pcm, 1.1)


if __name__ == '__main__':
    unittest.main()
