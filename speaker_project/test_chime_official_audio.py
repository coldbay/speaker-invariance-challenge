"""Guard source identity, stereo retention and lag sign in the official pilot."""
import hashlib
import io
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

from compare_chime_official_alignment import envelope, lag_scan
from fetch_chime_official_pilot import extract_prefix
from chime_hard_sensitivity import sensitivity_band


def wav_bytes(channels=1, seconds=4):
    stream = io.BytesIO()
    samples = (np.arange(16000*seconds*channels, dtype=np.int32) % 2048).astype('<i2')
    with wave.open(stream, 'wb') as wav:
        wav.setnchannels(channels); wav.setsampwidth(2); wav.setframerate(16000)
        wav.writeframes(samples.tobytes())
    return stream.getvalue()


class OfficialPilotTests(unittest.TestCase):
    def test_full_source_verified_and_stereo_excerpt_retained(self):
        data = wav_bytes(2)
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)/'excerpt.wav'
            receipt = extract_prefix(io.BytesIO(data), len(data), target, 1, hashlib.md5(data).hexdigest())
            self.assertTrue(receipt['official_md5_matches'])
            self.assertEqual(receipt['source_frames'], 64000)
            with wave.open(str(target)) as wav:
                self.assertEqual((wav.getnchannels(), wav.getnframes()), (2, 16000))
                expected = np.arange(32000, dtype=np.int32) % 2048
                self.assertTrue(np.array_equal(np.frombuffer(wav.readframes(16000), '<i2'), expected))

    def test_corruption_after_retained_excerpt_still_fails(self):
        original = wav_bytes()
        broken = original[:-1]+bytes([original[-1] ^ 1])
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)/'must_not_be_written.wav'
            with self.assertRaises(ValueError):
                extract_prefix(io.BytesIO(broken), len(original), target, 1,
                               hashlib.md5(original).hexdigest())
            self.assertFalse(target.exists())

    def test_truncated_full_member_fails(self):
        data = wav_bytes()
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                extract_prefix(io.BytesIO(data[:-10]), len(data), Path(directory)/'out.wav', 1,
                               hashlib.md5(data).hexdigest())

    def test_positive_lag_means_far_signal_arrives_later(self):
        rng = np.random.default_rng(7)
        near = rng.normal(size=1000)
        far = np.r_[np.zeros(17), near[:-17]]
        result = lag_scan(near, far, 2, 5)
        self.assertAlmostEqual(result['far_lag_seconds'], .17)
        self.assertAlmostEqual(result['peak_envelope_correlation'], 1)
        self.assertFalse(result['automatic_shift_applied'])

    def test_silence_does_not_produce_false_sync_estimate(self):
        silent = envelope(np.zeros(16000, dtype=np.float32))
        self.assertTrue(np.isfinite(silent).all())
        self.assertEqual(lag_scan(silent, silent, 0, 1)['status'], 'insufficient_signal')

    def test_sensitivity_uses_union_and_retains_unresolved_context(self):
        result = sensitivity_band(0, 2, [(0, 1), (.5, 1.5)], [(1, 2)], .1)
        self.assertAlmostEqual(result['perturbed_overlap_min'], .65)
        self.assertAlmostEqual(result['perturbed_overlap_max'], .8)
        self.assertAlmostEqual(result['unresolved_other_speech_fraction'], .5)

    def test_eroding_short_words_does_not_create_negative_intervals(self):
        result = sensitivity_band(0, 1, [(.5, .52)], [], .05)
        self.assertEqual(result['perturbed_overlap_min'], 0)
        self.assertAlmostEqual(result['perturbed_overlap_max'], .12)


if __name__ == '__main__':
    unittest.main()
