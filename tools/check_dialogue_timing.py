"""Synthetic dialogue attribute and media range checks."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from file_handlers.msg.dialogue_timing import parse_dialogue_timing

TEXT = "<MESTIME 0.1, 1>\r\n<MESTIME 1.4, 2.5>\r\n<VOTIME 0 1.25>\r\n<CONVEND 3>"


class TimingTests(unittest.TestCase):
    def test_windows(self):
        obj = parse_dialogue_timing(TEXT)
        self.assertEqual(obj.subtitles, ((.1, 1.), (1.4, 2.5)))
        self.assertEqual(obj.voices, (0., 1.25))
        self.assertEqual(obj.overruns([1., 1.75]), ())
        self.assertEqual(obj.overruns([1., 1.76]), (1,))
        self.assertEqual(obj.overruns([1., 1.76], tolerance=.02), ())
        single = parse_dialogue_timing(TEXT.replace("0 1.25", "0"))
        self.assertEqual(single.overruns([3]), ())

    def test_reject(self):
        for a, b in [("MESTIME", "OTHER"), ("0.1", "-1"), ("0.1", "2"),
                     ("2.5", "3.1"), ("0 1.25", "1 0"), ("0 1.25", "0 4"),
                     ("CONVEND 3", "CONVEND nan")]:
            with self.assertRaises(ValueError):
                parse_dialogue_timing(TEXT.replace(a, b))
        for ds in [[1.], [1., float("inf")], [1., -1.], [None, 2.]]:
            with self.assertRaises(ValueError):
                parse_dialogue_timing(TEXT).overruns(ds)


if __name__ == "__main__":
    unittest.main()
