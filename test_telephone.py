"""Offline coverage. No model, API key or eSpeak installation is needed."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np

from data_processing.data_preprocessing_t5 import main
from pretrain import check_csv
from telephone import Telephonemizer
from telephone.masking import encode_line, make_pair, read_pairs, reconstruct


class PhoneTests(unittest.TestCase):
    def test_no_audio_initialization_and_early_errors(self):
        converter = Telephonemizer()
        self.assertIsNone(converter.model)
        with self.assertRaisesRegex(ValueError, "load_audio_model"):
            Telephonemizer(False).convert_voice([])
        with self.assertRaisesRegex(ValueError, "16000"):
            converter.convert_voice([0.] * 400, sampling_rate=8000)
        for samples in ([], [[0.] * 400], [float("nan")] * 400):
            with self.assertRaises(ValueError):
                converter.convert_voice(samples)
        with self.assertRaises(ValueError):
            converter.convert_text(" ")
        self.assertIsNone(converter.model)

    def test_non_latin_letters_never_reach_the_english_backend(self):
        converter = Telephonemizer(False)
        converter.backend = Mock()
        for text in ("李老師，Hello！", "龘同學，Hello！", "hello 世界", "日本語", "Да"):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "Latin.*U[+]"):
                converter.convert_text(text)
        converter.backend.phonemize.assert_not_called()
        converter.separator = None
        converter.backend.phonemize.return_value = ["h ə l oʊ"]
        converter.convert_text("Café, hello! It’s 10:30.")
        converter.backend.phonemize.assert_called_once()

    def test_wiki_counts_skipped_sentences(self):
        from data_processing.create_wiki_phoneme import convert_sentences
        converter = Telephonemizer(False)
        converter.backend = Mock()
        converter.separator = None
        converter.backend.phonemize.return_value = ["h ə l oʊ"]
        good = "hello " * 20
        rows, skipped = convert_sentences(good + "李" + chr(10) + good, str, converter)
        self.assertEqual((rows, skipped), ([[good, "h@lO"]], 1))

    def test_convert_text_uses_complete_phones_and_preserves_repeats(self):
        converter = Telephonemizer()
        converter.backend = Mock()
        converter.separator = None
        converter.backend.phonemize.return_value = ["h ə l oʊ\th ə l oʊ"]
        self.assertEqual(converter.convert_text("hello hello"), "h@lOh@lO")
        self.assertEqual("".join(encode_line("ˈæ n ɚ k ˌɪ z ə m")), "anerkEz@m")

    def test_roundtrip_including_single_phone_and_long_repeated_runs(self):
        for size in (1, 2, 3, 20, 80, 320, 4096):
            for prob in (.001, .15, .5, .99):
                for mean in (.1, 3, 20, 999):
                    units = ["aa", "tS", "a", "N"] * size
                    units = units[:size]
                    pair = make_pair(units, np.random.default_rng(size), prob, mean)
                    self.assertEqual(reconstruct(*pair), "".join(units))

    def test_wrong_mask_settings(self):
        for prob, mean in [(0, 1), (1, 1), (.5, 0), (.5, -5)]:
            with self.assertRaises(ValueError):
                make_pair(["a"], np.random.default_rng(0), prob, mean)

    def test_reject_broken_pairs(self):
        for target in ("", "<extra_id_0>x", "x<extra_id_0>y<extra_id_1>",
                       "<extra_id_0><extra_id_1>", "<extra_id_0>x<extra_id_2>"):
            with self.assertRaises(ValueError):
                reconstruct("x<extra_id_0>", target)
        with self.assertRaises(ValueError):
            reconstruct("<extra_id_1>", "<extra_id_1>hi<extra_id_2>")

    def test_fixtures_and_byT5_limits(self):
        for prefix, size in [("example", 35), ("example2", 18)]:
            base = Path(__file__).parent / "example"
            examples = (base / f"{prefix}.txt").read_text(encoding="utf-8").splitlines()
            path = base / f"{prefix}_out_t5.csv"
            with redirect_stdout(StringIO()):
                self.assertEqual(check_csv(path, 1024, 200), size)
            self.assertEqual([reconstruct(*pair) for pair in read_pairs(path)],
                             ["".join(encode_line(row)) for row in examples])
            with self.assertRaisesRegex(ValueError, "Row 1"):
                check_csv(path, 1, 1)

    def test_same_seed_across_workers_and_both_option_names(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            source = Path(tmp) / "data.txt"
            source.write_text("h ə l oʊ\n\nk k k k k\na\n", encoding="utf-8")
            files = [Path(tmp) / f"{i}.csv" for i in [1, 2]]
            for i, flag in enumerate(["--mask_prob", "--total_mask_prob"]):
                main(["--data", str(source), "--worker", str(i + 1), "--seed", "9",
                      flag, ".35", "--output_name", str(files[i])])
            self.assertEqual(files[0].read_bytes(), files[1].read_bytes())
            self.assertEqual(len(list(read_pairs(files[0]))), 3)

    def test_does_not_clobber_input_or_partial_output(self):
        with TemporaryDirectory() as tmp, redirect_stderr(StringIO()):
            src = Path(tmp) / "data.txt"
            dest = Path(tmp) / "pairs.csv"
            original = "a b c\n<extra_id_0>\n"
            src.write_text(original)
            dest.write_text("keep")
            for target, options in [(src, ["--overwrite"]), (dest, []), (dest, ["--overwrite"])]:
                with self.assertRaises(SystemExit):
                    main(["--data", str(src), "--output_name", str(target)] + options)
            self.assertEqual(src.read_text(), original)
            self.assertEqual(dest.read_text(), "keep")
            self.assertEqual(len(list(Path(tmp).iterdir())), 2)


if __name__ == "__main__":
    unittest.main()
