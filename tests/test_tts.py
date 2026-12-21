"""Voice-line prompt building and checks."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from h3mac_nodes import tts  # noqa: E402

SPEAKERS = ["a young woman in her mid-twenties", "a middle-aged man", "an old woman"]


class LinesTest(unittest.TestCase):
    def test_parse(self):
        lines = tts.parse_lines("S1: 早安。\n\n S2 (whispering)：小聲一點\n還是他在說\nS1: <d>[English] 好</d>")
        self.assertEqual([(ln["speaker"], ln["tone"], ln["text"]) for ln in lines],
                         [(1, "", "早安。"), (2, "whispering", "小聲一點"), (2, "", "還是他在說"), (1, "", "好")])

    def test_unlabelled_rows_start_with_s1(self):
        self.assertEqual(tts.parse_lines("hello")[0]["speaker"], 1)

    def test_limits(self):
        with self.assertRaisesRegex(tts.PromptError, "at most 3"):
            tts.parse_lines("S4: hi")
        with self.assertRaisesRegex(tts.PromptError, "no dialogue"):
            tts.parse_lines("\n  \nS1: <>")

    def test_prompt_keeps_words_verbatim(self):
        lines = tts.parse_lines("S1: 早安，今天天氣真好\nS2 (gently): 是啊。")
        p = tts.lines_prompt(lines, SPEAKERS, [2], "Mandarin", "a small kitchen")
        self.assertIn("<d>[Mandarin] 早安，今天天氣真好。</d>", p)
        self.assertIn("<Subject 2> (S2), gently, then answers, <d>[Mandarin] 是啊。</d>", p)
        self.assertIn("<Audio 1> is the voice-timbre reference for <Subject 2> (S2).", p)
        self.assertIn("[reference generation + audio reference]", p)
        for section in ("subject_definitions:", "summary:", "retention_analysis:", "detailed_description:",
                        "overall_soundscape:", "non_diegetic_music:"):
            self.assertIn(section, p)
        outside = tts.D_RE.sub("", p)
        self.assertIsNone(tts.CJK_RE.search(outside), "only the dialogue may be Chinese")
        tts.check_prompt(p)

    def test_english_end_punctuation(self):
        p = tts.lines_prompt(tts.parse_lines("S1: good morning"), SPEAKERS, [], "English")
        self.assertIn("<d>[English] good morning.</d>", p)
        self.assertIn("[reference generation] ", p)

    def test_descriptions_must_be_english(self):
        with self.assertRaisesRegex(tts.PromptError, "speaker_1 must be English"):
            tts.lines_prompt(tts.parse_lines("S1: 你好"), ["年輕女生"], [])
        with self.assertRaisesRegex(tts.PromptError, "tone of S1"):
            tts.lines_prompt(tts.parse_lines("S1 (小聲): 你好"), SPEAKERS, [])
        with self.assertRaisesRegex(tts.PromptError, "speaker_2 is empty"):
            tts.lines_prompt(tts.parse_lines("S2: 你好"), [SPEAKERS[0], ""], [])

    def test_language_checked(self):
        with self.assertRaises(tts.PromptError):
            tts.lines_prompt(tts.parse_lines("S1: hi"), SPEAKERS, [], "Klingon")


class FullPromptTest(unittest.TestCase):
    def test_needs_a_line(self):
        with self.assertRaisesRegex(tts.PromptError, "no spoken line"):
            tts.check_prompt("subject_definitions:\n<Subject 1> is a man.")
        with self.assertRaisesRegex(tts.PromptError, "empty"):
            tts.check_prompt("<d>[Mandarin]  </d>")
        with self.assertRaisesRegex(tts.PromptError, "without"):
            tts.check_prompt("<d>[Mandarin] 好</d> and <d>沒有語言</d>")
        self.assertEqual(tts.check_prompt("  x <d>[Mandarin] 好</d>  "), "x <d>[Mandarin] 好</d>")


if __name__ == "__main__":
    unittest.main()
