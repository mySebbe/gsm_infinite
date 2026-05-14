import importlib.util
import tempfile
import unittest
from pathlib import Path


def load_preprocess_module():
    module_path = Path(__file__).resolve().parents[1] / "gsm-infinite" / "preprocess.py"
    spec = importlib.util.spec_from_file_location("preprocess", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PreprocessTests(unittest.TestCase):
    def test_parse_length_supports_numeric_and_suffixes(self):
        preprocess = load_preprocess_module()

        self.assertEqual(preprocess.parse_length("0"), 0)
        self.assertEqual(preprocess.parse_length("8000"), 8000)
        self.assertEqual(preprocess.parse_length("8k"), 8000)
        self.assertEqual(preprocess.parse_length("8K"), 8000)
        self.assertEqual(preprocess.parse_length("1m"), 1000000)

    def test_process_results_accepts_compact_length_suffix(self):
        preprocess = load_preprocess_module()
        with tempfile.TemporaryDirectory() as temp_dir:
            results_dir = Path(temp_dir) / "results"
            results_dir.mkdir()
            (results_dir / "result_symbolic_demo-model.txt").write_text(
                "length: 8k, op: 1, acc: 0.5\n"
                "length: 16000, N: 2, acc: 0.75, num_examples: 4, template: demo, mode: normal\n",
                encoding="utf-8",
            )

            df = preprocess.process_results(str(results_dir))

        self.assertEqual(df["length"].tolist(), [8000, 16000])
        self.assertEqual(df["N"].tolist(), [1, 2])
        self.assertEqual(df["accuracy"].tolist(), [0.5, 0.75])
        self.assertEqual(df.loc[1, "num_examples"], 4)
        self.assertEqual(df.loc[1, "template"], "demo")
        self.assertEqual(df.loc[1, "mode"], "normal")


if __name__ == "__main__":
    unittest.main()
