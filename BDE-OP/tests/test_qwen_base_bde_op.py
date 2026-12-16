"""Base task serialization must preserve the complete trace and supervise EOS."""
import os
from pathlib import Path
import unittest

from bde_op_quality import tokenize_checked
from qwen_common import BASE_TEMPLATE, load_tokenizer


class QwenBaseBdeOpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        default = Path(__file__).resolve().parents[1] / "Qwen2.5-3B"
        model = Path(os.environ.get("BDE_OP_BASE_TOKENIZER", default)).resolve()
        if not model.is_dir():
            raise unittest.SkipTest("Local Qwen2.5-3B tokenizer is not installed")
        cls.tokenizer = load_tokenizer(str(model))

    def test_training_and_generation_share_prefix_and_base_eos(self):
        tokenizer = self.tokenizer
        self.assertEqual(tokenizer.chat_template, BASE_TEMPLATE)
        for label, cause in [("normal", ""), ("anomalous", "approve request precedes receive request.")]:
            row = tokenize_checked(dict(trace="[approve request,receive request]", label=label, cause=cause), tokenizer, 2048)
            masked = sum(token == -100 for token in row["labels"])
            prompt = tokenizer.decode(row["input_ids"][:masked], skip_special_tokens=False)
            supervised = row["labels"][masked:]
            self.assertIn("[approve request,receive request]", prompt)
            self.assertTrue(prompt.endswith("Answer:\n"))
            self.assertIn(151643, supervised)
            self.assertIn("The trace is " + label, tokenizer.decode(supervised))
            self.assertNotIn("<|im_start|>", prompt)

    def test_instruct_template_is_retained_for_legacy_explicit_usage(self):
        default = Path(__file__).resolve().parents[1] / "Qwen2.5-3B-Instruct"
        model = Path(os.environ.get("BDE_OP_INSTRUCT_TOKENIZER", default)).resolve()
        if not model.is_dir():
            self.skipTest("Local Qwen2.5-3B-Instruct tokenizer is not installed")
        tokenizer = load_tokenizer(str(model))
        self.assertEqual(tokenizer.eos_token_id, 151645)
        self.assertNotEqual(tokenizer.chat_template, BASE_TEMPLATE)


if __name__ == "__main__":
    unittest.main()
