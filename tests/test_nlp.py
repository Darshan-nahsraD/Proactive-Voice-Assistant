"""Fast tests by default. Run python -m tests.test_nlp --benchmark for real scores."""

import os
import sys
import tempfile
import unittest
from pathlib import Path

from src.memory import Memory
from src.nlp import NLP, _positive_index, sensitive


class TextTests(unittest.TestCase):
    def test_labels(self):
        self.assertEqual(_positive_index({0: "Actionable", 1: "Other"}, "actionable"), 0)
        self.assertEqual(_positive_index({0: "LABEL_0", 1: "LABEL_1"}, "contextable"), 1)
        with self.assertRaises(ValueError):
            _positive_index({0: "cat", 1: "dog"}, "contextable")

    def test_segmentation_and_fallback(self):
        nlp = NLP({"light": True})
        results = nlp.classify("Hello! My favourite sport is hockey. Hmm, okay. Explain gradient descent.")
        self.assertEqual([(x.respond, x.remember) for x in results],
                         [(True, False), (False, True), (False, False), (True, False)])
        self.assertTrue(nlp.classify("Which college do I study at?")[0].respond)
        self.assertFalse(nlp.classify("Tell me where I work")[0].remember)
        self.assertFalse(nlp.classify("Do not save this. I work in Delhi.")[1].remember)
        self.assertFalse(nlp.classify("Don't remember that I like tea.")[0].remember)

    def test_independent_thresholds(self):
        nlp = NLP({"action_threshold": 0.65, "context_threshold": 0.88})
        both = nlp._route("My dog needs exercise.", 0.7, 0.9)
        self.assertTrue(both.respond and both.remember)
        neither = nlp._route("My dog needs exercise.", 0.6, 0.84)
        self.assertFalse(neither.respond or neither.remember)
        self.assertTrue(nlp._route("Can you hear me?", 0.01, 0.01).respond)
        self.assertFalse(nlp._route("Hmm, okay.", 0.99, 0.99).respond)

    def test_conversation_and_noise(self):
        nlp = NLP({"light": True})
        for text in ("Indian Institute of Technology Delhi.", "Encoder and decoder.", "Overfitting.", "Mumbai",
                     "I had a long day today.", "That is interesting.", "I'm sorry."):
            result, = nlp.classify(text)
            self.assertTrue(result.chat and not result.respond, text)
        for text in ("Hmm, okay.", "Hmm, okay so.", "and", "for", "You", "so yeah", "it is"):
            self.assertFalse(any(d.chat or d.respond for d in nlp.classify(text)), text)
        self.assertTrue(nlp.classify("In which college I study.")[0].respond)
        self.assertFalse(nlp._route("I had a long day today.", 0, 1).remember)

    def test_secrets(self):
        for text in ("My password is abc.", "My API_KEY is abc.", "OTP 9876", "sk-" + "x" * 20,
                     "my pin is 8888", "My private key starts with 1234.", "my access token is foo"):
            self.assertTrue(sensitive(text))
            self.assertEqual(NLP({"light": True}).classify(text), [])
            self.assertFalse(Memory({"light": True}).add(text))

    def _memory_test(self, light):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "memory.json"
            config = {"light": light, "memory_path": path}
            store = Memory(config)
            self.assertEqual(store.search("anything"), [])
            self.assertTrue(store.add("I study at IIT Delhi."))
            self.assertFalse(store.add("i study at IIT Delhi"))
            self.assertEqual(path.stat().st_mode & 0o077, 0)
            restored = Memory(config)
            self.assertEqual(restored.search("Which college do I study at?"), ["I study at IIT Delhi."])
            self.assertTrue(restored.add("My favourite sport is hockey."))
            self.assertEqual(restored.search("What is my favorite sport?")[0], "My favourite sport is hockey.")
            restored.clear()
            self.assertEqual(restored.search("sport"), [])
            self.assertFalse(path.exists())

    def test_local_storage(self):
        self._memory_test(True)

    @unittest.skipUnless(os.getenv("RUN_MODEL_TESTS") == "1", "Requires downloaded MiniLM")
    def test_embeddings(self):
        self._memory_test(False)

    @unittest.skipUnless(os.getenv("RUN_MODEL_TESTS") == "1", "Requires downloaded spaCy and MobileBERT")
    def test_models(self):
        nlp = NLP({})
        results = nlp.classify("I study at IIT Delhi. Explain gradient descent. Hmm, okay.")
        self.assertEqual(len(results), 3)
        self.assertTrue(results[0].remember)
        self.assertTrue(results[1].respond)
        self.assertFalse(results[2].respond)
        for result in results:
            self.assertTrue(0 <= result.action_score <= 1 and 0 <= result.context_score <= 1)
        self.assertGreater(results[1].action_score, results[2].action_score)
        self.assertGreater(results[0].context_score, results[2].context_score)


# Hand-labelled smoke set. Action means command/request. Context means a
# personal fact worth persisting, a narrower target than general conversation.
SAMPLES = [
    ("Explain gradient descent.", 1, 0),
    ("Schedule a meeting tomorrow at 3 PM.", 1, 0),
    ("Please check the weather in Mumbai.", 1, 0),
    ("Calculate 42 times 7.", 1, 0),
    ("Reschedule my meeting to noon.", 1, 0),
    ("Find a good book on statistics.", 1, 0),
    ("Remember that I work in finance.", 1, 1),
    ("I prefer tea, please suggest a new blend.", 1, 1),
    ("My favourite sport is hockey.", 0, 1),
    ("I study at IIT Delhi.", 0, 1),
    ("I live in Pune.", 0, 1),
    ("My dog is named Lily.", 0, 1),
    ("I am allergic to peanuts.", 0, 1),
    ("Hmm, okay.", 0, 0),
    ("Hello!", 0, 0),
    ("The sky is blue.", 0, 0),
]


def benchmark():
    import torch

    torch.set_num_threads(2)
    nlp = NLP({})
    data = []
    for text, action, context in SAMPLES:
        result, = nlp.classify(text)
        print(f"{result.action_score:.4f} {result.context_score:.4f}  {text}")
        data.append(((result.action_score >= nlp.action_threshold, action),
                     (result.context_score >= nlp.context_threshold, context)))
    for kind, pairs in zip(("actionable", "contextable"), zip(*data)):
        tp = sum(p and y for p, y in pairs)
        fp = sum(p and not y for p, y in pairs)
        fn = sum(not p and y for p, y in pairs)
        print(f"{kind}: n={len(pairs)} TP={tp} FP={fp} FN={fn} "
              f"precision={tp/max(tp+fp, 1):.3f} recall={tp/max(tp+fn, 1):.3f} "
              f"F1={2*tp/max(2*tp+fp+fn, 1):.3f}")


if __name__ == "__main__":
    if "--benchmark" in sys.argv:
        benchmark()
    else:
        unittest.main()
