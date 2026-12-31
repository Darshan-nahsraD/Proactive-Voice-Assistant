"""Sentence-level local inference. Run classify() in a worker thread."""

import re
import threading
from dataclasses import dataclass


_SECRET = re.compile(
    r"\b(?:pass[ _-]?(?:word|code|phrase)s?|pwd|secret|credentials?|pin|otp|"
    r"(?:api|private|access|signing|client)[ _-]?keys?|(?:auth|bearer|access|refresh)[ _-]?token|"
    r"token(?=\s*(?:is\b|=|:))|bearer|(?:credit|debit) card|cvv|social security|ssn|"
    r"verification code|recovery (?:code|phrase)|seed phrase|one[ -]?time code)\b|"
    r"\b(?:sk-|hf_|gh[pousr]_|github_pat_|xox[bpars]-|AKIA|AIza|eyJ)[\w.-]{8,}|"
    r"(?:\d[ -]?){13,19}|\b[A-Za-z0-9+/_=-]{32,}\b|://[^ /]+:[^ /]+@",
    re.I,
)


def sensitive(text: str) -> bool:
    """Conservative filter for common typed and spoken secrets, not a guarantee."""
    return bool(_SECRET.search(text))


@dataclass(frozen=True)
class Decision:
    text: str
    respond: bool
    remember: bool
    action_score: float
    context_score: float
    chat: bool = False  # Not a request, but something a person would react to


_FILLER = re.compile(r"(?:(?:uh+|um+|hm+|mm+|ah+|oh|ok(?:ay)?|alright|yeah|yep|right|fine|well|sure|you know)\b\W*)+", re.I)
_DIRECT = re.compile(
    r"^(?:in|at|on|for|from|to|by|with) (?:which|what|whose|whom)\b|"
    r"^(?:(?:okay|ok|well|so)[, ]+)?(?:hey|hello|hi|good (?:morning|evening|afternoon)|"
    r"thank(?:s| you)|bye|please|who|what|where|when|why|which|how|do|does|did|am|"
    r"is|are|will|would|should|could|can|have|has|was|were|tell|explain|calculate|"
    r"compute|solve|add|subtract|multiply|divide|search|find|help|read|show|give|"
    r"schedule|book|arrange|move|reschedule|update|cancel|delete|check|list|create|"
    r"weather|forecast|(?:the )?(?:time|temperature) (?:of|in|at)|look up|remind|remember|summari[zs]e|write|translate|describe|"
    r"let's|i (?:need help|would like|want you))\b|"
    r"^[\d(][\d. ()]*(?:[+*/^%-]|plus|minus|times|divided by)", re.I,
)
# Words that say nothing alone. Noise is often transcribed as one of these.
_EMPTY = set("a an and are as at be but by can could did do for from had has have he her him his i i'm if in is it it's "
             "its just like me my no not now of on or our she so some than that the their them then there they this to "
             "too up us was we were what will with would you your thanks bye "
             "ah alright fine hm hmm mm oh ok okay right sure uh um umm well yeah yep yes".split())
_PERSONAL = re.compile(r"\b(?:my|i|i'm|i've|we|our)\b", re.I)
_FACT = re.compile(
    r"\b(?:my (?:[\w'-]+ ){1,4}(?:is|are|was|were|lives?|works?|likes?)\b|"
    r"i (?:study|work|live|like|love|hate|prefer|play|attend|speak|enjoy|own|have|grew up|was born)\b|"
    r"i(?:'m| am) (?:a |an |from |allergic|called|based))", re.I,
)
# Said about the moment, not worth keeping. The published classifier scores these near 1.0.
_PASSING = re.compile(
    r"\bi(?:'m| am| was) (?:(?:so|very|really|just|not|a bit|quite|all|still) )*(?:sorry|ok(?:ay)?|fine|good|great|well|"
    r"sure|tired|hungry|bored|busy|sad|happy|confused|ready|done|back|here|asking|saying|talking|trying|waiting|"
    r"listening)\b(?! (?:at|with|in)\b)|"
    r"\bi (?:said|say|ask(?:ed)?|mean|meant|guess|told|understand|(?:see|know)(?= that| this|[.,!]|$)|"
    r"(?:didn't|don't|did not|do not|can't|cannot|couldn't) (?:know|understand|mean|ask|say|think|hear|get|remember)|"
    r"want to (?:know|ask|see|hear|check)|wanted to (?:know|ask|see|hear|check))\b|\bmy (?:bad|mistake|question)\b|"
    r"\b(?:today|tomorrow|yesterday|tonight|right now|this (?:morning|afternoon|evening|week)|last night)\b", re.I)
_OPT_OUT = re.compile(r"\b(?:do not|don['’]t|never|stop) (?:remember|stor|sav|record)|\bforget\b", re.I)


def says_nothing(text: str) -> bool:
    """Filler or stray words only."""
    return not any(w not in _EMPTY and len(w) > 2 for w in re.findall(r"[^\W_][\w'-]*", text.lower()))


def direct_request(text: str) -> bool:
    """Whether the words start a new request, rather than finish the previous one."""
    tail = re.match(r"(?:the )?(?:time|temperature|weather|forecast)\b", text, re.I)
    return len(text.split()) >= 3 and not tail and bool(_DIRECT.search(text))


def _positive_index(labels: dict, kind: str) -> int:
    names = {int(k): v.lower() for k, v in labels.items()}
    if set(names) == {0, 1} and list(names.values()).count(kind) == 1:
        return next(i for i in names if names[i] == kind)
    if names == {0: "label_0", 1: "label_1"} and kind in {"actionable", "contextable"}:
        # Neither published config includes label names. Both of the author's
        # src/gating_classifiers/<kind>_classifier.py modules use 1 as positive.
        return 1
    raise ValueError(f"Unsupported {kind} label mapping: {labels!r}")


class _Classifier:
    def __init__(self, kind):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        repo = f"pranjal-pravesh/mobilebert-finetuned-{kind}"
        self.tokenizer = AutoTokenizer.from_pretrained(repo, local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            repo, local_files_only=True, use_safetensors=True, trust_remote_code=False
        ).eval()
        self.positive = _positive_index(self.model.config.id2label, kind)

    def scores(self, sentences):
        import torch

        scores = []
        with torch.inference_mode():
            for start in range(0, len(sentences), 8):
                tokens = self.tokenizer(sentences[start:start + 8], padding=True, truncation=True,
                                        max_length=128, return_tensors="pt")
                logits = self.model(**tokens).logits
                scores.extend(logits.softmax(-1)[:, self.positive].tolist())
        return scores


class NLP:
    def __init__(self, config: dict):
        self.light = config.get("light", False)
        self.action_threshold = config.get("action_threshold", 0.75)
        self.context_threshold = config.get("context_threshold", 0.75)
        self._lock = threading.Lock()
        self._models = None
        self._segmenter = None

    def _split(self, text):
        if self.light:
            return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        if self._segmenter is None:
            import spacy

            # senter has its own encoder. Avoid the unrelated full parsing stack.
            self._segmenter = spacy.load(
                "en_core_web_sm",
                exclude=["tok2vec", "ner", "parser", "tagger", "lemmatizer", "attribute_ruler"],
            )
            self._segmenter.enable_pipe("senter")
        return [s.text.strip() for s in self._segmenter(text).sents if s.text.strip()]

    def classify(self, text: str) -> list[Decision]:
        if not text.strip() or sensitive(text):
            return []
        with self._lock:
            sentences = self._split(text.strip())
            opt_out = bool(_OPT_OUT.search(text))
            if self.light:
                # No model probabilities available in rule-only mode.
                return [self._route(s, 0.0, 0.0, opt_out) for s in sentences]
            if self._models is None:
                self._models = (_Classifier("actionable"), _Classifier("contextable"))
            actions, contexts = (model.scores(sentences) for model in self._models)
        return [self._route(*row, opt_out) for row in zip(sentences, actions, contexts, strict=True)]

    def _route(self, text, action, context, opt_out=False):
        lower = text.lower().replace("’", "'")
        filler = _FILLER.fullmatch(lower) or not re.search(r"\w", lower)
        direct = "?" in lower or bool(_DIRECT.search(lower))
        explicit = lower.startswith(("remember ", "please remember ")) and "?" not in lower
        # A command alone is not a personal fact, even at high confidence.
        fact = bool(_FACT.search(lower))
        remember = (
            not filler and not opt_out and len(text) <= 500
            and (explicit or (not direct and not _PASSING.search(lower) and _PERSONAL.search(lower)
                              and (fact or context >= self.context_threshold)))
        )
        words = [w for w in re.findall(r"[^\W_][\w'-]*", lower) if w not in _EMPTY and len(w) > 2]
        # One stray word, often background speech, is not a request by itself.
        respond = not filler and (direct or (action >= self.action_threshold and words and len(lower.split()) > 1))
        chat = not filler and not respond and (len(words) > 1 or any(len(w) > 3 for w in words))
        return Decision(text, bool(respond), bool(remember), action, context, chat)
