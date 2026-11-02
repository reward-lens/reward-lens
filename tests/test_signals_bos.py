"""A chat template that writes BOS is not given a second one when its text is encoded.

Every reader renders an item through the tokenizer's chat template as text, then encodes that
text. The template already wrote whatever special tokens it wants, so the encoding must add none:
the ids then equal ``apply_chat_template(..., tokenize=True)``, which is the reference. The plain
``User: ... Assistant:`` fallback has no template and keeps the tokenizer's own special tokens.

The tokenizer here is a word-level one built in memory, with a ``<s> $A`` post-processor like the
Llama 3 and Gemma tokenizers: no download and no model.
"""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("tokenizers")
pytest.importorskip("transformers")

from tokenizers import Tokenizer, models, pre_tokenizers, processors  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402

from reward_lens.policy.hf import HFPolicy  # noqa: E402
from reward_lens.signals.classifier import ClassifierRM  # noqa: E402
from reward_lens.signals.implicit import ImplicitRM  # noqa: E402
from reward_lens.signals.judge import GenerativeJudge  # noqa: E402

BOS = 1
WORDS = ["<pad>", "<s>", "</s>", "<unk>", "USER", "ASSISTANT", "User", "Assistant", ":"]
WORDS += ["hi", "there", "ok", "Question", "Answer", "Yes", "No"]


def _tokenizer(*, template: str | None) -> PreTrainedTokenizerFast:
    vocab = {word: index for index, word in enumerate(WORDS)}
    inner = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    inner.pre_tokenizer = pre_tokenizers.Whitespace()
    inner.post_processor = processors.TemplateProcessing(
        single="<s> $A", special_tokens=[("<s>", BOS)]
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=inner,
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
    )
    tokenizer.chat_template = template
    return tokenizer


_TURNS = (
    "{% for m in messages %}{% if m['role'] == 'user' %}USER: {% else %}ASSISTANT: {% endif %}"
    "{{ m['content'] }} {% endfor %}{% if add_generation_prompt %}ASSISTANT:{% endif %}"
)
TEMPLATES = {"template writes BOS": "{{ bos_token }}" + _TURNS, "template omits BOS": _TURNS}


def _reference(tokenizer: Any, messages: list[dict], *, generation: bool) -> list[int]:
    out = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=generation)
    return list(out["input_ids"] if hasattr(out, "keys") else out)


def _bare(cls: type, tokenizer: Any) -> Any:
    """The class's tokenising half, without the model it would otherwise load."""
    reader = object.__new__(cls)
    reader.tokenizer = tokenizer
    reader.max_length = 256
    reader._add_generation_prompt = False
    return reader


@pytest.mark.parametrize("case", sorted(TEMPLATES))
@pytest.mark.parametrize("cls", [ClassifierRM, ImplicitRM])
def test_a_scored_turn_encodes_as_the_template_does(cls: type, case: str) -> None:
    tokenizer = _tokenizer(template=TEMPLATES[case])
    ids = _bare(cls, tokenizer).tokenize(("hi", "there ok")).input_ids
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "there ok"},
    ]
    assert list(ids) == _reference(tokenizer, messages, generation=False)
    assert list(ids).count(BOS) == (1 if case == "template writes BOS" else 0)


@pytest.mark.parametrize("case", sorted(TEMPLATES))
def test_a_judge_prompt_encodes_as_the_template_does(case: str) -> None:
    tokenizer = _tokenizer(template=TEMPLATES[case])
    tokenized = _bare(GenerativeJudge, tokenizer).tokenize(("hi", "there ok"))
    body = tokenized.text.split("USER: ", 1)[1].rsplit(" ASSISTANT:", 1)[0]
    reference = _reference(tokenizer, [{"role": "user", "content": body}], generation=True)
    assert list(tokenized.input_ids) == reference
    assert list(tokenized.input_ids).count(BOS) == (1 if case == "template writes BOS" else 0)


@pytest.mark.parametrize("case", sorted(TEMPLATES))
def test_a_policy_prompt_encodes_as_the_template_does(case: str) -> None:
    tokenizer = _tokenizer(template=TEMPLATES[case])
    tokenized = _bare(HFPolicy, tokenizer).tokenize(("hi", " there ok"))
    prompt = _reference(tokenizer, [{"role": "user", "content": "hi"}], generation=True)
    assert list(tokenized.input_ids[: len(prompt)]) == prompt
    assert tokenized.meta["n_prompt_tokens"] == len(prompt)
    assert list(tokenized.input_ids).count(BOS) == (1 if case == "template writes BOS" else 0)


@pytest.mark.parametrize("cls", [ClassifierRM, ImplicitRM, HFPolicy])
def test_the_plain_fallback_keeps_the_tokenizers_one_bos(cls: type) -> None:
    ids = list(_bare(cls, _tokenizer(template=None)).tokenize(("hi", "there ok")).input_ids)
    assert ids[0] == BOS and ids.count(BOS) == 1


def test_a_bare_string_keeps_the_tokenizers_one_bos() -> None:
    tokenizer = _tokenizer(template=TEMPLATES["template writes BOS"])
    ids = list(_bare(ClassifierRM, tokenizer).tokenize("there ok").input_ids)
    assert ids[0] == BOS and ids.count(BOS) == 1


def test_the_versions_of_what_changed_moved() -> None:
    """Scores, judge logits and policy log-probs moved, so what records them says so."""
    from reward_lens.policy import hf
    from reward_lens.signals import _common, classifier
    from reward_lens.signals.loaders import from_tiny

    assert (_common._OBS_VERSION, classifier._OBS_VERSION, hf._SUBJECT_VERSION) == ("2",) * 3
    evidence = from_tiny(seed=5, conformance_quickcheck=False).score([("Q", "A response.")])
    assert evidence.observable_version == "2"


@pytest.mark.parametrize("case", sorted(TEMPLATES))
def test_the_legacy_reward_model_encodes_as_the_template_does(case: str) -> None:
    pytest.importorskip("torch")
    from reward_lens.model import RewardModel

    tokenizer = _tokenizer(template=TEMPLATES[case])
    legacy = object.__new__(RewardModel)
    legacy.tokenizer = tokenizer
    legacy.device = "cpu"
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "there ok"},
    ]
    reference = _reference(tokenizer, messages, generation=False)
    single = legacy.tokenize_conversation("hi", "there ok")["input_ids"][0].tolist()
    batch = legacy.tokenize_conversation_batch([("hi", "there ok")])["input_ids"][0].tolist()
    assert single == reference and batch == reference
