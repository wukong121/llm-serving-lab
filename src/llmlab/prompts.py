"""Tokenizer-exact prompt construction.

Input lengths are counted with the target model's tokenizer *after* applying the
chat template, i.e. the same token sequence the server will prefill.
"""

from __future__ import annotations

import random
import re
from functools import cached_property
from typing import Any

from transformers import AutoTokenizer

_WORD = re.compile(r"^[a-z]{3,10}$")


class Tokenizer:
    def __init__(self, model: str, revision: str | None = None, disable_thinking: bool = True):
        self.model = model
        self.revision = revision
        self.disable_thinking = disable_thinking
        self.tok = AutoTokenizer.from_pretrained(model, revision=revision)

    def count_text(self, text: str) -> int:
        return len(self.tok.encode(text, add_special_tokens=False))

    def chat_ids(self, messages: list[dict[str, str]]) -> list[int]:
        kwargs: dict[str, Any] = {"add_generation_prompt": True, "tokenize": True}
        if self.disable_thinking:
            kwargs["enable_thinking"] = False
        out = self.tok.apply_chat_template(messages, **kwargs)
        if isinstance(out, dict) or hasattr(out, "input_ids"):  # BatchEncoding in newer versions
            out = out["input_ids"]
        return list(out)

    def count_chat(self, messages: list[dict[str, str]]) -> int:
        return len(self.chat_ids(messages))

    @cached_property
    def word_pool(self) -> list[str]:
        """Lowercase alphabetic words that are a single token when preceded by a space."""
        words = set()
        for tid in range(min(self.tok.vocab_size, 150_000)):
            s = self.tok.decode([tid])
            if s.startswith(" ") and _WORD.match(s[1:]):
                words.add(s[1:])
        return sorted(words)

    def random_text(self, n_tokens: int, rng: random.Random) -> str:
        """Random word text of exactly `n_tokens` tokens (no special tokens)."""
        if n_tokens <= 0:
            return ""
        pool = self.word_pool
        text = " ".join(rng.choice(pool) for _ in range(n_tokens + 8))
        ids = self.tok.encode(text, add_special_tokens=False)[:n_tokens]
        text = self.tok.decode(ids)
        # decode→encode is not always identity at the cut point; nudge until exact
        for _ in range(8):
            n = self.count_text(text)
            if n == n_tokens:
                break
            if n > n_tokens:
                text = text.rsplit(" ", 1)[0]
            else:
                text += " " + rng.choice(pool)
        return text

    def user_prompt(self, n_input_tokens: int, rng: random.Random, system: str | None = None):
        """Messages whose templated length is `n_input_tokens` (±1 at the cut point)."""
        base: list[dict[str, str]] = []
        if system:
            base.append({"role": "system", "content": system})
        overhead = self.count_chat([*base, {"role": "user", "content": ""}])
        body = self.random_text(max(1, n_input_tokens - overhead), rng)
        messages = [*base, {"role": "user", "content": body}]
        return messages, self.count_chat(messages)
