"""Explicit token-evidence reader; not a parameter-memory implementation."""
from __future__ import annotations

from collections.abc import Sequence

import torch

from doc_to_atom.atomization.models import Atom
from doc_to_atom.inference.answer_format import build_qa_prompt, generate_short_answer


def selected_atom_context(
    atoms: Sequence[Atom], atom_ids: list[str], *,
    tokenizer=None, max_atom_tokens: int | None = None,
) -> str:
    """Read selected content in selection order, without questions or labels."""
    if not atom_ids or len(set(atom_ids)) != len(atom_ids):
        raise ValueError("select a nonempty, unique list of atom IDs")
    if max_atom_tokens is not None and (max_atom_tokens < 1 or tokenizer is None):
        raise ValueError("positive max_atom_tokens requires a tokenizer")
    by_id = {a.atom_id: a for a in atoms}
    if len(by_id) != len(atoms):
        raise ValueError("atom bank contains duplicate IDs")
    missing = set(atom_ids)-by_id.keys()
    if missing:
        raise ValueError(f"selected atom IDs are absent: {sorted(missing)}")
    texts = []
    for atom_id in atom_ids:
        content = by_id[atom_id].content
        if max_atom_tokens is not None:
            ids = tokenizer(
                content, truncation=True, max_length=max_atom_tokens,
            )["input_ids"]
            content = tokenizer.decode(ids, skip_special_tokens=True)
        texts.append(content)
    return "\n\n".join(texts)


class AtomTextReader:
    """Read explicitly selected atoms with the base LM and no active adapter.

    The caller supplies selection; this class neither retrieves nor uses gold
    labels. It is an opt-in control/fallback, never an automatic substitution
    for compiled memory. The caller must keep the base model in eval mode.
    """

    def __init__(self, model, tokenizer, injector):
        self.model = model
        self.tokenizer = tokenizer
        self.injector = injector

    @torch.inference_mode()
    def answer(
        self, question: str, atoms: Sequence[Atom], selected_atom_ids: list[str], *,
        max_atom_tokens: int | None = 96, max_new_tokens: int = 128,
    ) -> dict:
        if self.injector._active.get() is not None:
            raise RuntimeError("atom-text reader requires no active compiled memory")
        if self.model.training:
            raise RuntimeError("atom-text reader requires model.eval()")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        context = selected_atom_context(
            atoms, selected_atom_ids, tokenizer=self.tokenizer, max_atom_tokens=max_atom_tokens,
        )
        generated = generate_short_answer(
            self.model, self.tokenizer, build_qa_prompt(question, context=context),
            max_new_tokens=max_new_tokens,
        )
        return {
            **generated,
            "reader_protocol": "selected_atom_text_v1",
            "reader_mode": "atom_text",
            "evidence_mode": "token_context",
            "compiled_memory_used": False,
            "selected_atom_ids": list(selected_atom_ids),
            "max_atom_tokens": max_atom_tokens,
            "context_token_count": len(self.tokenizer(context, add_special_tokens=False)["input_ids"]),
        }
