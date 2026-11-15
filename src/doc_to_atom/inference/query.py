from __future__ import annotations

import torch

from doc_to_atom.compiler.memory import MemoryBank
from doc_to_atom.composer.model import MemoryComposer
from doc_to_atom.encoder.shared import SharedAtomQueryEncoder
from doc_to_atom.encoder.tokenization import tokenize_query
from doc_to_atom.injection.lora import DynamicLoRAInjector
from doc_to_atom.router.model import TwoStageRouter
from doc_to_atom.inference.answer_format import build_qa_prompt, generate_short_answer
from doc_to_atom.inference.atom_text import AtomTextReader


class QueryEngine:
    def __init__(
        self,
        model,
        tokenizer,
        encoder: SharedAtomQueryEncoder,
        router: TwoStageRouter,
        composer: MemoryComposer,
        injector: DynamicLoRAInjector,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.encoder = encoder
        self.router = router
        self.composer = composer
        self.injector = injector

    @torch.no_grad()
    def answer(
        self, query: str, bank: MemoryBank, top_k: int = 8, max_new_tokens: int = 128,
        *, reader_mode: str = "compiled", max_atom_tokens: int = 96,
    ) -> dict:
        if reader_mode not in {"compiled", "atom_text"}:
            raise ValueError("reader_mode must be compiled or atom_text")
        query_encoded = tokenize_query(
            self.tokenizer, query, next(self.model.parameters()).device,
        )
        generation_prompt = build_qa_prompt(query)
        query_embedding = self.encoder.encode_queries(**query_encoded)
        routed = self.router(query_embedding, bank.keys, bank.atoms or [], query, top_k)
        candidate_scores = routed.candidate_final_scores
        ranked_indices = routed.stage1_indices[torch.argsort(candidate_scores, descending=True)]
        selected_atom_ids = [
            (bank.atoms or [])[i].atom_id for i in routed.selected_indices.tolist()
        ]
        if reader_mode == "atom_text":
            generation = AtomTextReader(self.model, self.tokenizer, self.injector).answer(
                query, bank.atoms or [], selected_atom_ids,
                max_atom_tokens=max_atom_tokens, max_new_tokens=max_new_tokens,
            )
            adapter_norm = 0.0
        else:
            composed = self.composer(bank, routed.selected_indices, routed.routing_weights)
            with self.injector.activate(composed):
                generation = generate_short_answer(
                    self.model, self.tokenizer, generation_prompt, max_new_tokens=max_new_tokens
                )
            adapter_norm = float(composed.adapter_norm())
        return {
            **generation,
            "reader_mode": reader_mode,
            "evidence_mode": "token_context" if reader_mode == "atom_text" else "parameter_memory",
            "compiled_memory_used": reader_mode == "compiled",
            "null_weight_applied_to_generation": reader_mode == "compiled",
            "selected_atom_ids": selected_atom_ids,
            "ranked_atom_ids": [(bank.atoms or [])[i].atom_id for i in ranked_indices.tolist()],
            "stage1_scores": routed.stage1_scores.tolist(),
            "reranker_scores": routed.reranker_scores.tolist(),
            "metadata_biases": routed.metadata_biases.tolist(),
            "routing_weights": routed.routing_weights.tolist(),
            "no_memory_weight": float(routed.no_memory_weight),
            "composed_adapter_norm": adapter_norm,
        }
