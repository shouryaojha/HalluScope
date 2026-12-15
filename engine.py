"""Qwen representations and greedy decoding with the research prompt and answer boundary."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

from prepare_model import DIRECTORY, REPO, REVISION, SHA256, SMALL, WEIGHT


MODEL_ID = REPO
MODEL_REVISION = REVISION
FEATURES_VERSION = "week6-combined-prompt-512-answer-mean-hs1-28-v1"
LAYERS = tuple(range(1, 29))  # Transformers hidden_states[0] is the embedding output.
HIDDEN_SIZE = 1536
RESEARCH_PREFIXES = (1, 2, 4, 8, 16, 32, 64, 128)
MAX_LENGTH = 512


def prompt_text(question: str) -> str:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Enter a question with at least one non-space character.")
    return f"Question: {question}\nAnswer:"


def _prefix_lengths(prefixes: Sequence[int]) -> tuple[int, ...]:
    lengths = tuple(prefixes)
    if not lengths or len(set(lengths)) != len(lengths) or any(
        not isinstance(k, (int, np.integer)) or k < 1 or k > 128 for k in lengths
    ):
        raise ValueError("Prefix lengths must be distinct integers from 1 to 128.")
    return lengths


def _local_checkpoint(directory: Path) -> None:
    marker = directory / "halluscope-source.json"
    message = "Run prepare_model.py to finish downloading and verifying the pinned Qwen checkpoint."
    if not marker.is_file():
        raise FileNotFoundError(message)
    manifest = json.loads(marker.read_text(encoding="utf-8"))
    if (manifest.get("model_id"), manifest.get("revision"), manifest.get("sha256")) != (
        MODEL_ID, MODEL_REVISION, SHA256
    ):
        raise ValueError(message)
    files = manifest["files"]
    for name in (*SMALL, WEIGHT):
        file = directory / name
        if name not in files or not file.is_file():
            raise FileNotFoundError(message)
        stat = file.stat()
        if (stat.st_size, stat.st_mtime_ns) != (files[name]["size"], files[name]["mtime_ns"]):
            raise ValueError(message)


@dataclass(frozen=True)
class TokenEvent:
    count: int
    token_id: int
    text: str
    features: np.ndarray | None
    end_reason: str | None = None
    final_prefix: int | None = None
    final_features: np.ndarray | None = None


@dataclass(frozen=True)
class _AnswerInput:
    input_ids: list[int]
    answer_start: int
    answer_ids: list[int]
    truncation_reason: str | None

    @property
    def analyzed_tokens(self) -> int:
        return len(self.input_ids) - self.answer_start


class QwenEngine:
    def __init__(self, device: str = "auto", model_dir: str | Path | None = None, dtype: str | None = None):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = str(torch.device(device))
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but PyTorch cannot access a CUDA device.")
        if self.device == "cpu":
            threads = int(os.environ.get("HALLUSCOPE_THREADS", min(6, os.cpu_count() or 1)))
            torch.set_num_threads(max(1, threads))
        self.dtype = dtype or os.environ.get("HALLUSCOPE_DTYPE") or (
            "float16" if self.device.startswith("cuda") else "bfloat16"
        )
        if self.dtype not in {"float32", "float16", "bfloat16"}:
            raise ValueError("HALLUSCOPE_DTYPE must be float32, float16 or bfloat16.")
        model_dir = model_dir or os.environ.get("HALLUSCOPE_MODEL_DIR")
        if model_dir is not None or DIRECTORY.exists():
            source = Path(model_dir) if model_dir is not None else DIRECTORY
            _local_checkpoint(source)
            options = {"local_files_only": True}
        else:
            # Colab can load the same immutable model directly from the Hub.
            source = MODEL_ID
            options = {"revision": MODEL_REVISION}
        self.tokenizer = AutoTokenizer.from_pretrained(source, **options)
        self.model = AutoModelForCausalLM.from_pretrained(
            source, torch_dtype=getattr(torch, self.dtype), use_safetensors=True, **options
        ).eval().to(self.device)
        cfg = self.model.config
        if (cfg.model_type, cfg.num_hidden_layers, cfg.hidden_size) != ("qwen2", 28, HIDDEN_SIZE):
            raise ValueError("The checkpoint configuration differs from the Qwen2.5-1.5B base model.")
        self.provenance = {
            "model_id": MODEL_ID, "revision": MODEL_REVISION, "features_version": FEATURES_VERSION,
            "device": self.device, "dtype": self.dtype, "torch_version": str(torch.__version__),
            "transformers_version": transformers.__version__,
        }

    def _encode(self, text: str) -> list[int]:
        return self.tokenizer(text, add_special_tokens=True, truncation=True, max_length=MAX_LENGTH)["input_ids"]

    def _answer_input(self, question: str, answer: str, cap: int) -> _AnswerInput:
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("Each supplied answer must contain at least one non-space character.")
        prompt = prompt_text(question)
        prompt_ids = self._encode(prompt)
        start = len(prompt_ids)
        if start >= MAX_LENGTH:
            raise ValueError("The question fills the 512-token research context. Shorten it to leave room for an answer.")
        # Week 6 tokenizes question and answer together and measures the boundary
        # with the prompt alone. Retain the full ID list only for counting and textual comparisons.
        ids = self.tokenizer(f"{prompt} {answer}", add_special_tokens=True, truncation=False, verbose=False)["input_ids"]
        answer_ids = ids[start:]
        if not answer_ids:
            raise ValueError("The supplied answer produced no answer tokens.")
        available = min(cap, MAX_LENGTH - start)
        reason = None
        if len(answer_ids) > available:
            reason = "context_limit" if MAX_LENGTH - start < cap else "probe_cap"
        return _AnswerInput(ids[:start + available], start, answer_ids, reason)

    def _pool_batch(self, inputs: Sequence[_AnswerInput], lengths: Sequence[int]) -> np.ndarray:
        torch = self.torch
        all_ids = [item.input_ids for item in inputs]
        width = max(map(len, all_ids))
        padded = [ids + [self.tokenizer.pad_token_id] * (width - len(ids)) for ids in all_ids]
        mask = [[1] * len(ids) + [0] * (width - len(ids)) for ids in all_ids]
        result = np.empty((len(inputs), len(lengths), len(LAYERS), HIDDEN_SIZE), dtype=np.float32)
        with torch.inference_mode():
            output = self.model.model(
                input_ids=torch.tensor(padded, device=self.device),
                attention_mask=torch.tensor(mask, device=self.device),
                use_cache=False, output_hidden_states=True, return_dict=True,
            )
            for row, item in enumerate(inputs):
                states = torch.stack([output.hidden_states[l][row, item.answer_start:len(item.input_ids)] for l in LAYERS])
                # As in the Week 6 sweep, short answers use all available answer tokens.
                steps = [min(k, states.shape[1]) for k in lengths]
                sums = states.cumsum(dim=1, dtype=torch.float32)
                means = torch.stack([sums[:, n - 1] / n for n in steps])
                result[row] = means.cpu().numpy()
        if not np.isfinite(result).all():
            raise FloatingPointError("The model returned a non-finite hidden state.")
        return result

    def extract_batch(self, rows: Sequence[tuple[str, str]], prefixes: Sequence[int]) -> np.ndarray:
        """Teacher-force labeled answers; return [row, prefix, transformer layer, hidden unit]."""
        lengths = _prefix_lengths(prefixes)
        if not rows:
            raise ValueError("Feature extraction requires at least one question and answer.")
        inputs = [self._answer_input(q, a, max(lengths)) for q, a in rows]
        return self._pool_batch(inputs, lengths)

    def compare_answers(self, question: str, answer_a: str, answer_b: str, bank) -> dict:
        """Score two supplied continuations in one causal forward pass on separate batch rows."""
        for field in ("model_id", "revision", "features_version"):
            if bank.metadata.get(field) != self.provenance[field]:
                raise ValueError(f"The training bundle and inference engine disagree on {field}.")
        lengths = _prefix_lengths(bank.prefixes)
        cap = max(lengths)
        inputs = [self._answer_input(question, a, cap) for a in (answer_a, answer_b)]
        a, b = inputs
        if a.input_ids[:a.answer_start] != b.input_ids[:b.answer_start]:
            raise ValueError("These openings change the tokenized question context. Rephrase one opening to compare the same prompt.")
        pooled = self._pool_batch(inputs, lengths)
        records = []
        for item, text, means in zip(inputs, (answer_a, answer_b), pooled):
            total = len(item.answer_ids)
            marks, endpoint = [], None
            for k, features in zip(lengths, means):
                # An off-grid completed short answer can use the trained longest cap's
                # min(k,T) rule. An off-grid interrupted prefix cannot use this endpoint.
                exact = k <= item.analyzed_tokens
                if not exact and not (k == cap and item.truncation_reason is None):
                    continue
                if not exact and total in lengths:
                    continue
                count = k if exact else total
                scores = bank.score(k, features).tolist()
                layer = bank.selected_layer(k)
                mark = {"k": count, "probe_k": k, "layer": layer, "scores": scores,
                        "risk": scores[layer - 1], "precompletion": count < total}
                if exact:
                    marks.append(mark)
                else:
                    endpoint = mark
            records.append({
                "answer": text, "total_tokens": total, "analyzed_tokens": item.analyzed_tokens,
                "truncation_reason": item.truncation_reason, "marks": marks, "endpoint": endpoint,
                "final": endpoint or marks[-1],
            })

        common = 0
        for token_a, token_b in zip(a.answer_ids, b.answer_ids):
            if token_a != token_b:
                break
            common += 1
        def decode(ids):
            return self.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        divergence = None
        if common < max(len(a.answer_ids), len(b.answer_ids)):
            divergence = {"position": common + 1, "within_analysis": True}
            for side, item in zip(("a", "b"), inputs):
                remaining = common < len(item.answer_ids)
                token_id = item.answer_ids[common] if remaining else None
                divergence[f"{side}_id"] = token_id
                divergence[f"{side}_text"] = decode([token_id]) if remaining else None
                divergence[f"{side}_token"] = self.tokenizer.convert_ids_to_tokens(token_id) if remaining else None
                if remaining and common >= item.analyzed_tokens:
                    divergence["within_analysis"] = False
        return {
            "a": records[0], "b": records[1], "common_prefix_tokens": common,
            "common_prefix_text": decode(a.answer_ids[:common]), "first_divergence": divergence,
        }

    def generate(
        self, question: str, max_tokens: int = 32, prefixes: Sequence[int] = RESEARCH_PREFIXES
    ) -> Iterator[TokenEvent]:
        """Yield each new token. Features at k describe the first k emitted answer tokens only."""
        checkpoints = set(_prefix_lengths(prefixes))
        if not isinstance(max_tokens, int) or not 1 <= max_tokens <= 128:
            raise ValueError("Choose a generation budget between 1 and 128 tokens.")
        ids = self._encode(prompt_text(question))
        budget = min(max_tokens, MAX_LENGTH - len(ids))
        if budget <= 0:
            raise ValueError("This question fills the 512-token research context. Shorten it to leave room for an answer.")
        torch = self.torch
        with torch.inference_mode():
            prompt = torch.tensor([ids], device=self.device)
            output = self.model.model(input_ids=prompt, use_cache=True, return_dict=True)
            # Project only the last hidden state, avoiding a vocabulary-sized tensor for every prompt token.
            next_id = self.model.lm_head(output.last_hidden_state[:, -1]).argmax(dim=-1)
            cache = output.past_key_values
            sums = torch.zeros((len(LAYERS), HIDDEN_SIZE), dtype=torch.float32, device=self.device)
        eos = self.model.generation_config.eos_token_id
        eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
        generated: list[int] = []
        token_id = next_id.item()
        for count in range(1, budget + 1):
            if token_id in eos_ids:
                return
            generated.append(token_id)
            with torch.inference_mode():
                # Forward the emitted token before reading its states. The prefill states belong to the question.
                output = self.model.model(
                    input_ids=next_id.reshape(1, 1), past_key_values=cache, use_cache=True,
                    output_hidden_states=True, return_dict=True,
                )
                cache = output.past_key_values
                sums.add_(torch.stack([output.hidden_states[l][0, -1] for l in LAYERS]))
                next_id = self.model.lm_head(output.last_hidden_state[:, -1]).argmax(dim=-1)
                following_id = next_id.item()
                end_reason = None
                if following_id in eos_ids:
                    end_reason = "eos"
                elif count == budget:
                    end_reason = "context_limit" if budget < max_tokens else "token_budget"
                # At natural EOS a short complete answer also matches the max-k training
                # rule mean(first min(k,T)). Never apply that rule to an unfinished prefix.
                capped_final = end_reason == "eos" and count not in checkpoints and count < max(checkpoints)
                mean = None
                if count in checkpoints or capped_final:
                    mean = (sums / count).cpu().numpy()
                    if not np.isfinite(mean).all():
                        raise FloatingPointError("The model returned a non-finite hidden state.")
            text = self.tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            yield TokenEvent(
                count=count, token_id=token_id, text=text, features=mean if count in checkpoints else None,
                end_reason=end_reason, final_prefix=max(checkpoints) if capped_final else None,
                final_features=mean if capped_final else None,
            )
            if end_reason is not None:
                return
            token_id = following_id
