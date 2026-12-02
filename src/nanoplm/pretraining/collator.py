"""Sequence-packing, MLM and causal-LM collators for varlen flash attention.

Key classes:
    ``DataCollatorWithFlattening`` -- production packing collator. Flattens inputs for flash-attention.
    ``ProtDataCollatorForLM`` -- standard padding-based MLM collator used for masking.
    ``ProtDataCollatorForCausalLM`` -- padding-based next-token collator for the decoder.
"""

import hashlib
import logging
import math
import torch
from dataclasses import dataclass
from typing import Iterable, Optional, List, Any, Dict, Union
from transformers import DataCollatorForLanguageModeling

logger = logging.getLogger(__name__)


def mlm_masking_kwargs_from_config(cfg) -> Dict[str, Any]:
    return {
        "masking_strategy": getattr(cfg, "mlm_masking_strategy", "token"),
        "span_mean_length": getattr(cfg, "mlm_span_mean_length", 3.0),
        "span_max_length": getattr(cfg, "mlm_span_max_length", 10),
    }


def _eval_or_train(cfg, eval_name: str, train_name: str, default):
    """Eval-side masking setting, falling back to the training one.

    Every eval_* key defaults to None, which means "same as training" and
    preserves the old behaviour for anyone not setting them.
    """
    value = getattr(cfg, eval_name, None)
    return getattr(cfg, train_name, default) if value is None else value


def eval_masking_kwargs_from_config(cfg) -> Dict[str, Any]:
    """Masking settings for the EVAL collator.

    Held separate from training on purpose. The eval collator used to inherit
    mlm_probability and the 80/10/10 split straight from training, which means
    an arm trained at 15% masking was also *scored* at 15% while the base was
    scored at 30%. Those are different tasks and their losses are not
    comparable, so any ablation on the masking recipe was uninterpretable.

    Pin these in the config and every arm is scored on the same task.
    """
    return {
        "mlm_probability": _eval_or_train(
            cfg, "eval_mlm_probability", "mlm_probability", 0.15
        ),
        "mask_token_probability": _eval_or_train(
            cfg, "eval_mask_replace_prob", "mask_replace_prob", 0.8
        ),
        "random_token_probability": _eval_or_train(
            cfg, "eval_random_token_prob", "random_token_prob", 0.1
        ),
        "keep_probability": _eval_or_train(
            cfg, "eval_keep_probability", "keep_probability", 0.1
        ),
        "masking_strategy": _eval_or_train(
            cfg, "eval_mlm_masking_strategy", "mlm_masking_strategy", "token"
        ),
        "span_mean_length": getattr(cfg, "mlm_span_mean_length", 3.0),
        "span_max_length": getattr(cfg, "mlm_span_max_length", 10),
    }


# -------------------------------------------------------------------- #
#  ProtDataCollatorForLM -- padding-based MLM collator
# -------------------------------------------------------------------- #


class ProtDataCollatorForLM(DataCollatorForLanguageModeling):
    """Protein-aware MLM collator.

    - Custom (mask, random, keep) proportions.
    - Random replacements drawn from standard amino acids by default, or all
      non-special tokens in legacy mode.
    - Never masks at padding (``attention_mask == 0``).
    - Supports independent token masking or BERT-style contiguous span masking.
    """

    def __init__(
        self,
        tokenizer,
        mlm_probability: float = 0.15,
        mask_token_probability: float = 0.80,
        random_token_probability: float = 0.10,
        keep_probability: float = 0.10,
        *,
        standard_amino_acids_only: bool = True,
        extra_excluded_token_ids: Optional[Iterable[int]] = None,
        masking_strategy: str = "token",
        span_mean_length: float = 3.0,
        span_max_length: int = 10,
        deterministic_seed: Optional[int] = None,
        **kwargs,
    ):
        super().__init__(
            tokenizer=tokenizer, mlm=True, mlm_probability=mlm_probability, **kwargs,
        )

        masking_strategy = str(masking_strategy).strip().lower()
        if masking_strategy not in {"token", "span"}:
            raise ValueError(
                "masking_strategy must be one of: token, span "
                f"(got {masking_strategy!r})"
            )
        span_mean_length = float(span_mean_length)
        if span_mean_length <= 0:
            raise ValueError(
                f"span_mean_length must be > 0, got {span_mean_length}"
            )
        span_max_length = int(span_max_length)
        if span_max_length < 1:
            raise ValueError(
                f"span_max_length must be >= 1, got {span_max_length}"
            )
        self.masking_strategy = masking_strategy
        self.span_mean_length = span_mean_length
        self.span_max_length = span_max_length
        self.deterministic_seed = (
            None if deterministic_seed is None else int(deterministic_seed)
        )

        total = mask_token_probability + random_token_probability + keep_probability
        self.p_mask = mask_token_probability / total
        self.p_rand = random_token_probability / total
        self.p_keep = keep_probability / total

        if getattr(self.tokenizer, "mask_token_id", None) is None:
            raise ValueError("Tokenizer must define a mask_token_id for MLM.")

        standard_aa_ids = getattr(self.tokenizer, "STANDARD_AA_TOKEN_IDS", None)
        standard_amino_acids_only = bool(standard_amino_acids_only)
        excluded_token_ids = set(extra_excluded_token_ids or ())
        if standard_amino_acids_only:
            excluded_token_ids.update(
                getattr(self.tokenizer, "NON_STANDARD_AA_TOKEN_IDS", ()) or ()
            )

        if standard_amino_acids_only and standard_aa_ids is not None:
            allowed = sorted(standard_aa_ids)
        else:
            vocab_ids = list(self.tokenizer.get_vocab().values())
            special_ids = set(getattr(self.tokenizer, "all_special_ids", []) or [])
            special_ids.add(self.tokenizer.mask_token_id)
            special_ids.update(excluded_token_ids)
            allowed = [tid for tid in vocab_ids if tid not in special_ids]
        if not allowed:
            raise ValueError(
                "No allowable token ids for random replacement after exclusions."
            )
        self.allowed_random_token_ids = torch.tensor(allowed, dtype=torch.long)
        self.standard_amino_acids_only = standard_amino_acids_only
        self._excluded_token_ids = frozenset(excluded_token_ids)

    def _sample_span_length(
        self, device: torch.device, generator: Optional[torch.Generator] = None
    ) -> int:
        if self.span_max_length <= 1 or self.span_mean_length <= 1.0:
            return 1

        p = min(1.0, 1.0 / self.span_mean_length)
        if p >= 1.0:
            return 1

        u = float(torch.rand((), device=device, generator=generator).item())
        u = min(max(u, 1e-12), 1.0 - 1e-12)
        length = math.ceil(math.log1p(-u) / math.log1p(-p))
        return max(1, min(self.span_max_length, int(length)))

    def _generator(self, inputs: torch.Tensor) -> Optional[torch.Generator]:
        """Per-batch RNG seeded from the batch's own content, or None.

        Returns None unless deterministic_seed is set, in which case callers
        keep using global RNG exactly as before.

        The seed is a hash of the whole padded batch's token ids, NOT a call
        counter, so the masks are stable across runs and dataloader worker
        counts for the same eval loader and world size, and independent of how
        much global RNG training has consumed. They depend on batch
        composition: the same sequence batched with different neighbours, in a
        different row, or padded to another length gets a different mask.
        Without it every eval draws fresh masks, so eval loss carries mask
        noise on top of the model differences we are trying to measure.

        Call this BEFORE mutating inputs: torch_mask_tokens writes into it.
        """
        if self.deterministic_seed is None:
            return None
        digest = hashlib.blake2b(
            inputs.detach().to("cpu", torch.int64).numpy().tobytes(),
            digest_size=8,
        ).digest()
        seed = self.deterministic_seed ^ int.from_bytes(digest, "little")
        gen = torch.Generator(device=inputs.device)
        gen.manual_seed(seed % (2**63 - 1))
        return gen

    def _sample_span_mask(
        self, candidate_mask: torch.Tensor, generator: Optional[torch.Generator] = None
    ) -> torch.Tensor:
        masked_indices = torch.zeros_like(candidate_mask, dtype=torch.bool)
        mlm_probability = float(self.mlm_probability)
        if mlm_probability <= 0.0:
            return masked_indices

        for row_idx in range(candidate_mask.size(0)):
            eligible = candidate_mask[row_idx]
            n_eligible = int(eligible.sum().item())
            if n_eligible == 0:
                continue
            if mlm_probability >= 1.0:
                masked_indices[row_idx] = eligible
                continue

            expected = mlm_probability * n_eligible
            target = int(math.floor(expected))
            if float(
                torch.rand((), device=candidate_mask.device, generator=generator).item()
            ) < (expected - target):
                target += 1
            target = max(0, min(n_eligible, target))
            if target == 0:
                continue

            selected = masked_indices[row_idx]
            selected_count = 0
            while selected_count < target:
                remaining = torch.nonzero(eligible & ~selected, as_tuple=False).flatten()
                if remaining.numel() == 0:
                    break

                start = int(
                    remaining[
                        torch.randint(
                            low=0,
                            high=remaining.numel(),
                            size=(1,),
                            device=candidate_mask.device,
                            generator=generator,
                        ).item()
                    ].item()
                )
                span_len = self._sample_span_length(candidate_mask.device, generator)
                for pos in range(start, candidate_mask.size(1)):
                    if not bool(eligible[pos].item()) or bool(selected[pos].item()):
                        break
                    selected[pos] = True
                    selected_count += 1
                    if selected_count >= target or (pos - start + 1) >= span_len:
                        break

        return masked_indices

    def torch_mask_tokens(
        self, inputs: torch.Tensor, special_tokens_mask: Optional[torch.Tensor] = None,
    ):
        """Mirrors HF logic but uses custom p_mask/p_rand/p_keep and a restricted random pool."""
        labels = inputs.clone()
        generator = self._generator(inputs)

        probability_matrix = torch.full(
            labels.shape, self.mlm_probability, device=inputs.device,
        )

        if special_tokens_mask is None:
            special_tokens_mask = [
                self.tokenizer.get_special_tokens_mask(
                    val.tolist(), already_has_special_tokens=True,
                )
                for val in labels
            ]
            special_tokens_mask = torch.tensor(
                special_tokens_mask, dtype=torch.bool, device=inputs.device,
            )

        probability_matrix.masked_fill_(special_tokens_mask, value=0.0)

        if self.masking_strategy == "span":
            masked_indices = self._sample_span_mask(~special_tokens_mask, generator)
        else:
            masked_indices = torch.bernoulli(
                probability_matrix, generator=generator
            ).to(torch.bool)
        labels[~masked_indices] = -100

        if masked_indices.any():
            dice = torch.rand(
                size=inputs.shape, device=inputs.device, generator=generator
            )

            mask_choice = (dice < self.p_mask) & masked_indices
            rand_choice = (
                (dice >= self.p_mask)
                & (dice < self.p_mask + self.p_rand)
                & masked_indices
            )

            inputs[mask_choice] = self.tokenizer.mask_token_id

            if rand_choice.any():
                pool = self.allowed_random_token_ids.to(inputs.device)
                n = rand_choice.sum().item()
                idxs = torch.randint(
                    low=0, high=pool.numel(), size=(n,), device=inputs.device,
                    generator=generator,
                )
                inputs[rand_choice] = pool[idxs]

        return inputs, labels

    def __call__(self, examples: List[dict]):
        batch = self.tokenizer.pad(
            examples,
            padding=True,
            return_tensors=self.return_tensors,
            pad_to_multiple_of=self.pad_to_multiple_of,
        )

        batch["input_ids"] = batch["input_ids"].long()
        if "token_type_ids" in batch:
            batch["token_type_ids"] = batch["token_type_ids"].long()
        batch["attention_mask"] = batch["attention_mask"].long()

        input_ids = batch["input_ids"]

        if "special_tokens_mask" in batch:
            special = batch["special_tokens_mask"].bool()
        else:
            special = [
                self.tokenizer.get_special_tokens_mask(
                    v.tolist(), already_has_special_tokens=True,
                )
                for v in input_ids
            ]
            special = torch.tensor(special, dtype=torch.bool, device=input_ids.device)

        if "attention_mask" in batch:
            special |= ~batch["attention_mask"].bool()

        if self._excluded_token_ids:
            for tid in self._excluded_token_ids:
                special |= (input_ids == tid)

        inputs, labels = self.torch_mask_tokens(input_ids, special_tokens_mask=special)
        batch["input_ids"] = inputs
        batch["labels"] = labels

        return batch


class ProtDataCollatorForCausalLM:
    """Next-token (decoder) collator.

    A shard row is ``r1 .. rn </s>``. The collator turns it into::

        input_ids = <s> r1 .. rn
        labels    = r1 .. rn </s>

    so the labels are already aligned with the logits (the model does no
    shift), every residue and the end of the sequence are predicted, and the
    row keeps its length: token packing and its budgets need no change.
    Padding gets label -100. ``DataCollatorWithFlattening`` can wrap it.
    """

    def __init__(self, tokenizer, pad_to_multiple_of: Optional[int] = None):
        if getattr(tokenizer, "padding_side", "right") != "right":
            raise ValueError("ProtDataCollatorForCausalLM needs right padding.")
        bos = tokenizer.convert_tokens_to_ids("<s>")
        if bos is None or bos == tokenizer.unk_token_id:
            raise ValueError("The tokenizer has no <s> token to start a sequence with.")
        self.tokenizer = tokenizer
        self.bos_token_id = int(bos)
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, examples: List[dict]) -> Dict[str, torch.Tensor]:
        batch = self.tokenizer.pad(
            examples,
            padding=True,
            return_tensors="pt",
            pad_to_multiple_of=self.pad_to_multiple_of,
        )
        tokens = batch["input_ids"].long()
        attention_mask = batch["attention_mask"].long()
        padding = attention_mask == 0

        labels = tokens.masked_fill(padding, -100)
        input_ids = tokens.roll(1, dims=1)
        input_ids[:, 0] = self.bos_token_id
        input_ids = input_ids.masked_fill(padding, self.tokenizer.pad_token_id)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


# -------------------------------------------------------------------- #
#  DataCollatorWithFlattening -- production collator
# -------------------------------------------------------------------- #


@dataclass
class DataCollatorWithFlattening:
    """Data collator that wraps a DataCollatorForLanguageModeling and flattens inputs for flash-attention.

    This collator enables efficient training on batches containing variable-length sequences, by first flattening
    (packing) multiple input sequences into a single contiguous tensor without padding between sequences. Then, it
    applies masked language modeling (MLM) masking using the provided DataCollatorForLanguageModeling instance.

    The collator also generates metadata required for Flash Attention or context-parallel attention:
      - `cu_seqlens` tensors, denoting cumulative sequence lengths so that sequence boundaries
        within the packed tensor are known during attention computation.
    """

    collator: DataCollatorForLanguageModeling
    return_position_ids: bool = False
    fixed_tokens_per_batch: int | None = None
    seq_count_buckets: list[int] | None = None
    max_seqlen_buckets: list[int] | None = None
    pad_to_multiple_of: int | None = None
    pad_sequences_to_be_divisible_by: int | None = None
    separator_id: int | None = None

    def __post_init__(self):
        """Ensure padding options are not used together."""
        if (
            self.pad_sequences_to_be_divisible_by is not None
            and self.pad_to_multiple_of is not None
        ):
            raise ValueError(
                "pad_sequences_to_be_divisible_by and pad_to_multiple_of cannot be used together"
            )
        if self.fixed_tokens_per_batch is not None:
            self.fixed_tokens_per_batch = int(self.fixed_tokens_per_batch)
            if self.fixed_tokens_per_batch <= 0:
                raise ValueError("fixed_tokens_per_batch must be > 0")
            if self.pad_to_multiple_of is not None:
                raise ValueError(
                    "fixed_tokens_per_batch and pad_to_multiple_of cannot be used together"
                )
        if self.seq_count_buckets is not None:
            buckets = sorted({int(x) for x in self.seq_count_buckets if int(x) > 0})
            if not buckets:
                raise ValueError("seq_count_buckets must contain at least one positive value")
            self.seq_count_buckets = buckets
        if self.max_seqlen_buckets is not None:
            buckets = sorted({int(x) for x in self.max_seqlen_buckets if int(x) > 0})
            if not buckets:
                raise ValueError("max_seqlen_buckets must contain at least one positive value")
            self.max_seqlen_buckets = buckets

    def __call__(self, features, return_tensors=None):
        """Process a batch of variable-length sequences for Flash Attention with MLM.

        This method performs the following steps:
        1. Flattens multiple sequences into a single packed tensor with Flash Attention metadata
        2. Applies MLM masking by delegating to the underlying collator
        3. Optionally pads to a multiple of a specified number
        """
        # 1. Perform masking with the underlying collator (padding locally to apply mask)
        # Note: We rely on the collator to handle tokenization/masking.
        bshd_batch = self.collator(features)

        # 2. Create the flattened batch structure and compute cu_seqlens based on effective lengths
        #    Wait, we need to be careful. The collator pads the batch. We want the UNPADDED lengths
        #    for cu_seqlens. But we also want the MASKED input_ids.
        #
        #    Strategy:
        #    - Use bshd_batch['attention_mask'] to identify valid tokens.
        #    - Select valid tokens from bshd_batch['input_ids'] (which are masked).
        #    - Select valid tokens from bshd_batch['labels'].
        
        mask = bshd_batch["attention_mask"].bool()
        
        # Flattened tensors (only valid tokens)
        flat_input_ids = bshd_batch["input_ids"][mask]
        flat_labels = bshd_batch["labels"][mask]
        
        # Reconstruct sample lengths from the mask (sum-rows)
        # bshd_batch is [Batch, MaxSeqLen]
        # lengths is [Batch]
        seq_lengths = mask.sum(dim=1).to(torch.int32)
        
        # Verify
        assert flat_input_ids.numel() == seq_lengths.sum().item()

        # Build packet batch
        packed_batch = {}
        packed_batch["input_ids"] = flat_input_ids
        packed_batch["labels"] = flat_labels
        
        # Compute cu_seqlens
        cu_seqlens = torch.zeros(len(seq_lengths) + 1, dtype=torch.int32, device=flat_input_ids.device)
        cu_seqlens[1:] = torch.cumsum(seq_lengths, dim=0)
        
        packed_batch["cu_seqlens"] = cu_seqlens
        packed_batch["max_seqlen"] = seq_lengths.max().item() if len(seq_lengths) > 0 else 0
        # A 0-d TENSOR, not a Python int: _move_batch_to_device only moves
        # tensors, so an int survives to the forward and gets turned into a
        # CUDA tensor there -- a blocking H2D copy from pageable memory, i.e.
        # one cudaStreamSynchronize per micro-step. As a tensor it rides the
        # pinned non_blocking path with the rest of the batch.
        packed_batch["num_valid_tokens"] = torch.tensor(
            flat_input_ids.numel(), dtype=torch.long
        )

        if self.return_position_ids:
             # position_ids [0..len-1] for each sequence, concatenated
             # We can generate this easily
             position_ids_list = [
                 torch.arange(int(slen.item()), device=flat_input_ids.device)
                 for slen in seq_lengths
             ]
             packed_batch["position_ids"] = torch.cat(position_ids_list)

        if self.fixed_tokens_per_batch is not None:
            packed_batch = self._pad_batch_to_fixed_tokens(packed_batch)
        elif self.pad_to_multiple_of is not None:
            packed_batch = self._pad_batch_to_multiple_of(packed_batch)

        if self.max_seqlen_buckets is not None:
            packed_batch["max_seqlen"] = _bucket_ceiling(
                int(packed_batch["max_seqlen"]),
                self.max_seqlen_buckets,
                name="max_seqlen",
            )

        if self.seq_count_buckets is not None and "cu_seqlens" in packed_batch:
            num_seq = int(packed_batch["cu_seqlens"].numel() - 1)
            bucketed_num_seq = _bucket_ceiling(
                num_seq,
                self.seq_count_buckets,
                name="num_sequences",
            )
            target_cu_entries = bucketed_num_seq + 1
            packed_batch["cu_seqlens"] = _pad_cu_seqlens_entries(
                packed_batch["cu_seqlens"],
                target_entries=target_cu_entries,
            )

        return packed_batch

    def _pad_batch_to_multiple_of(self, batch):
        """Add a mock sequence to make the total number of tokens divisible by pad_to_multiple_of."""
        pad_token_id = self.collator.tokenizer.pad_token_id
        if not isinstance(pad_token_id, int):
            pad_token_id = 0

        assert self.pad_to_multiple_of is not None

        return _pt_pad_to_multiple_of(
            batch,
            self.pad_to_multiple_of,
            token_pad=pad_token_id,
            label_pad=-100,
        )

    def _pad_batch_to_fixed_tokens(self, batch):
        """Pad batch to exactly fixed_tokens_per_batch with a trailing dummy sequence."""
        pad_token_id = self.collator.tokenizer.pad_token_id
        if not isinstance(pad_token_id, int):
            pad_token_id = 0

        assert self.fixed_tokens_per_batch is not None
        return _pt_pad_to_fixed_tokens(
            batch,
            fixed_tokens=self.fixed_tokens_per_batch,
            token_pad=pad_token_id,
            label_pad=-100,
        )


def build_power_of_two_buckets(max_value: int, min_power_of_two: int = 32) -> list[int]:
    """Build ascending bucket edges with powers-of-two plus an exact max_value tail."""
    max_value = int(max_value)
    min_power_of_two = int(min_power_of_two)
    if max_value <= 0:
        raise ValueError("max_value must be > 0")
    if min_power_of_two <= 0:
        raise ValueError("min_power_of_two must be > 0")

    buckets: list[int] = []
    bucket = 1
    while bucket < min_power_of_two:
        bucket <<= 1
    while bucket < max_value:
        buckets.append(bucket)
        bucket <<= 1
    if not buckets or buckets[-1] != max_value:
        buckets.append(max_value)
    return buckets


def _bucket_ceiling(value: int, buckets: list[int], name: str) -> int:
    """Return first bucket >= value or raise if out of range."""
    for bucket in buckets:
        if value <= bucket:
            return bucket
    raise ValueError(
        f"{name}={value} exceeds configured bucket max={buckets[-1]}. "
        "Increase bucket ranges."
    )


def _pad_cu_seqlens_entries(cu_seqlens: torch.Tensor, target_entries: int) -> torch.Tensor:
    """Right-pad cu_seqlens with repeated terminal value to target length."""
    target_entries = int(target_entries)
    if target_entries <= 0:
        raise ValueError("target_entries must be > 0")
    if cu_seqlens.numel() > target_entries:
        raise ValueError(
            f"cu_seqlens has {cu_seqlens.numel()} entries, target_entries={target_entries}"
        )
    if cu_seqlens.numel() == target_entries:
        return cu_seqlens
    pad_n = target_entries - cu_seqlens.numel()
    pad = cu_seqlens[-1].repeat(pad_n)
    return torch.cat([cu_seqlens, pad], dim=0)


def _pt_pad_to_multiple_of(batch: Dict[str, Any], pad_to_multiple_of: int, token_pad: int, label_pad: int):
    """Pad a batch to a multiple of pad_to_multiple_of."""
    total_tokens = batch["input_ids"].numel()
    remainder = (-total_tokens) % pad_to_multiple_of

    if remainder == 0:
        return batch

    # Check device
    device = batch["input_ids"].device

    # Extend input_ids
    batch["input_ids"] = torch.cat(
        [batch["input_ids"], torch.full((remainder,), token_pad, dtype=batch["input_ids"].dtype, device=device)], dim=0
    )

    # Extend labels
    if "labels" in batch:
        batch["labels"] = torch.cat(
            [batch["labels"], torch.full((remainder,), label_pad, dtype=batch["labels"].dtype, device=device)], dim=0
        )

    # Handling cu_seqlens with padding in flattened batch:
    # Option 1: Treat padding as a new dummy sequence.
    # Option 2: Append to the last sequence (messy for attention).
    # Option 3: Do nothing to cu_seqlens if Flash Attention implementation ignores trailing tokens not in cu_seqlens ranges.
    #
    # ESM2 adds a new entry to cu_seq_lens.
    
    if "cu_seqlens" in batch:
        current_cu = batch["cu_seqlens"]
        # Add a new "sequence" for the padding
        new_end = current_cu[-1] + remainder
        batch["cu_seqlens"] = torch.cat([current_cu, new_end.unsqueeze(0)])
    
    if "position_ids" in batch:
        # Extend position ids for padding (usually 0 or continue?)
        # ESM2 uses arange(remainder)
        batch["position_ids"] = torch.cat(
            [batch["position_ids"], torch.arange(remainder, dtype=batch["position_ids"].dtype, device=device)], dim=0
        )

    if "max_seqlen" in batch:
        batch["max_seqlen"] = max(int(batch["max_seqlen"]), int(remainder))
        
    return batch


def _pt_pad_to_fixed_tokens(
    batch: Dict[str, Any],
    fixed_tokens: int,
    token_pad: int,
    label_pad: int,
):
    """Pad a flattened batch to exactly fixed_tokens."""
    fixed_tokens = int(fixed_tokens)
    if fixed_tokens <= 0:
        raise ValueError("fixed_tokens must be > 0")

    total_tokens = batch["input_ids"].numel()
    if total_tokens > fixed_tokens:
        raise ValueError(
            f"Packed batch has {total_tokens} tokens but fixed_tokens={fixed_tokens}. "
            "Reduce packing size or enable sample splitting."
        )
    remainder = fixed_tokens - total_tokens
    if remainder == 0:
        return batch

    device = batch["input_ids"].device
    batch["input_ids"] = torch.cat(
        [
            batch["input_ids"],
            torch.full((remainder,), token_pad, dtype=batch["input_ids"].dtype, device=device),
        ],
        dim=0,
    )

    if "labels" in batch:
        batch["labels"] = torch.cat(
            [
                batch["labels"],
                torch.full((remainder,), label_pad, dtype=batch["labels"].dtype, device=device),
            ],
            dim=0,
        )

    if "cu_seqlens" in batch:
        current_cu = batch["cu_seqlens"]
        new_end = current_cu[-1] + remainder
        batch["cu_seqlens"] = torch.cat([current_cu, new_end.unsqueeze(0)])

    if "position_ids" in batch:
        batch["position_ids"] = torch.cat(
            [
                batch["position_ids"],
                torch.arange(remainder, dtype=batch["position_ids"].dtype, device=device),
            ],
            dim=0,
        )

    if "max_seqlen" in batch:
        batch["max_seqlen"] = max(int(batch["max_seqlen"]), int(remainder))

    return batch
