"""Pretraining objectives: what a run trains the model to predict.

The training loop (``pure_pipeline.run_pure_pretraining``) is shared. An
objective owns the parts that differ between the encoder and decoder pipelines:

- the collators that build train and eval batches (packing wraps the train one)
- which kind of model it can train (bidirectional or causal attention)
- what it logs about itself at startup

Its ``name`` is saved in every checkpoint's ``training_state.json``, so resume
and eval can refuse a checkpoint trained with another objective.

To add an objective, subclass ``PretrainObjective`` and add it to ``OBJECTIVES``.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar, Union

from nanoplm.pretraining.collator import (
    ProtDataCollatorForCausalLM,
    ProtDataCollatorForLM,
    eval_masking_kwargs_from_config,
    mlm_masking_kwargs_from_config,
)
from nanoplm.utils.logger import logger

# Checkpoints written before objectives were recorded are all masked LM.
_LEGACY_OBJECTIVE = "mlm"


class PretrainObjective(ABC):
    name: ClassVar[str]
    # True when the model must use causal attention.
    causal: ClassVar[bool]
    # PretrainingConfig fields only this objective reads. Another objective's
    # pipeline refuses them, so a setting is never silently ignored.
    config_keys: ClassVar[frozenset[str]] = frozenset()

    def foreign_config_keys(self, keys) -> list[str]:
        """The keys in ``keys`` that belong to another objective."""
        others = set()
        for cls in OBJECTIVES.values():
            if cls.name != self.name:
                others |= cls.config_keys
        return sorted(set(keys) & others)

    @abstractmethod
    def train_collator(self, tokenizer, cfg):
        """Padded collator for training batches. Packing wraps it."""

    @abstractmethod
    def eval_collator(self, tokenizer, cfg):
        """Padded collator for eval batches."""

    def log_setup(self, cfg) -> None:
        """Log what this objective will do with ``cfg``."""

    def check_model(self, model) -> None:
        if bool(getattr(model.config, "is_causal", False)) != self.causal:
            want = "causal" if self.causal else "bidirectional"
            raise ValueError(
                f"The {self.name} objective needs a model with {want} attention, "
                f"got {type(model).__name__}."
            )


class MaskedLMObjective(PretrainObjective):
    """Encoder: predict masked residues from both sides."""

    name = "mlm"
    causal = False
    config_keys = frozenset({
        "mlm_probability",
        "mask_replace_prob",
        "random_token_prob",
        "keep_probability",
        "mlm_masking_strategy",
        "mlm_span_mean_length",
        "mlm_span_max_length",
        "mlm_standard_amino_acids_only",
        "eval_mlm_probability",
        "eval_mask_replace_prob",
        "eval_random_token_prob",
        "eval_keep_probability",
        "eval_mlm_masking_strategy",
        "eval_mask_seed",
    })

    @staticmethod
    def _token_policy(tokenizer, cfg) -> dict:
        standard_only = bool(getattr(cfg, "mlm_standard_amino_acids_only", True))
        return dict(
            standard_amino_acids_only=standard_only,
            extra_excluded_token_ids=(
                getattr(tokenizer, "NON_STANDARD_AA_TOKEN_IDS", None)
                if standard_only
                else None
            ),
        )

    def train_collator(self, tokenizer, cfg):
        return ProtDataCollatorForLM(
            tokenizer=tokenizer,
            mlm_probability=cfg.mlm_probability,
            mask_token_probability=cfg.mask_replace_prob,
            random_token_probability=cfg.random_token_prob,
            keep_probability=cfg.keep_probability,
            **self._token_policy(tokenizer, cfg),
            **mlm_masking_kwargs_from_config(cfg),
        )

    def eval_collator(self, tokenizer, cfg):
        # Eval masking is deliberately NOT the training masking. See
        # eval_masking_kwargs_from_config: scoring an arm on the task it was
        # trained on makes masking-recipe arms incomparable to the base.
        return ProtDataCollatorForLM(
            tokenizer=tokenizer,
            deterministic_seed=getattr(cfg, "eval_mask_seed", None),
            **self._token_policy(tokenizer, cfg),
            **eval_masking_kwargs_from_config(cfg),
        )

    def log_setup(self, cfg) -> None:
        token_policy = (
            "standard amino acids only"
            if bool(getattr(cfg, "mlm_standard_amino_acids_only", True))
            else "legacy all non-special tokens"
        )
        logger.info("MLM token policy: %s", token_policy)
        if getattr(cfg, "mlm_masking_strategy", "token") == "span":
            logger.info(
                "MLM masking strategy: span (mean_length=%s, max_length=%s, token_policy=%s)",
                cfg.mlm_span_mean_length,
                cfg.mlm_span_max_length,
                token_policy,
            )
        else:
            logger.info("MLM masking strategy: token")


class CausalLMObjective(PretrainObjective):
    """Decoder: predict each token from the ones before it."""

    name = "clm"
    causal = True

    def train_collator(self, tokenizer, cfg):
        return ProtDataCollatorForCausalLM(tokenizer)

    def eval_collator(self, tokenizer, cfg):
        return ProtDataCollatorForCausalLM(tokenizer)

    def log_setup(self, cfg) -> None:
        logger.info("Objective: causal LM (next-token prediction, <s> prepended)")


OBJECTIVES: dict[str, type[PretrainObjective]] = {
    cls.name: cls for cls in (MaskedLMObjective, CausalLMObjective)
}


def objective_for_model(model) -> PretrainObjective:
    """The default objective for a model: causal LM for a decoder, else MLM."""
    if bool(getattr(model.config, "is_causal", False)):
        return CausalLMObjective()
    return MaskedLMObjective()


def checkpoint_objective(checkpoint_dir: Union[str, Path]) -> str:
    """The objective a checkpoint was trained with (``"mlm"`` for old ones)."""
    path = Path(checkpoint_dir) / "training_state.json"
    if not path.exists():
        return _LEGACY_OBJECTIVE
    state = json.loads(path.read_text(encoding="utf-8"))
    return str(state.get("objective", _LEGACY_OBJECTIVE))


def check_checkpoint_objective(checkpoint_dir: Union[str, Path], expected: str) -> None:
    """Refuse a checkpoint trained with an objective other than ``expected``."""
    found = checkpoint_objective(checkpoint_dir)
    if found != expected:
        raise ValueError(
            f"{checkpoint_dir} was trained with the {found!r} objective, not "
            f"{expected!r}. An encoder (mlm) and a decoder (clm) checkpoint "
            "cannot be swapped."
        )
