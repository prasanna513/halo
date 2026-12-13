"""Assistant-turn-masked Offline GRPO launcher for multi-turn tool-use trajectories.

Wraps Halo 1.3.1's scripts/training/grpo/offline.py with AssistantMaskedOfflineGRPOTrainer, which
keeps completion_attention_mask intact so causal attention sees all SQL tool outputs while masking
the DAPO policy-gradient loss (and its token normalizer) strictly to assistant-generated turns.

Usage:
    torchrun --nproc_per_node=1 -m tender_gym.offline_grpo_train <config.yaml> [overrides...]
"""
from __future__ import annotations

import logging
from functools import partial

import torch

from halo.callbacks.generate_examples import GenerateExamplesCallback
from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.data.chat_render import render_chat_template
from halo.data.conversation import chat_template_kwargs, reject_image_content, template_column_kwargs
from halo.data.pipeline.coordinated_map import coordinated_map, resolve_map_num_proc
from halo.data.pipeline.prompt_completion import render_prompt_completions
from halo.data.pipeline.text_rows import prepare_generative_row
from halo.data.render_columns import render_column_checks_across_ranks
from halo.data.vlm_detection import reject_image_columns
from halo.entrypoints.data_setup import load_script_datasets, log_script_dataset_examples
from halo.entrypoints.model_setup import (
    apply_prompt_completion_window,
    default_padded_attn_implementation,
    load_export_processor,
    load_model_and_tokenizer,
    log_model_info,
)
from halo.entrypoints.script import (
    ScriptContext,
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    with_distributed_teardown,
)
from halo.model_loading.parallel.frozen_models import load_frozen_reference_model
from halo.model_loading.parallel.peft_setup import configure_adapter_training, wraps_in_peft_model
from halo.runtime.collectives import barrier
from halo.trainers.grpo.objective.offline_loss import offline_loss, offline_loss_normalizer
from halo.trainers.grpo.offline.offline_rules import reject_unsupported_reference_input, require_tokenizer
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer, REF_PER_TOKEN_LOGPS_COLUMN

logger = logging.getLogger(__name__)


def _find_subseq(seq: list[int], sub: list[int], pos: int) -> bool:
    n = len(sub)
    return n > 0 and pos + n <= len(seq) and seq[pos : pos + n] == sub


def build_assistant_turn_mask(
    completion_ids: torch.Tensor,
    completion_attention_mask: torch.Tensor,
    *,
    asst_start_seqs: list[list[int]],
    turn_end_ids: set[int],
    non_asst_start_ids: set[int],
) -> torch.Tensor:
    """Compute a [B, T] long mask (1 on assistant-generated tokens, 0 on tool/user/pad tokens).

    Token 0 of each completion starts inside the first assistant turn because the prompt was
    rendered with add_generation_prompt=True.
    """
    bsz, seq_len = completion_ids.shape
    ids_cpu = completion_ids.detach().cpu().tolist()
    attn_cpu = completion_attention_mask.detach().cpu().tolist()
    out = torch.zeros((bsz, seq_len), dtype=completion_attention_mask.dtype)

    for b in range(bsz):
        row = ids_cpu[b]
        att = attn_cpu[b]
        in_asst = True
        i = 0
        while i < seq_len:
            if not att[i]:
                i += 1
                continue
            tok = row[i]
            if not in_asst:
                matched = False
                for s in asst_start_seqs:
                    if _find_subseq(row, s, i):
                        # Skip header tokens (mask=0) and enter assistant content
                        i += len(s)
                        in_asst = True
                        matched = True
                        break
                if not matched:
                    i += 1
                continue
            # Inside an assistant turn: check if a non-assistant turn begins here
            if tok in non_asst_start_ids:
                in_asst = False
                i += 1
                continue
            out[b, i] = 1
            if tok in turn_end_ids:
                in_asst = False
            i += 1

    return out.to(device=completion_attention_mask.device)


class AssistantMaskedOfflineGRPOTrainer(OfflineGRPOTrainer):
    """OfflineGRPOTrainer that restricts policy-gradient loss to assistant turns in multi-turn completions."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        tok = require_tokenizer(self.processing_class)
        self._asst_start_seqs: list[list[int]] = []
        self._turn_end_ids: set[int] = set()
        self._non_asst_start_ids: set[int] = set()

        vocab = tok.get_vocab() if hasattr(tok, "get_vocab") else {}
        if "<|message_model|>" in vocab:
            # Inkling-2 / Inkling-2-Mini format
            self._asst_start_seqs.append(tok.encode("<|message_model|>", add_special_tokens=False))
            for t in ("<|content_model_end_sampling|>",):
                if t in vocab:
                    self._turn_end_ids.add(tok.convert_tokens_to_ids(t))
            for t in ("<|message_tool|>", "<|message_user|>", "<|message_system|>"):
                if t in vocab:
                    self._non_asst_start_ids.add(tok.convert_tokens_to_ids(t))
        elif "<|im_start|>" in vocab:
            # ChatML / Nemotron-3.5 / Qwen format
            for hdr in ("<|im_start|>assistant\n", "<|im_start|>assistant"):
                enc = tok.encode(hdr, add_special_tokens=False)
                if enc and enc not in self._asst_start_seqs:
                    self._asst_start_seqs.append(enc)
            if "<|im_end|>" in vocab:
                self._turn_end_ids.add(tok.convert_tokens_to_ids("<|im_end|>"))
        else:
            if tok.eos_token_id is not None:
                self._turn_end_ids.add(int(tok.eos_token_id))

        logger.info(
            "AssistantMaskedOfflineGRPOTrainer: start_seqs=%s turn_end_ids=%s non_asst_start_ids=%s",
            self._asst_start_seqs,
            sorted(self._turn_end_ids),
            sorted(self._non_asst_start_ids),
        )

    def _completion_loss_mask(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        if not self._asst_start_seqs and not self._non_asst_start_ids:
            return batch["completion_attention_mask"]
        mask = build_assistant_turn_mask(
            batch["completion_input_ids"],
            batch["completion_attention_mask"],
            asst_start_seqs=self._asst_start_seqs,
            turn_end_ids=self._turn_end_ids,
            non_asst_start_ids=self._non_asst_start_ids,
        )
        # Fallback to full completion mask for any row where masking would zero out everything
        empty = mask.sum(dim=1) == 0
        if empty.any():
            mask = torch.where(empty.unsqueeze(1), batch["completion_attention_mask"], mask)
        return mask

    def _loss_token_counts(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self._completion_loss_mask(batch).sum(dim=1, dtype=torch.float32)

    def _compute_loss_inner(self, model, inputs, normalizer=None):
        if self.parallelism_config.is_cp_mode:
            return self._compute_cp_loss_inner(model, inputs, normalizer)
        input_ids, attention_mask, logits_to_keep, vision_inputs = self._joined_rows(inputs)
        completion_mask = self._completion_loss_mask(inputs)
        advantages = inputs["advantage"]
        logps = self._get_per_token_logps(model, input_ids, attention_mask, logits_to_keep, vision_inputs)

        ref_logps = None
        if self.beta != 0.0:
            if self._precompute_reference:
                ref_logps = inputs.get(REF_PER_TOKEN_LOGPS_COLUMN)
                if ref_logps is None:
                    raise RuntimeError("Offline GRPO needs the checkpointed run-start reference on every row")
            else:
                with torch.no_grad(), self._reference_policy() as reference:
                    ref_logps = self._get_per_token_logps(
                        reference, input_ids, attention_mask, logits_to_keep, vision_inputs
                    )
        per_token_loss, sample_values = self._token_objective(
            logps, advantages, ref_logps, self._live_min_log_prob
        )

        loss = offline_loss(
            per_token_loss,
            completion_mask,
            inputs["group_size"],
            loss_type=self.loss_type,
            max_completion_length=self.max_completion_length,
            normalizer=normalizer,
        )
        self._record_sign_metrics(sample_values, advantages, completion_mask)
        return loss


def main():
    import scripts.training.grpo.offline as halo_offline

    halo_offline.OfflineGRPOTrainer = AssistantMaskedOfflineGRPOTrainer
    halo_offline.main()


if __name__ == "__main__":
    with_distributed_teardown(main)()
