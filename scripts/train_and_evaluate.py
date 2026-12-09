#!/usr/bin/env python3
"""Train the CoVeMem reader and run pointwise yes/no evaluation."""

from __future__ import annotations
import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPT_DIR))
from src.data import RecDataset
from src.models.gated_projector import GatedMLPProjector
from src.utils import load_config, set_seed
from data_helpers import (
    instruction_for_user,
    item_text_parts,
    load_item_metadata,
    full_sequence_candidate_set,
    metrics_from_positions,
)
from memory_helpers import (
    find_vecmem_checkpoint,
    load_vecmem_modules,
    torch_dtype_from_name,
)

USER_TOKEN = "<USER_EMB>"
ITEM_TOKEN = "<ITEM_EMB>"
SPECIAL_TOKENS = (USER_TOKEN, ITEM_TOKEN)
N_CANDIDATES = 10
SYSTEM_PROMPT = "You are an intelligent recommendation scoring system. Evaluate how well a candidate item matches the target user's preferences using the user's text memory, request, candidate text, and collaborative soft tokens."
SCORING_YES_NO = "yes_no"
SCORING_LISTWISE = "listwise"
LISTWISE_LEAD_IN = "The best match is option "
LISTWISE_LABELS = tuple("ABCDEFGHIJ")
HISTORY_TITLES_K = 0
HISTORY_SELECT_MODE = "recent"
DUMP_SCORES_PATH = None
MEMORY_MAX_CHARS = 320
TRAIN_EVENTS_CAP = 0


def epoch_event_subset(
    pool: List[Dict[str, Any]], *, seed: int, epoch: int
) -> List[Dict[str, Any]]:
    if TRAIN_EVENTS_CAP <= 0 or len(pool) <= TRAIN_EVENTS_CAP:
        return pool
    rng = random.Random(int(seed) + 31000 + int(epoch))
    subset = rng.sample(pool, int(TRAIN_EVENTS_CAP))
    print(f"[train-events] epoch {epoch + 1}: sampled {len(subset)}/{len(pool)} events")
    return subset


CANDIDATE_MASK_PROB = 0.0
TRAIN_CANDIDATE_SHUFFLE = False
GATE_WARMUP_STEPS = 0
GLOBAL_OPT_STEP = 0
HINGE_MARGIN = 1.0


@dataclass(frozen=True)
class SpecialTokenIds:
    user: int
    item: int

    def as_tuple(self) -> Tuple[int, int]:
        return (int(self.user), int(self.item))


@dataclass
class ListwisePromptBatch:
    active_examples: List[Dict[str, Any]]
    messages_by_row: List[List[Dict[str, str]]]
    soft_rows: List[Tensor]
    use_soft_tokens: bool
    inject_ids: Tuple[int, ...]
    user_vecs: Optional[Tensor] = None


class ListwiseUserDataset(Dataset):
    def __init__(self, examples: List[Dict[str, Any]]) -> None:
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.examples[idx]


def collate_examples(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return list(rows)


def resolve_path(path: Optional[str | Path]) -> Optional[Path]:
    if path is None:
        return None
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def clean_one_line(value: object, max_chars: Optional[int] = None) -> str:
    text = " ".join(str(value or "").replace("\n", " ").replace("\t", " ").split())
    if max_chars is not None and len(text) > int(max_chars):
        return text[: max(0, int(max_chars) - 3)].rstrip() + "..."
    return text


def user_memory_facets(
    user_memory: Dict[str, object], user_id: int
) -> List[Dict[str, str]]:
    entry = user_memory.get(str(int(user_id)), user_memory.get(int(user_id)))
    if isinstance(entry, dict):
        for key in (
            "memory",
            "user_memory",
            "profile",
            "summary",
            "facets_text",
            "text",
            "description",
        ):
            text = clean_one_line(entry.get(key), MEMORY_MAX_CHARS)
            if text:
                return [{"facet": text}]
        facets = entry.get("facets")
        if isinstance(facets, list):
            normalized = []
            for facet in facets:
                raw = (
                    facet.get("facet") or facet.get("text") or facet.get("description")
                    if isinstance(facet, dict)
                    else facet
                )
                text = clean_one_line(raw, MEMORY_MAX_CHARS)
                if text:
                    normalized.append({"facet": text})
            return normalized
    text = clean_one_line(entry, MEMORY_MAX_CHARS)
    return [{"facet": text}] if text else []


def load_user_memory(path: Optional[Path], explicit: bool = True) -> Dict[str, object]:
    if path is None or not path.exists():
        raise FileNotFoundError(f"user_memory.json not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or not data:
        raise ValueError(
            f"Expected a non-empty --user-memory JSON object, got {type(data)!r}"
        )
    return data


def add_special_embedding_tokens(tokenizer) -> SpecialTokenIds:
    existing = list(getattr(tokenizer, "additional_special_tokens", []) or [])
    merged = existing + [tok for tok in SPECIAL_TOKENS if tok not in existing]
    tokenizer.add_special_tokens({"additional_special_tokens": merged})
    ids = [int(tokenizer.convert_tokens_to_ids(tok)) for tok in SPECIAL_TOKENS]
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if any((idx < 0 or (unk_id is not None and idx == int(unk_id)) for idx in ids)):
        raise RuntimeError(f"Failed to register special tokens: {SPECIAL_TOKENS}")
    return SpecialTokenIds(user=ids[0], item=ids[1])


def load_lora_model_and_tokenizer(
    *,
    model_name: str,
    device: torch.device,
    dtype: torch.dtype,
    trust_remote_code: bool,
    lora_rank: int,
    lora_alpha: int,
    lora_dropout: float,
    lora_target_modules: Optional[Sequence[str]] = None,
) -> Tuple[nn.Module, Any, SpecialTokenIds]:
    try:
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:
        raise ImportError("CoVeMem training requires transformers and peft") from exc
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=trust_remote_code
    )
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "<|pad|>"})
    special_ids = add_special_embedding_tokens(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        trust_remote_code=trust_remote_code,
        low_cpu_mem_usage=True,
    )
    model.resize_token_embeddings(len(tokenizer))
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(lora_rank),
        lora_alpha=int(lora_alpha),
        lora_dropout=float(lora_dropout),
        target_modules=list(
            lora_target_modules or ["q_proj", "k_proj", "v_proj", "o_proj"]
        ),
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    for param in model.parameters():
        param.requires_grad_(False)
    model.to(device)
    return (model, tokenizer, special_ids)


def resolve_single_scoring_token(tokenizer) -> Tuple[int, str]:
    for token in ("Yes", " yes", "YES", " yes."):
        token_ids = tokenizer(token, add_special_tokens=False)["input_ids"]
        if len(token_ids) == 1:
            return (int(token_ids[0]), token)
    raise RuntimeError(
        "Could not find a single-token Yes variant for the pointwise yes/no readout"
    )


def resolve_listwise_label_tokens(tokenizer) -> Tuple[List[int], List[str]]:
    token_ids: List[int] = []
    token_texts: List[str] = []
    for label in LISTWISE_LABELS:
        resolved: Optional[Tuple[int, str]] = None
        for token in (label, f" {label}"):
            ids = tokenizer(token, add_special_tokens=False)["input_ids"]
            if len(ids) == 1:
                resolved = (int(ids[0]), token)
                break
        if resolved is None:
            raise RuntimeError(
                f"Could not find a single-token label variant for option {label!r}"
            )
        token_ids.append(resolved[0])
        token_texts.append(resolved[1])
    if len(set(token_ids)) != len(token_ids):
        raise RuntimeError(f"Listwise label token ids must be unique, got {token_ids}")
    return (token_ids, token_texts)


def messages_to_prompt(tokenizer, messages: List[Dict[str, str]]) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            pass
    parts: List[str] = []
    for message in messages:
        role = message.get("role", "user")
        content = message.get("content", "")
        if role == "system":
            parts.append(f"<|system|>\n{content}")
        elif role == "assistant":
            parts.append(f"<|assistant|>\n{content}")
        else:
            parts.append(f"<|user|>\n{content}")
    parts.append("<|assistant|>\n")
    return "\n".join(parts)


def prompt_token_length(tokenizer, prompt: str) -> int:
    encoded = tokenizer(prompt, add_special_tokens=True, truncation=False)
    return int(len(encoded["input_ids"]))


def listwise_prompt_budget_length(
    tokenizer: Any,
    messages: List[Dict[str, str]],
    prompt_budget_modes: Sequence[str] = ("logits",),
) -> int:
    return prompt_token_length(
        tokenizer, messages_to_prompt(tokenizer, messages) + LISTWISE_LEAD_IN
    )


def candidate_title_cat(dataset: RecDataset, item_id: int) -> Tuple[str, str]:
    title, extra = item_text_parts(dataset, int(item_id), "title_cat")
    return (
        clean_one_line(title, 96) or f"Item {int(item_id)}",
        clean_one_line(extra or "unknown", 120),
    )


def render_candidate_line(
    *,
    dataset: RecDataset,
    user_id: int,
    label: str,
    candidate_id: int,
    use_item_tokens: bool = True,
    use_user_pairing: bool = False,
    mask_text: bool = False,
) -> str:
    if mask_text:
        return f"[{label}] {ITEM_TOKEN} [MASKED]"
    title, _ = candidate_title_cat(dataset, int(candidate_id))
    return f"[{label}] {ITEM_TOKEN} {title}"


def normalize_scoring(scoring: str) -> str:
    value = str(scoring).strip().lower()
    if value not in {SCORING_YES_NO, SCORING_LISTWISE}:
        raise ValueError(f"Unsupported scoring={scoring!r}")
    return value


def build_candidate_scoring_messages(
    *,
    dataset: RecDataset,
    user_id: int,
    facets: Sequence[Dict[str, Any]],
    instruction: Optional[str],
    candidate_id: int,
    candidate_rank: int,
    n_candidates: int,
    history_titles: Optional[Sequence[str]] = None,
    history_token_count: int = 0,
) -> List[Dict[str, str]]:
    title, title_cat = candidate_title_cat(dataset, int(candidate_id))
    parts = [f"**Target User:** User {int(user_id)}"]
    if instruction and INSTRUCTION_POSITION == "early":
        parts.append(
            f"\n**User's Current Request:**\n{clean_one_line(instruction, 320)}"
        )
    parts.append("\n**User Preferences (Static Ego Memory):**")
    for index, facet in enumerate(list(facets)[:5], start=1):
        text = clean_one_line(
            facet.get("facet") or facet.get("text") or facet.get("description"), 220
        )
        if text:
            parts.append(f"  {index}. {text}")
    if int(history_token_count) > 0:
        parts.append(
            "\n**Relevant Memories:** "
            + " ".join([ITEM_TOKEN] * int(history_token_count))
        )
    if history_titles:
        parts.append("\n**Recent Relevant Interactions:** " + "; ".join(history_titles))
    parts.append(f"\n**Collaborative User Soft Token:** {USER_TOKEN}")
    if instruction and INSTRUCTION_POSITION == "middle":
        parts.append(
            f"\n**User's Current Request:**\n{clean_one_line(instruction, 320)}"
        )
    parts.append(
        f"\n**Candidate Item Memory ({candidate_rank + 1} of {int(n_candidates)}):**"
    )
    parts.append(f"  - {ITEM_TOKEN} Item {int(candidate_id)} ({title}): {title_cat}")
    if instruction and INSTRUCTION_POSITION == "late":
        parts.append(
            f"\n**User's Current Request:**\n{clean_one_line(instruction, 320)}"
        )
    parts.append(
        "\n**Scoring Task:**\nScore only the candidate above. Answer Yes if this item is the best held-out match for the user among the current 10 candidates; otherwise answer No.\nAnswer:"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "".join(parts)},
    ]


def encode_prompts(
    tokenizer, prompts: Sequence[str], max_length: int, device: torch.device
) -> Tuple[Tensor, Tensor]:
    encoded = tokenizer(
        list(prompts),
        padding=True,
        truncation=False,
        return_tensors="pt",
        add_special_tokens=True,
    )
    input_ids = encoded["input_ids"]
    if int(input_ids.size(1)) > int(max_length):
        raise ValueError(
            f"Encoded prompt length {int(input_ids.size(1))} exceeds max_prompt_length={int(max_length)}. Increase lora.max_prompt_length in the config; truncation is disabled to preserve soft tokens."
        )
    return (input_ids.to(device), encoded["attention_mask"].to(device))


def last_non_pad_indices(attention_mask: Tensor) -> Tensor:
    positions = torch.arange(
        attention_mask.size(1), dtype=torch.long, device=attention_mask.device
    )
    return (attention_mask.to(torch.long) * positions.unsqueeze(0)).max(dim=1).values


@torch.no_grad()
def embedding_norm_stats(model: nn.Module) -> Dict[str, float]:
    weights = model.get_input_embeddings().weight.detach().float()
    norms = weights.norm(dim=-1)
    return {
        "mean": float(norms.mean().item()),
        "std": float(norms.std(unbiased=False).item()),
        "min": float(norms.min().item()),
        "max": float(norms.max().item()),
    }


def clamp_projected_token_norm(projected: Tensor, target_norm: float) -> Tensor:
    if float(target_norm) <= 0.0:
        return projected
    current = projected.float().norm(dim=-1, keepdim=True).clamp_min(1e-06)
    scale = float(target_norm) / current
    return projected * scale.to(dtype=projected.dtype)


def project_soft_token_vectors(
    *,
    projector: GatedMLPProjector,
    soft_token_vectors: Tensor,
    target_norm: float,
    output_dtype: torch.dtype,
) -> Tensor:
    projector_dtype = next(projector.parameters()).dtype
    projected = projector(soft_token_vectors.to(dtype=projector_dtype))
    projected = clamp_projected_token_norm(projected, float(target_norm))
    if int(GATE_WARMUP_STEPS) > 0:
        effective_step = GLOBAL_OPT_STEP if projector.training else GATE_WARMUP_STEPS
        gate_value = min(1.0, float(effective_step) / float(GATE_WARMUP_STEPS))
        projected = gate_value * projected
    else:
        out_gate = getattr(projector, "out_gate", None)
        if out_gate is not None:
            projected = out_gate.to(dtype=projected.dtype) * projected
    return projected.to(dtype=output_dtype)


def inject_projected_embeddings(
    *,
    model: nn.Module,
    projector: GatedMLPProjector,
    input_ids: Tensor,
    soft_token_vectors: Tensor,
    special_ids: SpecialTokenIds,
    soft_token_ids: Optional[Sequence[int]] = None,
    base_embedding_mean_norm: float,
) -> Tensor:
    token_ids = tuple(
        (int(token_id) for token_id in soft_token_ids or special_ids.as_tuple())
    )
    if soft_token_vectors.dim() != 3 or soft_token_vectors.size(1) != len(token_ids):
        raise ValueError(
            f"Expected soft_token_vectors shape (B, {len(token_ids)}, D), got {tuple(soft_token_vectors.shape)}"
        )
    inputs_embeds = model.get_input_embeddings()(input_ids).clone()
    projected = project_soft_token_vectors(
        projector=projector,
        soft_token_vectors=soft_token_vectors.to(device=input_ids.device),
        target_norm=float(base_embedding_mean_norm),
        output_dtype=inputs_embeds.dtype,
    )
    columns_by_token: Dict[int, List[int]] = {}
    for column, token_id in enumerate(token_ids):
        columns_by_token.setdefault(token_id, []).append(column)
    for row in range(input_ids.size(0)):
        for token_id, columns in columns_by_token.items():
            positions = (input_ids[row] == token_id).nonzero(as_tuple=False).flatten()
            if positions.numel() != len(columns):
                raise RuntimeError(
                    f"Prompt row {row} must contain exactly {len(columns)} soft token id(s) {token_id}, found {int(positions.numel())}"
                )
            for position, column in zip(positions.tolist(), columns):
                inputs_embeds[row, position, :] = projected[row, column]
    return inputs_embeds


def count_trainable(module: nn.Module) -> int:
    return sum((p.numel() for p in module.parameters() if p.requires_grad))


def set_stage_trainability(
    model: nn.Module,
    projector: GatedMLPProjector,
) -> None:
    for name, parameter in model.named_parameters():
        parameter.requires_grad_("lora_" in name)
    for parameter in projector.parameters():
        parameter.requires_grad_(True)


def optimizer_for_stage(
    *,
    model: nn.Module,
    projector: GatedMLPProjector,
    projector_lr: float,
    lora_lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    groups = [
        {
            "params": [
                parameter
                for parameter in projector.parameters()
                if parameter.requires_grad
            ],
            "lr": float(projector_lr),
            "weight_decay": float(weight_decay),
        },
        {
            "params": [
                parameter
                for name, parameter in model.named_parameters()
                if "lora_" in name and parameter.requires_grad
            ],
            "lr": float(lora_lr),
            "weight_decay": float(weight_decay),
        },
    ]
    groups = [group for group in groups if group["params"]]
    if len(groups) != 2:
        raise RuntimeError("Expected trainable projector and LoRA parameters")
    return torch.optim.AdamW(groups)


def build_examples(
    *,
    dataset: RecDataset,
    user_memory: Dict[str, object],
    max_users: Optional[int],
    seed: int,
) -> List[Dict[str, Any]]:
    users = sorted(map(int, dataset.test_data.keys()))
    if max_users is not None:
        users = users[: max(0, int(max_users))]
    rng = random.Random(int(seed))
    examples: List[Dict[str, Any]] = []
    skipped = 0
    for user_id in users:
        all_items = list(map(int, dataset.get_user_all_items(int(user_id))))
        if len(all_items) < 3:
            skipped += 1
            continue
        history = list(map(int, dataset.train_data.get(int(user_id), [])))
        valid_item = int(dataset.valid_data[int(user_id)])
        target_item = int(dataset.test_data[int(user_id)])
        if history != all_items[:-2]:
            raise ValueError(
                "Causal history must equal leave-one-out train items (items[:-2])"
            )
        if valid_item != all_items[-2] or target_item != all_items[-1]:
            raise ValueError("Unexpected leave-one-out split")
        if target_item in history or valid_item in history:
            raise ValueError("A validation or test item leaked into the available history")
        candidates = full_sequence_candidate_set(
            dataset, int(user_id), int(target_item), rng, N_CANDIDATES
        )
        if (
            candidates is None
            or len(candidates) != N_CANDIDATES
            or int(target_item) not in candidates
        ):
            skipped += 1
            continue
        if int(dataset.n_items) - len(set(all_items)) < N_CANDIDATES - 1:
            skipped += 1
            continue
        facets = user_memory_facets(user_memory, int(user_id))
        if not facets:
            raise ValueError(
                f"Missing or empty textual profile for user {int(user_id)}"
            )
        examples.append(
            {
                "user_id": int(user_id),
                "history": history,
                "valid_item": valid_item,
                "target_item": target_item,
                "candidates": [int(c) for c in candidates],
                "target_index": int(
                    [int(c) for c in candidates].index(int(target_item))
                ),
                "facets": facets,
                "instruction": instruction_for_user(dataset, int(user_id), False),
            }
        )
    print(
        f"Built {len(examples)} listwise user examples; skipped={skipped}; candidates_per_user={N_CANDIDATES}"
    )
    return examples


def build_validation_examples(
    *,
    examples: Sequence[Dict[str, Any]],
    dataset: RecDataset,
    max_users: int = 400,
    seed: int = 4242,
) -> List[Dict[str, Any]]:
    subset_rng = random.Random(int(seed))
    candidate_rng = random.Random(int(seed))
    pool_examples = list(examples)
    n_val = min(int(max_users), len(pool_examples))
    selected = (
        subset_rng.sample(pool_examples, n_val)
        if n_val < len(pool_examples)
        else pool_examples
    )
    val_examples: List[Dict[str, Any]] = []
    for ex in selected:
        user_id = int(ex["user_id"])
        history = list(map(int, ex["history"]))
        valid_item = int(ex["valid_item"])
        target_item = int(ex["target_item"])
        excluded = set(history)
        excluded.add(valid_item)
        excluded.add(target_item)
        negative_pool = [
            item_id
            for item_id in range(int(dataset.n_items))
            if int(item_id) not in excluded
        ]
        need = N_CANDIDATES - 1
        if len(negative_pool) < need:
            raise RuntimeError(
                f"Could not sample validation negatives for user {user_id}"
            )
        candidates = [
            int(item_id) for item_id in candidate_rng.sample(negative_pool, need)
        ]
        pos_index = candidate_rng.randrange(N_CANDIDATES)
        candidates.insert(pos_index, valid_item)
        val_ex = dict(ex)
        val_ex["history"] = history
        val_ex["target_item"] = valid_item
        val_ex["candidates"] = candidates
        val_ex["target_index"] = int(pos_index)
        val_ex["instruction"] = None
        val_examples.append(val_ex)
    return val_examples


def validate_causal_boundary(ex: Dict[str, Any], dataset: RecDataset) -> None:
    user_id = int(ex["user_id"])
    history = list(map(int, ex["history"]))
    full_train = list(map(int, dataset.train_data.get(user_id, [])))
    target = int(ex["target_item"])
    valid = int(ex["valid_item"]) if ex.get("valid_item") is not None else None
    if bool(ex.get("event_example")):
        if history != full_train[: len(history)]:
            raise ValueError("Event history must be a train prefix")
        if len(history) >= len(full_train):
            raise ValueError("Event history has no next train target")
        if target != full_train[len(history)]:
            raise ValueError("Event target must be the next train interaction")
        if target in history:
            raise ValueError("Event target leaked into its causal prefix")
        if valid is not None and (valid in history or valid == target):
            raise ValueError("Validation item crossed the event-level causal boundary")
    else:
        if history != full_train:
            raise ValueError("Evaluation history must equal the training sequence")
        if target in history:
            raise ValueError("Test target leaked into the evaluation history")
        if valid is not None and valid in history:
            raise ValueError("Validation item leaked into the evaluation history")


def causal_negative_pool(dataset: RecDataset, user_id: int) -> List[int]:
    excluded = set(
        map(
            int,
            getattr(dataset, "user_positive_items", {}).get(int(user_id), ()),
        )
    )
    return [
        item_id
        for item_id in range(int(dataset.n_items))
        if int(item_id) not in excluded
    ]


def build_training_event_examples(
    *,
    base_examples: Sequence[Dict[str, Any]],
    dataset: RecDataset,
    seed: int,
    min_prefix: int = 3,
) -> List[Dict[str, Any]]:
    rng = random.Random(int(seed))
    base_by_user = {int(ex["user_id"]): ex for ex in base_examples}
    out: List[Dict[str, Any]] = []
    for user_id, base in base_by_user.items():
        train_items = list(map(int, dataset.train_data.get(int(user_id), [])))
        if len(train_items) <= int(min_prefix):
            continue
        excluded = set(train_items)
        if int(user_id) in dataset.valid_data:
            excluded.add(int(dataset.valid_data[int(user_id)]))
        if int(user_id) in dataset.test_data:
            excluded.add(int(dataset.test_data[int(user_id)]))
        pool = [
            int(i)
            for i in causal_negative_pool(dataset, int(user_id))
            if int(i) not in excluded
        ]
        if len(pool) < N_CANDIDATES - 1:
            continue
        for t in range(int(min_prefix), len(train_items)):
            target_item = int(train_items[t])
            negs = rng.sample(pool, N_CANDIDATES - 1)
            pos = rng.randrange(N_CANDIDATES)
            candidates = list(map(int, negs))
            candidates.insert(pos, target_item)
            ex = dict(base)
            ex["history"] = train_items[:t]
            ex["target_item"] = target_item
            ex["candidates"] = candidates
            ex["target_index"] = int(pos)
            ex["instruction"] = None
            ex["event_example"] = True
            out.append(ex)
    rng.shuffle(out)
    return out


@torch.no_grad()
def causal_user_vectors(
    *,
    examples: Sequence[Dict[str, Any]],
    dataset: RecDataset,
    storage: Any,
    device: torch.device,
) -> Tensor:
    for example in examples:
        validate_causal_boundary(example, dataset)
    user_ids = torch.tensor(
        [int(example["user_id"]) for example in examples],
        dtype=torch.long,
        device=device,
    )
    return storage.get_memory("user", user_ids).detach()


INSTRUCTION_POSITION = "early"


def score_candidate_batch(
    *,
    examples: Sequence[Dict[str, Any]],
    dataset: RecDataset,
    storage: Any,
    model: nn.Module,
    tokenizer: Any,
    projector: GatedMLPProjector,
    special_ids: SpecialTokenIds,
    scoring_token_id: int,
    device: torch.device,
    max_prompt_length: int,
    soft_token_dropout: float,
    rng: Optional[random.Random],
    base_embedding_mean_norm: float,
    training: bool,
) -> Tuple[Tensor, List[Dict[str, Any]]]:
    active_examples = [dict(example) for example in examples]
    user_vectors = causal_user_vectors(
        examples=active_examples, dataset=dataset, storage=storage, device=device
    )
    flat_item_ids = torch.tensor(
        [
            int(item_id)
            for example in active_examples
            for item_id in example["candidates"]
        ],
        dtype=torch.long,
        device=device,
    )
    item_vectors = (
        storage.get_memory("item", flat_item_ids)
        .view(len(active_examples), N_CANDIDATES, -1)
        .detach()
    )
    history_slots = int(HISTORY_TITLES_K)
    prompts = []
    soft_rows = []
    for row, example in enumerate(active_examples):
        selected_history = (
            select_history_for_prompt(
                example=example, dataset=dataset, storage=storage, device=device
            )
            or []
        )
        history_ids = list(map(int, selected_history))[-history_slots:]
        history_vectors = torch.zeros(
            history_slots, user_vectors.size(-1), device=device, dtype=torch.float32
        )
        if history_ids:
            loaded = (
                storage.get_memory(
                    "item", torch.tensor(history_ids, dtype=torch.long, device=device)
                )
                .detach()
                .to(dtype=history_vectors.dtype)
            )
            history_vectors[-loaded.size(0) :] = loaded
        history_titles = [
            clean_one_line(candidate_title_cat(dataset, item_id)[0], 48)
            for item_id in selected_history
        ]
        history_titles = [title for title in history_titles if title]
        for candidate_index, candidate_id in enumerate(map(int, example["candidates"])):
            messages = build_candidate_scoring_messages(
                dataset=dataset,
                user_id=int(example["user_id"]),
                facets=example.get("facets", []),
                instruction=example.get("instruction"),
                candidate_id=candidate_id,
                candidate_rank=candidate_index,
                n_candidates=N_CANDIDATES,
                history_titles=history_titles,
                history_token_count=history_slots,
            )
            prompts.append(messages_to_prompt(tokenizer, messages))
            soft_rows.append(
                torch.cat(
                    [
                        user_vectors[row].unsqueeze(0),
                        history_vectors,
                        item_vectors[row, candidate_index].unsqueeze(0),
                    ],
                    dim=0,
                )
            )
    user_token_id, item_token_id = special_ids.as_tuple()
    inject_ids = (user_token_id,) + (item_token_id,) * (history_slots + 1)
    input_ids, attention_mask = encode_prompts(
        tokenizer, prompts, int(max_prompt_length), device
    )
    inputs_embeds = inject_projected_embeddings(
        model=model,
        projector=projector,
        input_ids=input_ids,
        soft_token_vectors=torch.stack(soft_rows, dim=0).to(device=device),
        special_ids=special_ids,
        soft_token_ids=inject_ids,
        base_embedding_mean_norm=float(base_embedding_mean_norm),
    )
    outputs = model(
        inputs_embeds=inputs_embeds, attention_mask=attention_mask, use_cache=False
    )
    last_indices = attention_mask.sum(dim=1).long().clamp_min(1) - 1
    row_indices = torch.arange(input_ids.size(0), device=device)
    yes_logits = outputs.logits[
        row_indices, last_indices, int(scoring_token_id)
    ].float()
    return (yes_logits.view(len(active_examples), N_CANDIDATES) * 10.0, active_examples)


def maybe_drop_user_soft_tokens(user_vecs: Tensor, p: float) -> Tensor:
    if float(p) <= 0.0:
        return user_vecs
    mask = torch.rand(user_vecs.size(0), device=user_vecs.device) < float(p)
    if not mask.any():
        return user_vecs
    out = user_vecs.clone()
    out[mask] = 0
    return out


def build_user_context_parts(
    *,
    user_id: int,
    facets: Sequence[Dict[str, Any]],
    instruction: Optional[str],
    include_user_soft_token: bool,
    max_facets: Optional[int] = None,
    facet_char_cap: int = 220,
) -> List[str]:
    parts = [f"**Target User:** User {int(user_id)}"]
    if instruction:
        parts.append(
            f"\n**User's Current Request:**\n{clean_one_line(instruction, 320)}"
        )
    parts.append("\n**User Preferences (Static Ego Memory):**")
    facet_limit = 5 if max_facets is None else max(0, min(5, int(max_facets)))
    for index, facet in enumerate(list(facets)[:facet_limit], start=1):
        raw = (
            facet.get("facet") or facet.get("text") or facet.get("description")
            if isinstance(facet, dict)
            else facet
        )
        text = clean_one_line(raw, int(facet_char_cap))
        if text:
            parts.append(f"  {index}. {text}")
    if include_user_soft_token:
        parts.append(f"\n**Collaborative User Soft Token:** {USER_TOKEN}")
    return parts


def build_listwise_messages(
    *,
    dataset: RecDataset,
    user_id: int,
    facets: Sequence[Dict[str, Any]],
    instruction: Optional[str],
    candidates: Sequence[int],
    history_items: Optional[Sequence[int]] = None,
    tokenizer: Optional[Any] = None,
    max_prompt_length: Optional[int] = None,
    masked_candidates: Optional[Sequence[int]] = None,
    history_token_count: int = 0,
) -> List[Dict[str, str]]:
    history_lines = []
    if history_items and HISTORY_TITLES_K > 0:
        for item_id in list(map(int, history_items))[-HISTORY_TITLES_K:]:
            title, _ = candidate_title_cat(dataset, item_id)
            if title:
                history_lines.append(f"  - {title}")
    masked = set(map(int, masked_candidates or []))
    candidate_lines = [
        render_candidate_line(
            dataset=dataset,
            user_id=int(user_id),
            label=label,
            candidate_id=int(candidate_id),
            mask_text=int(candidate_id) in masked,
        )
        for label, candidate_id in zip(LISTWISE_LABELS, candidates)
    ]

    def make_messages(history_count: int, facet_count: int) -> List[Dict[str, str]]:
        parts = build_user_context_parts(
            user_id=int(user_id),
            facets=facets,
            instruction=instruction,
            include_user_soft_token=True,
            max_facets=facet_count,
            facet_char_cap=max(220, MEMORY_MAX_CHARS),
        )
        if history_token_count > 0:
            parts.append(
                "\n**Relevant Memories:** "
                + " ".join([ITEM_TOKEN] * history_token_count)
            )
        if history_count > 0:
            parts.append(
                "\n**Recent Interactions (oldest to newest):**\n"
                + "\n".join(history_lines[-history_count:])
            )
        parts.extend(
            [
                "\n**Candidate Options:**\n",
                "\n".join(candidate_lines),
                "\n\n**Scoring Task:**\nSelect the single option that is the best held-out match for the user.",
            ]
        )
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "".join(parts)},
        ]

    history_count = len(history_lines)
    facet_count = min(5, len(list(facets))) if facets else 0
    messages = make_messages(history_count, facet_count)
    if tokenizer is not None and max_prompt_length is not None:
        prompt_length = listwise_prompt_budget_length(tokenizer, messages)
        while prompt_length > int(max_prompt_length) and history_count > 0:
            history_count -= 1
            messages = make_messages(history_count, facet_count)
            prompt_length = listwise_prompt_budget_length(tokenizer, messages)
        while prompt_length > int(max_prompt_length) and facet_count > 0:
            facet_count -= 1
            messages = make_messages(history_count, facet_count)
            prompt_length = listwise_prompt_budget_length(tokenizer, messages)
        if prompt_length > int(max_prompt_length):
            raise ValueError(
                f"Listwise prompt length {prompt_length} exceeds max_prompt_length={int(max_prompt_length)} after trimming history and facets; candidates/task tail is preserved."
            )
    return messages


def build_listwise_logits_prompts(
    tokenizer: Any, messages_by_row: Sequence[List[Dict[str, str]]]
) -> List[str]:
    return [
        messages_to_prompt(tokenizer, messages) + LISTWISE_LEAD_IN
        for messages in messages_by_row
    ]


def select_history_for_prompt(
    *, example: Dict[str, Any], dataset: RecDataset, storage: Any, device: torch.device
) -> Optional[List[int]]:
    history = list(map(int, example.get("history", []) or []))
    if not history or int(HISTORY_TITLES_K) <= 0:
        return history
    k = int(HISTORY_TITLES_K)
    if str(HISTORY_SELECT_MODE) != "target_aware" or len(history) <= k:
        return history
    with torch.no_grad():
        cand_ids = torch.tensor(
            list(map(int, example["candidates"])), dtype=torch.long, device=device
        )
        center = storage.get_memory("item", cand_ids).detach().float().mean(dim=0)
        hist_ids = torch.tensor(history, dtype=torch.long, device=device)
        hist_vecs = storage.get_memory("item", hist_ids).detach().float()
        sims = torch.mv(hist_vecs, center)
        top = torch.topk(sims, k=min(k, sims.numel())).indices.tolist()
    keep = {history[i] for i in top}
    return [item_id for item_id in history if item_id in keep]


def prepare_listwise_prompt_batch(
    *,
    examples: Sequence[Dict[str, Any]],
    dataset: RecDataset,
    storage: Any,
    tokenizer: Any,
    special_ids: SpecialTokenIds,
    device: torch.device,
    soft_token_dropout: float,
    rng: Optional[random.Random],
    training: bool,
    max_prompt_length: Optional[int] = None,
) -> ListwisePromptBatch:
    active_examples, user_vectors, _ = prepare_user_only_scoring_batch(
        examples=examples,
        dataset=dataset,
        storage=storage,
        device=device,
        rng=rng,
        soft_token_dropout=float(soft_token_dropout),
        training=bool(training),
    )
    if training and TRAIN_CANDIDATE_SHUFFLE and (rng is not None):
        for example in active_examples:
            candidates = list(map(int, example["candidates"]))
            rng.shuffle(candidates)
            example["candidates"] = candidates
            example["target_index"] = candidates.index(int(example["target_item"]))
    flat_item_ids = torch.tensor(
        [
            int(item_id)
            for example in active_examples
            for item_id in example["candidates"]
        ],
        dtype=torch.long,
        device=device,
    )
    item_vectors = (
        storage.get_memory("item", flat_item_ids)
        .view(len(active_examples), N_CANDIDATES, -1)
        .detach()
    )
    history_slots = int(HISTORY_TITLES_K)
    inject_ids = (special_ids.user,) + (special_ids.item,) * (
        history_slots + N_CANDIDATES
    )
    messages_by_row = []
    soft_rows = []
    masked_by_row = []
    for example in active_examples:
        selected = []
        if training and CANDIDATE_MASK_PROB > 0.0 and (rng is not None):
            selected = [
                int(candidate)
                for candidate in example["candidates"]
                if rng.random() < CANDIDATE_MASK_PROB
            ]
        example["_masked_ids"] = selected
        masked_by_row.append(selected or None)
    for row, example in enumerate(active_examples):
        candidates = list(map(int, example["candidates"]))
        selected_history = (
            select_history_for_prompt(
                example=example, dataset=dataset, storage=storage, device=device
            )
            or []
        )
        history_ids = list(map(int, selected_history))[-history_slots:]
        history_vectors = torch.zeros(
            history_slots,
            user_vectors.size(-1),
            device=user_vectors.device,
            dtype=user_vectors.dtype,
        )
        if history_ids:
            loaded = (
                storage.get_memory(
                    "item",
                    torch.tensor(
                        history_ids, dtype=torch.long, device=user_vectors.device
                    ),
                )
                .detach()
                .to(dtype=user_vectors.dtype)
            )
            history_vectors[-loaded.size(0) :] = loaded
        if training and soft_token_dropout > 0.0 and (rng is not None):
            for index in range(history_slots):
                if rng.random() < soft_token_dropout:
                    history_vectors[index] = 0
        messages_by_row.append(
            build_listwise_messages(
                dataset=dataset,
                user_id=int(example["user_id"]),
                facets=example.get("facets", []),
                instruction=example.get("instruction"),
                candidates=candidates,
                history_items=selected_history,
                tokenizer=tokenizer,
                max_prompt_length=max_prompt_length,
                masked_candidates=masked_by_row[row],
                history_token_count=history_slots,
            )
        )
        soft_rows.append(
            torch.cat(
                [
                    user_vectors[row].unsqueeze(0),
                    history_vectors,
                    item_vectors[row].to(dtype=user_vectors.dtype),
                ],
                dim=0,
            )
        )
    return ListwisePromptBatch(
        active_examples=active_examples,
        messages_by_row=messages_by_row,
        soft_rows=soft_rows,
        use_soft_tokens=True,
        inject_ids=inject_ids,
        user_vecs=user_vectors,
    )


def score_listwise_label_logits_from_prompts(
    *,
    prompts: Sequence[str],
    soft_rows: Sequence[Tensor],
    use_soft_tokens: bool,
    inject_ids: Sequence[int],
    model: nn.Module,
    tokenizer: Any,
    projector: GatedMLPProjector,
    special_ids: SpecialTokenIds,
    label_token_ids: Sequence[int],
    device: torch.device,
    max_prompt_length: int,
    base_embedding_mean_norm: float,
    training: bool,
) -> Tensor:
    input_ids, attention_mask = encode_prompts(
        tokenizer, prompts, int(max_prompt_length), device
    )
    soft_vectors = torch.stack(list(soft_rows), dim=0).to(device=device)
    inputs_embeds = inject_projected_embeddings(
        model=model,
        projector=projector,
        input_ids=input_ids,
        soft_token_vectors=soft_vectors,
        special_ids=special_ids,
        soft_token_ids=tuple(map(int, inject_ids)),
        base_embedding_mean_norm=float(base_embedding_mean_norm),
    )
    outputs = model(
        inputs_embeds=inputs_embeds, attention_mask=attention_mask, use_cache=False
    )
    last_indices = last_non_pad_indices(attention_mask)
    row_indices = torch.arange(input_ids.size(0), device=device)
    label_ids = torch.tensor(
        list(map(int, label_token_ids)), dtype=torch.long, device=device
    )
    return outputs.logits[
        row_indices[:, None], last_indices[:, None], label_ids[None, :]
    ].float()


def prepare_user_only_scoring_batch(
    *,
    examples: Sequence[Dict[str, Any]],
    dataset: RecDataset,
    storage: Any,
    device: torch.device,
    rng: Optional[random.Random],
    soft_token_dropout: float,
    training: bool,
) -> Tuple[List[Dict[str, Any]], Tensor, bool]:
    active_examples = [dict(example) for example in examples]
    user_vectors = causal_user_vectors(
        examples=active_examples, dataset=dataset, storage=storage, device=device
    )
    if training:
        user_vectors = maybe_drop_user_soft_tokens(
            user_vectors, float(soft_token_dropout)
        )
    return (active_examples, user_vectors, True)


def score_listwise_batch(
    *,
    examples: Sequence[Dict[str, Any]],
    dataset: RecDataset,
    storage: Any,
    model: nn.Module,
    tokenizer: Any,
    projector: GatedMLPProjector,
    special_ids: SpecialTokenIds,
    label_token_ids: Optional[Sequence[int]],
    device: torch.device,
    max_prompt_length: int,
    soft_token_dropout: float,
    rng: Optional[random.Random],
    base_embedding_mean_norm: float,
    training: bool,
) -> Tuple[Tensor, List[Dict[str, Any]]]:
    if label_token_ids is None:
        label_token_ids, _ = resolve_listwise_label_tokens(tokenizer)
    prompt_batch = prepare_listwise_prompt_batch(
        examples=examples,
        dataset=dataset,
        storage=storage,
        tokenizer=tokenizer,
        special_ids=special_ids,
        device=device,
        soft_token_dropout=float(soft_token_dropout),
        rng=rng,
        training=bool(training),
        max_prompt_length=int(max_prompt_length),
    )
    logits = score_listwise_label_logits_from_prompts(
        prompts=build_listwise_logits_prompts(tokenizer, prompt_batch.messages_by_row),
        soft_rows=prompt_batch.soft_rows,
        use_soft_tokens=True,
        inject_ids=prompt_batch.inject_ids,
        model=model,
        tokenizer=tokenizer,
        projector=projector,
        special_ids=special_ids,
        label_token_ids=label_token_ids,
        device=device,
        max_prompt_length=int(max_prompt_length),
        base_embedding_mean_norm=float(base_embedding_mean_norm),
        training=bool(training),
    )
    return (logits, prompt_batch.active_examples)


def score_batch_by_mode(
    *,
    scoring: str,
    examples: Sequence[Dict[str, Any]],
    dataset: RecDataset,
    storage: Any,
    model: nn.Module,
    tokenizer: Any,
    projector: GatedMLPProjector,
    special_ids: SpecialTokenIds,
    scoring_token_id: int,
    label_token_ids: Optional[Sequence[int]],
    device: torch.device,
    max_prompt_length: int,
    soft_token_dropout: float,
    rng: Optional[random.Random],
    base_embedding_mean_norm: float,
    training: bool,
) -> Tuple[Tensor, List[Dict[str, Any]]]:
    scoring = normalize_scoring(scoring)
    common = dict(
        examples=examples,
        dataset=dataset,
        storage=storage,
        model=model,
        tokenizer=tokenizer,
        projector=projector,
        special_ids=special_ids,
        device=device,
        max_prompt_length=int(max_prompt_length),
        soft_token_dropout=float(soft_token_dropout),
        rng=rng,
        base_embedding_mean_norm=float(base_embedding_mean_norm),
        training=bool(training),
    )
    if scoring == SCORING_YES_NO:
        return score_candidate_batch(scoring_token_id=int(scoring_token_id), **common)
    return score_listwise_batch(label_token_ids=label_token_ids, **common)


def rank_position_from_scores(
    scores: Tensor, candidates: Sequence[int], target_item: int
) -> int:
    values = [float(value) for value in scores.detach().cpu().float().tolist()]
    order = sorted(range(len(values)), key=lambda idx: (-values[idx], idx))
    ranked = [int(candidates[idx]) for idx in order]
    return ranked.index(int(target_item)) if int(target_item) in ranked else len(ranked)


def stage2_dropout_for_epoch(
    stage2_epoch: int, stage2_epochs: int, start: float = 0.3, end: float = 0.1
) -> float:
    if int(stage2_epochs) <= 1:
        return float(start)
    progress = min(
        max(float(stage2_epoch) / float(max(int(stage2_epochs) - 1, 1)), 0.0), 1.0
    )
    return float(start) + (float(end) - float(start)) * progress


def train_one_epoch(
    *,
    epoch: int,
    total_epochs: int,
    examples: Sequence[Dict[str, Any]],
    dataset: RecDataset,
    storage: Any,
    model: nn.Module,
    tokenizer: Any,
    projector: GatedMLPProjector,
    optimizer: torch.optim.Optimizer,
    special_ids: SpecialTokenIds,
    scoring_token_id: int,
    device: torch.device,
    config: Dict[str, Any],
    base_embedding_mean_norm: float,
    rng: random.Random,
) -> Dict[str, float]:
    train_cfg = config["lora"]
    scoring = normalize_scoring(str(train_cfg.get("scoring", SCORING_YES_NO)))
    label_token_ids = train_cfg.get("listwise_label_token_ids")
    configured_batch_size = int(train_cfg.get("train_batch_size", 4))
    loader_batch_size = configured_batch_size
    loader = DataLoader(
        ListwiseUserDataset(list(examples)),
        batch_size=loader_batch_size,
        shuffle=not False,
        num_workers=int(train_cfg.get("num_workers", 0)),
        collate_fn=collate_examples,
        pin_memory=device.type == "cuda",
    )
    model.train()
    if count_trainable(model) == 0:
        for module in model.modules():
            if isinstance(module, nn.Dropout):
                module.eval()
    projector.train() if count_trainable(projector) > 0 else projector.eval()
    optimizer.zero_grad(set_to_none=True)
    grad_accum = max(1, int(train_cfg.get("gradient_accumulation_steps", 4)))
    max_prompt_length = int(train_cfg.get("max_prompt_length", 512))
    soft_token_dropout = 0.0
    _std_start = float(train_cfg.get("soft_token_dropout", 0.3))
    soft_token_dropout = (
        0.0
        if _std_start <= 0.0
        else stage2_dropout_for_epoch(
            int(epoch), int(total_epochs), start=_std_start, end=0.1
        )
    )
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    log_every = int(train_cfg.get("logging_steps", 100))
    total_loss = 0.0
    total_hit1 = 0.0
    n_steps = 0
    progress = tqdm(loader, desc=f"Stage {2} epoch {int(epoch) + 1}")
    for step, batch_examples in enumerate(progress, start=1):
        logits, scored_examples = score_batch_by_mode(
            scoring=scoring,
            examples=batch_examples,
            dataset=dataset,
            storage=storage,
            model=model,
            tokenizer=tokenizer,
            projector=projector,
            special_ids=special_ids,
            scoring_token_id=int(scoring_token_id),
            label_token_ids=label_token_ids,
            device=device,
            max_prompt_length=max_prompt_length,
            soft_token_dropout=soft_token_dropout,
            rng=rng,
            base_embedding_mean_norm=float(base_embedding_mean_norm),
            training=True,
        )
        for _ex in scored_examples:
            if int(_ex["candidates"][int(_ex["target_index"])]) != int(
                _ex["target_item"]
            ):
                raise RuntimeError(
                    f"target_index/target_item drift for user {_ex.get('user_id')}"
                )
            if len(set(map(int, _ex["candidates"]))) != len(_ex["candidates"]):
                raise RuntimeError(
                    f"duplicate candidates for user {_ex.get('user_id')}"
                )
        targets = torch.tensor(
            [int(ex["target_index"]) for ex in scored_examples],
            dtype=torch.long,
            device=device,
        )
        _margin = float(HINGE_MARGIN)
        _row_losses = []
        for _r, _ex in enumerate(scored_examples):
            _gt = int(_ex["target_index"])
            _cands = list(map(int, _ex["candidates"]))
            _masked = set(map(int, _ex.get("_masked_ids") or []))
            if int(_ex["target_item"]) in _masked:
                _allowed = [i for i, c in enumerate(_cands) if c in _masked]
            else:
                _allowed = list(range(len(_cands)))
            _negs = [i for i in _allowed if i != _gt]
            if not _negs:
                continue
            _z = logits[_r]
            _row_losses.append(F.relu(_margin - (_z[_gt] - _z[_negs])).mean())
        loss = torch.stack(_row_losses).mean() if _row_losses else logits.sum() * 0.0
        (loss / grad_accum).backward()
        if step % grad_accum == 0 or step == len(loader):
            params = [
                p
                for group in optimizer.param_groups
                for p in group["params"]
                if p.grad is not None
            ]
            if params:
                torch.nn.utils.clip_grad_norm_(params, max_norm=grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            globals()["GLOBAL_OPT_STEP"] = int(globals()["GLOBAL_OPT_STEP"]) + 1
        with torch.no_grad():
            hit1 = (torch.argmax(logits.detach(), dim=1) == targets).float().mean()
        total_loss += float(loss.detach().item())
        total_hit1 += float(hit1.detach().item())
        n_steps += 1
        if log_every > 0 and step % log_every == 0:
            print(
                f"[Stage {2} epoch {int(epoch) + 1} step {step}/{len(loader)}] loss={float(loss.detach().item()):.4f} batch_hit1={float(hit1.detach().item()):.4f} prompt_mode={'hybrid'} soft_dropout={soft_token_dropout:.3f} text_dropout={0.0:.3f}"
            )
        progress.set_postfix(
            loss=f"{total_loss / max(n_steps, 1):.4f}",
            hit1=f"{total_hit1 / max(n_steps, 1):.4f}",
        )
    return {
        "loss": total_loss / max(n_steps, 1),
        "batch_hit_at_1": total_hit1 / max(n_steps, 1),
    }


def clone_tensor_state_dict(state_dict: Dict[str, Tensor]) -> Dict[str, Tensor]:
    return {name: tensor.detach().clone() for name, tensor in state_dict.items()}


def trainable_lora_state_dict(model: nn.Module) -> Dict[str, Tensor]:
    trainable_names = {
        name
        for name, param in model.named_parameters()
        if "lora_" in name and param.requires_grad
    }
    state = model.state_dict()
    return {
        name: state[name].detach().clone() for name in trainable_names if name in state
    }


def restore_lora_state_dict(model: nn.Module, lora_state: Dict[str, Tensor]) -> None:
    if lora_state:
        model.load_state_dict(lora_state, strict=False)


@torch.no_grad()
def validation_hit_at_1(
    *,
    examples: Sequence[Dict[str, Any]],
    dataset: RecDataset,
    storage: Any,
    model: nn.Module,
    tokenizer: Any,
    projector: GatedMLPProjector,
    special_ids: SpecialTokenIds,
    scoring_token_id: int,
    device: torch.device,
    config: Dict[str, Any],
    base_embedding_mean_norm: float,
) -> float:
    train_cfg = config["lora"]
    batch_size = int(config.get("eval", {}).get("batch_size", 8))
    loader = DataLoader(
        ListwiseUserDataset(list(examples)),
        batch_size=max(1, batch_size),
        shuffle=False,
        num_workers=0,
        collate_fn=collate_examples,
        pin_memory=device.type == "cuda",
    )
    was_model_training = model.training
    was_projector_training = projector.training
    model.eval()
    projector.eval()
    positions = []
    try:
        for batch_examples in loader:
            logits, scored_examples = score_batch_by_mode(
                scoring=SCORING_YES_NO,
                examples=batch_examples,
                dataset=dataset,
                storage=storage,
                model=model,
                tokenizer=tokenizer,
                projector=projector,
                special_ids=special_ids,
                scoring_token_id=int(scoring_token_id),
                label_token_ids=None,
                device=device,
                max_prompt_length=int(train_cfg.get("max_prompt_length", 512)),
                soft_token_dropout=0.0,
                rng=None,
                base_embedding_mean_norm=float(base_embedding_mean_norm),
                training=False,
            )
            for row, example in enumerate(scored_examples):
                positions.append(
                    rank_position_from_scores(
                        logits[row],
                        list(map(int, example["candidates"])),
                        int(example["target_item"]),
                    )
                )
    finally:
        if was_model_training:
            model.train()
        if was_projector_training:
            projector.train()
    return (
        float(sum((position == 0 for position in positions)) / len(positions))
        if positions
        else 0.0
    )


@torch.no_grad()
def evaluate(
    *,
    examples: Sequence[Dict[str, Any]],
    dataset: RecDataset,
    storage: Any,
    model: nn.Module,
    tokenizer: Any,
    projector: GatedMLPProjector,
    special_ids: SpecialTokenIds,
    scoring_token_id: int,
    device: torch.device,
    config: Dict[str, Any],
    base_embedding_mean_norm: float,
) -> Dict[str, Any]:
    train_cfg = config["lora"]
    scoring = normalize_scoring(
        str(train_cfg.get("eval_scoring", train_cfg.get("scoring", SCORING_YES_NO)))
    )
    if scoring != SCORING_YES_NO:
        raise ValueError(
            f"Final evaluation requires eval_scoring=yes_no, got {scoring!r}"
        )
    batch_size = int(
        config.get("eval", {}).get("batch_size", train_cfg.get("eval_batch_size", 8))
    )
    loader = DataLoader(
        ListwiseUserDataset(list(examples)),
        batch_size=max(1, batch_size),
        shuffle=False,
        num_workers=0,
        collate_fn=collate_examples,
        pin_memory=device.type == "cuda",
    )
    was_model_training = model.training
    was_projector_training = projector.training
    model.eval()
    projector.eval()
    positions: List[int] = []
    score_file = None
    if DUMP_SCORES_PATH:
        dump_path = Path(str(DUMP_SCORES_PATH))
        dump_path.parent.mkdir(parents=True, exist_ok=True)
        score_file = dump_path.open("w", encoding="utf-8")
    try:
        for batch_examples in tqdm(loader, desc="Final test eval"):
            logits, scored_examples = score_batch_by_mode(
                scoring=scoring,
                examples=batch_examples,
                dataset=dataset,
                storage=storage,
                model=model,
                tokenizer=tokenizer,
                projector=projector,
                special_ids=special_ids,
                scoring_token_id=int(scoring_token_id),
                label_token_ids=None,
                device=device,
                max_prompt_length=int(train_cfg.get("max_prompt_length", 512)),
                soft_token_dropout=0.0,
                rng=None,
                base_embedding_mean_norm=float(base_embedding_mean_norm),
                training=False,
            )
            if score_file is not None:
                for row, example in enumerate(scored_examples):
                    score_file.write(
                        json.dumps(
                            {
                                "user_id": int(example["user_id"]),
                                "candidates": list(map(int, example["candidates"])),
                                "target": int(example["target_item"]),
                                "scores": [float(x) for x in logits[row].tolist()],
                            }
                        )
                        + "\n"
                    )
            for row, example in enumerate(scored_examples):
                positions.append(
                    rank_position_from_scores(
                        logits[row],
                        list(map(int, example["candidates"])),
                        int(example["target_item"]),
                    )
                )
    finally:
        if score_file is not None:
            score_file.close()
        if was_model_training:
            model.train()
        if was_projector_training:
            projector.train()
    return {
        "n_eval": len(positions),
        "positions": positions,
        "metrics": metrics_from_positions(positions, topk=(1, 3, 5)),
    }


def save_projector(
    projector: GatedMLPProjector,
    output_dir: Path,
    config: Dict[str, Any],
    filename: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": projector.state_dict(),
            "input_dim": projector.input_dim,
            "bottleneck_dim": getattr(projector, "bottleneck_dim", 256),
            "hidden_dim": projector.hidden_dim,
            "hidden_dims": list(
                getattr(projector, "hidden_dims", (256, projector.hidden_dim))
            ),
            "output_dim": projector.output_dim,
            "architecture": "gated_mlp_user_item_soft_tokens",
            "config": config,
        },
        output_dir / filename,
    )


def save_artifacts(
    *,
    output_dir: Path,
    model: nn.Module,
    tokenizer: Any,
    projector: GatedMLPProjector,
    config: Dict[str, Any],
    history: List[Dict[str, Any]],
    checkpoint_path: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir / "lora_adapter", save_embedding_layers=False)
    tokenizer.save_pretrained(output_dir)
    save_projector(projector, output_dir, config, "projector.pt")
    metadata = {
        "memory_checkpoint": str(checkpoint_path),
        "history": history,
        "scoring": "listwise option-token logits for training; Yes-token logits for evaluation",
    }
    with (output_dir / "training_history.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)


def default_lora_values(train_cfg: Dict[str, Any]) -> None:
    train_cfg.setdefault("train_batch_size", 16)
    train_cfg.setdefault("gradient_accumulation_steps", 1)
    train_cfg.setdefault("num_workers", 0)
    train_cfg.setdefault("projector_bottleneck_dim", 256)
    train_cfg.setdefault("projector_hidden_dim", 1024)
    train_cfg.setdefault("projector_dropout", 0.0)
    train_cfg.setdefault("lora_lr", 5e-06)
    train_cfg.setdefault("weight_decay", 0.01)
    train_cfg.setdefault("grad_clip", 1.0)
    train_cfg.setdefault("lora_rank", 4)
    train_cfg.setdefault("lora_alpha", 8)
    train_cfg.setdefault("lora_dropout", 0.05)
    train_cfg.setdefault("torch_dtype", "bfloat16")
    train_cfg.setdefault("max_prompt_length", 2048)
    train_cfg.setdefault("logging_steps", 100)
    train_cfg.setdefault("validation_n_users", 400)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train or evaluate the CoVeMem memory reader"
    )
    parser.add_argument("--config", default=str(ROOT / "configs" / "covemem.yaml"))
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--user-memory", dest="user_memory", required=True)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--stage2_epochs", "--stage2-epochs", dest="stage2_epochs", type=int, default=2
    )
    parser.add_argument("--train_batch_size", type=int, default=None)
    parser.add_argument("--grad_accum", type=int, default=None)
    parser.add_argument("--soft-token-dropout", type=float, default=0.1)
    parser.add_argument("--max-users", type=int, default=None)
    parser.add_argument(
        "--scoring", choices=(SCORING_LISTWISE, SCORING_YES_NO), required=True
    )
    parser.add_argument(
        "--eval-scoring", choices=(SCORING_YES_NO,), default=SCORING_YES_NO
    )
    parser.add_argument("--lora-adapter", default=None)
    parser.add_argument("--projector-init", required=True)
    parser.add_argument("--gate-warmup-steps", type=int, default=60)
    parser.add_argument("--train-events-cap", type=int, default=0)
    parser.add_argument("--candidate-mask-prob", type=float, default=0.5)
    parser.add_argument("--projector_lr_scale", type=float, default=20.0)
    parser.add_argument("--hinge-margin", type=float, default=1.0)
    parser.add_argument("--dump-scores", default=None)
    parser.add_argument(
        "--instruction-position", choices=("early", "middle", "late"), default="early"
    )
    parser.add_argument("--history-titles", type=int, default=5)
    return parser.parse_args()


def print_eval_table(dataset_name: str, final_eval: Dict[str, Any]) -> None:
    metrics = final_eval.get("metrics", {})
    print("\n=== Final Test Metrics ===")
    print("| Dataset | n_eval | Hit@1 | Hit@3 | Hit@5 | NDCG@3 | NDCG@5 |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    print(
        f"| {dataset_name} | {int(final_eval.get('n_eval', 0))} | {float(metrics.get('Hit@1', 0.0)):.4f} | {float(metrics.get('Hit@3', 0.0)):.4f} | {float(metrics.get('Hit@5', 0.0)):.4f} | {float(metrics.get('NDCG@3', 0.0)):.4f} | {float(metrics.get('NDCG@5', 0.0)):.4f} |"
    )


def main() -> None:
    global CANDIDATE_MASK_PROB, DUMP_SCORES_PATH, GATE_WARMUP_STEPS, GLOBAL_OPT_STEP
    global HISTORY_SELECT_MODE, HISTORY_TITLES_K, INSTRUCTION_POSITION
    global MEMORY_MAX_CHARS, TRAIN_CANDIDATE_SHUFFLE, TRAIN_EVENTS_CAP
    global HINGE_MARGIN
    args = parse_args()
    training = int(args.stage2_epochs) > 0
    if training and args.scoring != SCORING_LISTWISE:
        raise ValueError("Stage 2 requires scoring=listwise")
    if not training and args.scoring != SCORING_YES_NO:
        raise ValueError("Stage 3 requires scoring=yes_no")
    if training and args.output_dir is None:
        raise ValueError("Stage 2 requires --output_dir")
    if not training and (not args.lora_adapter):
        raise ValueError("Stage 3 requires --lora-adapter")
    config_path = resolve_path(args.config)
    if config_path is None or not config_path.exists():
        raise FileNotFoundError(f"Config not found: {args.config}")
    config = load_config(str(config_path))
    train_cfg = config.setdefault("lora", {})
    vec_cfg = config.setdefault("memory", {})
    default_lora_values(train_cfg)
    if args.eval_batch_size is not None:
        config.setdefault("eval", {})["batch_size"] = int(args.eval_batch_size)
    if args.train_batch_size is not None:
        train_cfg["train_batch_size"] = int(args.train_batch_size)
    if args.grad_accum is not None:
        train_cfg["gradient_accumulation_steps"] = int(args.grad_accum)
    train_cfg.update(
        stage2_epochs=int(args.stage2_epochs),
        scoring=str(args.scoring),
        eval_scoring=SCORING_YES_NO,
        soft_token_dropout=float(args.soft_token_dropout),
        projector_lr_scale=float(args.projector_lr_scale),
        target_modules=list(
            train_cfg.get("target_modules") or ["q_proj", "k_proj", "v_proj", "o_proj"]
        ),
    )
    seed = int(config.get("seed", 42))
    set_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    CANDIDATE_MASK_PROB = float(args.candidate_mask_prob)
    DUMP_SCORES_PATH = args.dump_scores
    GATE_WARMUP_STEPS = int(args.gate_warmup_steps)
    GLOBAL_OPT_STEP = 0
    HISTORY_SELECT_MODE = "target_aware"
    HISTORY_TITLES_K = int(args.history_titles)
    INSTRUCTION_POSITION = str(args.instruction_position)
    HINGE_MARGIN = float(args.hinge_margin)
    MEMORY_MAX_CHARS = 220
    TRAIN_CANDIDATE_SHUFFLE = True
    TRAIN_EVENTS_CAP = max(0, int(args.train_events_cap))
    device = torch.device(
        args.device
        if str(args.device).startswith("cuda") and torch.cuda.is_available()
        else "cpu"
    )
    dataset_name = str(args.dataset)
    data_dir = resolve_path(args.data_dir)
    if data_dir is None:
        raise RuntimeError("Could not resolve data_dir")
    data_file = data_dir / f"{dataset_name}.inter"
    if not data_file.exists():
        raise FileNotFoundError(f"Data file not found: {data_file}")
    user_memory = load_user_memory(resolve_path(args.user_memory), explicit=True)
    dataset = RecDataset(str(data_file), seed=seed)
    load_item_metadata(dataset)
    dataset.load_instructions()
    missing_instructions = sorted(
        set(map(int, dataset.test_data)) - set(map(int, dataset.instructions or {}))
    )
    if missing_instructions:
        raise ValueError(
            f"Missing instructions for {len(missing_instructions)} evaluation users; first ids: {missing_instructions[:5]}"
        )
    examples = build_examples(
        dataset=dataset, user_memory=user_memory, max_users=args.max_users, seed=42
    )
    if not examples:
        raise RuntimeError("No evaluation examples were built")
    train_event_examples: List[Dict[str, Any]] = []
    val_examples: List[Dict[str, Any]] = []
    if training:
        train_event_examples = build_training_event_examples(
            base_examples=examples, dataset=dataset, seed=42
        )
        if not train_event_examples:
            raise RuntimeError("No causal training events were built")
        val_examples = build_validation_examples(
            examples=examples,
            dataset=dataset,
            max_users=int(train_cfg.get("validation_n_users", 400)),
            seed=4242,
        )
    checkpoint_path = find_vecmem_checkpoint(args.checkpoint, "results/**/*_phase1.pt")
    storage = load_vecmem_modules(
        checkpoint_path=checkpoint_path,
        dataset=dataset,
        device=device,
        embed_dim=int(vec_cfg.get("embed_dim", 64)),
    )
    model_name = str(
        train_cfg.get(
            "llm_model_name", vec_cfg.get("llm_model_name", "Qwen/Qwen2.5-7B-Instruct")
        )
    )
    dtype = torch_dtype_from_name(
        str(train_cfg.get("torch_dtype", vec_cfg.get("llm_torch_dtype", "bfloat16"))),
        device,
    )
    model, tokenizer, special_ids = load_lora_model_and_tokenizer(
        model_name=model_name,
        device=device,
        dtype=dtype,
        trust_remote_code=bool(
            train_cfg.get("trust_remote_code", vec_cfg.get("trust_remote_code", False))
        ),
        lora_rank=int(train_cfg.get("lora_rank", 4)),
        lora_alpha=int(train_cfg.get("lora_alpha", 8)),
        lora_dropout=float(train_cfg.get("lora_dropout", 0.05)),
        lora_target_modules=train_cfg["target_modules"],
    )
    scoring_token_id, scoring_token_text = resolve_single_scoring_token(tokenizer)
    print(f"Scoring token: {scoring_token_text!r} id={scoring_token_id}")
    if training:
        label_token_ids, label_token_texts = resolve_listwise_label_tokens(tokenizer)
        train_cfg["listwise_label_token_ids"] = [
            int(token_id) for token_id in label_token_ids
        ]
        train_cfg["listwise_label_token_texts"] = list(label_token_texts)
    norm_stats = embedding_norm_stats(model)
    train_cfg["base_embedding_norm_stats"] = norm_stats
    base_embedding_mean_norm = float(norm_stats["mean"])
    llm_dim = int(model.get_input_embeddings().embedding_dim)
    projector = GatedMLPProjector(
        input_dim=int(vec_cfg.get("embed_dim", 64)),
        bottleneck_dim=int(train_cfg.get("projector_bottleneck_dim", 256)),
        hidden_dim=int(train_cfg.get("projector_hidden_dim", 1024)),
        output_dim=llm_dim,
        dropout=float(train_cfg.get("projector_dropout", 0.0)),
    ).to(device=device, dtype=torch.float32)
    if args.lora_adapter:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file as load_safetensors

        adapter_path = Path(str(args.lora_adapter)) / "adapter_model.safetensors"
        result = set_peft_model_state_dict(model, load_safetensors(str(adapter_path)))
        unexpected = list(getattr(result, "unexpected_keys", []) or [])
        if unexpected:
            raise ValueError(f"Unexpected LoRA keys: {unexpected[:5]}")
        print(f"Loaded LoRA adapter: {adapter_path}")
    projector_state = torch.load(
        str(args.projector_init), map_location="cpu", weights_only=False
    )
    missing, unexpected = projector.load_state_dict(
        projector_state.get("state_dict", projector_state), strict=False
    )
    invalid_missing = [name for name in missing if "out_gate" not in name]
    invalid_unexpected = [name for name in unexpected if "out_gate" not in name]
    if invalid_missing or invalid_unexpected:
        raise ValueError(
            f"Projector mismatch: missing={invalid_missing}, unexpected={invalid_unexpected}"
        )
    if GATE_WARMUP_STEPS > 0:
        with torch.no_grad():
            projector.out_gate.fill_(1.0)
    if training:
        output_dir = resolve_path(args.output_dir)
        if output_dir is None:
            raise RuntimeError("Could not resolve output_dir")
        set_stage_trainability(model, projector)
        lora_lr = float(train_cfg.get("lora_lr", 5e-06))
        projector_lr = lora_lr * float(train_cfg.get("projector_lr_scale", 20.0))
        optimizer = optimizer_for_stage(
            model=model,
            projector=projector,
            projector_lr=projector_lr,
            lora_lr=lora_lr,
            weight_decay=float(train_cfg.get("weight_decay", 0.01)),
        )
        history: List[Dict[str, Any]] = []
        best_val_hit1 = -1e309
        best_val_epoch = 0
        best_projector_state: Optional[Dict[str, Tensor]] = None
        best_lora_state: Optional[Dict[str, Tensor]] = None
        for epoch in range(int(args.stage2_epochs)):
            metrics = train_one_epoch(
                epoch=epoch,
                total_epochs=int(args.stage2_epochs),
                examples=epoch_event_subset(
                    train_event_examples, seed=seed, epoch=epoch
                ),
                dataset=dataset,
                storage=storage,
                model=model,
                tokenizer=tokenizer,
                projector=projector,
                optimizer=optimizer,
                special_ids=special_ids,
                scoring_token_id=scoring_token_id,
                device=device,
                config=config,
                base_embedding_mean_norm=base_embedding_mean_norm,
                rng=random.Random(seed + 20000 + epoch),
            )
            record = {"stage": 2, "epoch": epoch + 1, **metrics}
            history.append(record)
            print(f"[Stage 2] epoch {epoch + 1}/{int(args.stage2_epochs)}: {record}")
            val_hit1 = validation_hit_at_1(
                examples=val_examples,
                dataset=dataset,
                storage=storage,
                model=model,
                tokenizer=tokenizer,
                projector=projector,
                special_ids=special_ids,
                scoring_token_id=scoring_token_id,
                device=device,
                config=config,
                base_embedding_mean_norm=base_embedding_mean_norm,
            )
            print(f"[val-select] epoch {epoch + 1}: Hit@1={val_hit1:.4f}")
            if val_hit1 > best_val_hit1:
                best_val_hit1 = val_hit1
                best_val_epoch = epoch + 1
                best_projector_state = clone_tensor_state_dict(projector.state_dict())
                best_lora_state = trainable_lora_state_dict(model)
        if best_projector_state is None:
            raise RuntimeError("Validation did not produce a checkpoint")
        projector.load_state_dict(best_projector_state)
        restore_lora_state_dict(model, best_lora_state or {})
        print(
            f"[val-select] restored best epoch {best_val_epoch}: Hit@1={best_val_hit1:.4f}"
        )
        save_artifacts(
            output_dir=output_dir,
            model=model,
            tokenizer=tokenizer,
            projector=projector,
            config=config,
            history=history,
            checkpoint_path=checkpoint_path,
        )
        print(f"Saved trained artifacts to {output_dir}; run stage 3 for final metrics")
        return
    final_eval = evaluate(
        examples=examples,
        dataset=dataset,
        storage=storage,
        model=model,
        tokenizer=tokenizer,
        projector=projector,
        special_ids=special_ids,
        scoring_token_id=scoring_token_id,
        device=device,
        config=config,
        base_embedding_mean_norm=base_embedding_mean_norm,
    )
    print_eval_table(dataset_name, final_eval)
    if DUMP_SCORES_PATH:
        print(f"Saved evaluation score dump to {DUMP_SCORES_PATH}")


if __name__ == "__main__":
    main()
