"""Read-only comparison against one recent submission, independent of speed matching."""

import math

from lp_trainer.components.adapters import PROJECTION_METHODS
from lp_trainer.identity import OPTIONAL_DEFAULTS

# Resolved submissions made before 0.5.2 used the +3% gate. Opening their
# workflow today fills the new field from the current engine instead.
LEGACY_CACHE_POLICY = "speed"

# Only display settings relevant to training. Keep paths, prompts and other free
# text out of preflight, even when old configurations contain stale resources.
_SECTIONS = {
    "training": ("max_steps max_epochs extra_steps batch_size gradient_accumulation_steps "
                 "optimizer learning_rate schedule warmup_steps warmup_ratio warmup_start_ratio hold_steps "
                 "min_lr_ratio lr_cycles lr_power weight_decay max_grad_norm precision adapter_precision "
                 "gradient_checkpointing max_batch_tokens token_bucketing dynamic_batch_size drop_last "
                 "seed beta1 beta2 eps momentum nesterov ns_steps adjust_lr_fn muon_batch muon_update "
                 "muon_momentum_precision muon_orthogonalization_precision adamw_update "
                 "adafactor_clip_threshold prodigy_d_coef prodigy_safeguard_warmup prodigy_bias_correction "
                 "moss_loss_by_noise moss_clean_end moss_clean_min moss_clean_max moss_clean_window moss_residual_interval "
                 "timestep time_shift sigma_mu sigma_std sigma_cutoff uniform_mix full_noise_prob weighting "
                 "loss huber_delta gradient_every gradient_top_k "
                 "ema_window ema_device save_every save_every_epochs checkpoint_every checkpoint_every_epochs "
                 "checkpoint_at_end checkpoint_minutes checkpoint_keep checkpoint_reserve_gib"),
    "lora": ("rank block_ranks alpha targets blocks projections up_lr_ratio dora dora_lr_ratio mod_rank mod_alpha dropout rank_dropout "
             "module_dropout down_init svd_solver svd_drop_loud svd_slice svd_slice_count calibration_samples"),
    "lokr": "rank alpha factor targets blocks projections dropout rank_dropout module_dropout",
    "loha": "rank alpha targets blocks projections dropout module_dropout",
    "boft": "block_size stages constraint targets blocks projections",
    "data": ("resolution megapixels resolutions buckets bucket_step max_tokens caption_format caption_dropout flip repeats weight sampling_share "
             "alpha_mask mask_invert mask_floor regularization recursive validation_split validation_every "
             "validation_limit validation_only validation_seed"),
    "runtime": ("compute_mode base_storage kernel_mode weight_prefetch prefetch_batches low_vram auto_offload reuse_base "
                "offload_blocks activation_offload activation_cache_mib adaptive_cache adaptive_cache_policy auto_checkpoint vram_budget_gib "
                "moss_cache_policy moss_frozen_ffn moss_gate_gradient moss_residual_fusion moss_tile_order moss_lokr_backward "
                "moss_single_attention moss_fp32_residual moss_residual_rotation train_reserve_gib moss_flash_varlen async_activation_offload attention_backend int8_gemm nvfp4_backward lora_forward lora_backward "
                "lora_down lora_int8_projections moss_int8_split moss_input_fusion lokr_mix lokr_projection "
                "norm_rope int8_decode convrot fp8_decode fp8_gemm grouped_gemm nvfp4_forward "
                "ffn_chunk_rows ffn_gate_cache vae_tiling vae_batch_size text_encoder_batch_size "
                "ram_cache_mib text_reserve_gib vae_encode_cpu kernel_profile"),
    "output": "precision export_ema dora_format",
}


# Parsed epoch configurations still contain a default max_steps. Mirror
# the actual training plan and never compare that inactive value.
_MODES = {
    "training": (("max_epochs", "max_steps"), ("warmup_ratio", "warmup_steps")),
    "data": (("megapixels", "resolution", "resolutions"),),
}


def _active(settings, keys):
    if "resolutions" in keys and isinstance(sides := settings.get("resolutions"), list) and sides and all(
        type(n) is int and 64 <= n <= 2048 for n in sides
    ):
        return "resolutions"
    return next((k for k in keys if type(n := settings.get(k)) in (int, float)
                 and 0 < n < 1e12 and math.isfinite(n)), None)


def _rates(raw):
    from lp_trainer.components.rates import ranges
    from lp_trainer.files import UserError

    try:
        rows = ranges(raw)
    except UserError:
        return "格式异常"
    return "、".join(f"{r['start']}–{r['end']} × {r['ratio']:g}" for r in rows) or "全部 × 1"


def previous_settings(section, recorded, current):
    """Compare only the settings that applied when a prior run actually ran."""
    values = {**OPTIONAL_DEFAULTS.get(section, {}), **recorded}
    if section == "runtime":
        if recorded.get("adaptive_cache") and current.get("adaptive_cache"):
            values["adaptive_cache_policy"] = recorded.get("adaptive_cache_policy", LEGACY_CACHE_POLICY)
        else:
            values.pop("adaptive_cache_policy", None)
    return values


def compare(row, old, current, identity, hashes):
    changes = []
    for section, names in _SECTIONS.items():
        new = current.get(section)
        settings = old.get(section)
        if not isinstance(new, dict) or not isinstance(settings, dict):
            continue
        previous = previous_settings(section, settings, new)
        skip = set()
        if section in PROJECTION_METHODS:
            before, after = settings.get("block_lr", []), new.get("block_lr", [])
            if before != after:
                changes.append(dict(key=section + ".block_lr", before=_rates(before), after=_rates(after)))
        if section == "output" and not (current.get("lora") or {}).get("dora"):
            skip.add("dora_format")
        for pair in _MODES.get(section, ()):
            if "max_steps" in pair and (settings.get("stages") or new.get("stages")):
                skip.update(pair)
                continue
            before_key, after_key = _active(settings, pair), _active(new, pair)
            if not before_key or not after_key:
                continue
            if before_key == after_key:
                skip.update(k for k in pair if k != after_key)
                continue
            changes.append(dict(key=f"{section}.{after_key}", before_key=f"{section}.{before_key}",
                                before=settings[before_key], after=new[after_key]))
            skip.update(pair)
        for key in names.split():
            if key in skip or key not in new:
                continue
            before = previous.get(key)
            after = new[key]
            if before == after or before is None:
                continue
            if isinstance(before, float) and not math.isfinite(before):
                continue
            if not isinstance(before, (bool, float, int, str, list)):
                continue
            if isinstance(before, list) and (len(before) > 256 or
                                             any(type(x) not in (int, str) for x in before)):
                continue
            changes.append(dict(key=f"{section}.{key}", before=before, after=after))
    staged = old.get("training", {}).get("stages", []) != current.get("training", {}).get("stages", [])
    return dict(id=row["id"], name=row["name"], status=row["status"], updated=row["updated"],
                changed_data=row["dataset"] != identity.get("data"),
                changed_model=hashes != identity.get("hashes"),
                changed_groups=old.get("lora", {}).get("groups", []) != current.get("lora", {}).get("groups", []),
                changes=changes, **({"changed_stages": True} if staged else {}))

