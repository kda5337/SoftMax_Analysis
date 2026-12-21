from __future__ import annotations
from e_i_and_p_i import exp_and_post_ftz_softmax

import math
import torch

BASE, FTZ = "no_ftz", "exp_post_ftz"
PROB_DTYPE = "float16"

def histogram_layout(dtype_name: str) -> dict:
    info = torch.finfo(getattr(torch, dtype_name))
    smallest = info.tiny * info.eps
    last_bin = round(-math.log2(smallest))
    first_subnormal_bin = round(-math.log2(info.tiny)) + 1
    return {"bins": last_bin + 1, "first_subnormal_bin": first_subnormal_bin,
            "tiny": info.tiny, "smallest_subnormal": smallest}


def probability_bins(probs, bins: int):
    _, exponent = torch.frexp(probs.double())
    index = (1 - exponent.long()).clamp(0, bins - 1)
    return torch.where(probs > 0, index, torch.full_like(index, -1))


def nucleus_columns(logits, idx, temperature, top_p, apply_ftz):
    p = exp_and_post_ftz_softmax(logits, temperature=temperature, apply_ftz=apply_ftz).probs.double()
    mass = p.sum(-1, keepdim=True)
    p = torch.where(mass > 0, p / mass, p)
    sorted_p = p.sort(dim=-1, descending=True, stable=True).values
    cumulative = sorted_p.cumsum(dim=-1)
    size = ((cumulative < top_p).sum(-1) + 1).clamp(max=p.shape[-1])
    size = torch.where(mass.squeeze(-1) > 0, size, torch.zeros_like(size))
    target_p = p.gather(-1, idx).squeeze(-1)
    ahead = (p > target_p.unsqueeze(-1)).sum(-1)
    inside = (ahead < size) & (target_p > 0)
    return size, inside


def score_rows(logits, targets, args, layouts):
    idx = targets.unsqueeze(-1)
    scores = logits.float() / args.temperature
    off = exp_and_post_ftz_softmax(logits, temperature=args.temperature, apply_ftz=False)
    on = exp_and_post_ftz_softmax(logits, temperature=args.temperature, apply_ftz=True)

    nll = {}
    for label, result in ((BASE, off), (FTZ, on)):
        p = result.probs
        mass = p.double().sum(-1)
        target_p = p.gather(-1, idx).squeeze(-1).double()
        nll[label] = torch.where((target_p > 0) & (mass > 0), -(target_p / mass).log(),
                                 torch.full_like(target_p, math.inf))

    target_exp = on.exp.gather(-1, idx).squeeze(-1)
    target_stage1 = (target_exp > 0) & (target_exp < torch.finfo(on.exp.dtype).tiny)
    target_final_zero = (off.probs.gather(-1, idx).squeeze(-1) > 0) & (on.probs.gather(-1, idx).squeeze(-1) == 0)
    removed = (off.probs > 0) & (on.probs == 0)
    p64 = off.probs.double()
    cols = {
        "rank_target": (scores > scores.gather(-1, idx)).sum(-1) + 1,
        "target_z_minus_m": (scores.gather(-1, idx).squeeze(-1) - scores.amax(-1)).double(),
        "p_target_no_ftz": off.probs.gather(-1, idx).squeeze(-1).double(),
        "entropy_no_ftz": -(p64 * p64.clamp_min(1e-300).log()).sum(-1),
        "zeros_before_ftz": on.zeros_before_ftz,
        "stage1_flushed_count": on.stage1_flushed,
        "stage1_removed_exp_sum": on.stage1_removed_exp,
        "stage2_flushed_count": on.stage2_flushed,
        "stage2_removed_mass": on.stage2_removed_mass,
        "zeros_after_division": on.zeros_after_division,
        "removed_mass_total": p64.masked_fill(~removed, 0).sum(-1),
        "target_flushed": target_final_zero,
        "target_flushed_stage": torch.where(target_final_zero,
                                            torch.where(target_stage1, 1, 2), 0),
        "sum_overflow": on.sum_overflow | off.sum_overflow,}
    del p64, removed

    bins = layouts[PROB_DTYPE]["bins"]
    index = probability_bins(on.exp, bins)
    valid = index >= 0
    hist = {PROB_DTYPE: torch.bincount(index[valid], minlength=bins)}
    hist_rows = {}
    if args.per_token_histogram:
        rows = torch.zeros(index.shape[0], bins + 1, dtype=torch.int64, device=index.device)
        rows.scatter_add_(1, torch.where(valid, index, torch.full_like(index, bins)),
                          torch.ones_like(index))
        hist_rows[PROB_DTYPE] = rows
    del off, on, index, valid

    if args.nucleus_top_p is not None:
        for suffix, apply_ftz in ((BASE, False), (FTZ, True)):
            size, inside = nucleus_columns(logits, idx, args.nucleus_temperature,
                                           args.nucleus_top_p, apply_ftz)
            cols[f"nucleus_size_{suffix}"] = size
            cols[f"target_in_nucleus_{suffix}"] = inside
    return nll, cols, hist, hist_rows


def segment_stats(nll, cols, sel):
    count = int(sel.sum())
    both = torch.isfinite(nll[BASE]) & torch.isfinite(nll[FTZ])
    row = {"scored": count, "finite_shared_tokens": int((sel & both).sum())}
    for label, values in nll.items():
        part = values[sel]
        total = part.sum().item()
        finite = math.isfinite(total)
        row[f"ppl[{label}]"] = math.exp(total / count) if finite else None
        row[f"nll_sum[{label}]"] = total if finite else None
        row[f"infinite_nll_tokens[{label}]"] = int((~torch.isfinite(part)).sum())
        shared = values[sel & both]
        row[f"ppl_finite[{label}]"] = math.exp(shared.mean().item()) if shared.numel() else None
    diff = nll[FTZ][sel] - nll[BASE][sel]
    finite = torch.isfinite(diff)
    removed = cols["removed_mass_total"][sel]
    stage = cols["target_flushed_stage"][sel]

    def mean(key):
        return cols[key][sel].double().mean().item()

    row["ftz"] = {
        "mean_zeros_before_ftz_per_token": mean("zeros_before_ftz"),
        "mean_stage1_flushed_per_token": mean("stage1_flushed_count"),
        "mean_stage1_removed_exp_sum": mean("stage1_removed_exp_sum"),
        "mean_stage2_flushed_per_token": mean("stage2_flushed_count"),
        "mean_stage2_removed_mass": mean("stage2_removed_mass"),
        "mean_zeros_after_division_per_token": mean("zeros_after_division"),
        "mean_removed_mass_total": removed.mean().item(),
        "max_removed_mass_total": removed.max().item(),
        "target_flushed_tokens": int(cols["target_flushed"][sel].sum()),
        "target_flushed_stage1": int((stage == 1).sum()),
        "target_flushed_stage2": int((stage == 2).sum()),
        "sum_overflow_tokens": int(cols["sum_overflow"][sel].sum()),
        "max_abs_nll_change_finite": diff[finite].abs().max().item() if finite.any() else None,}
    return row


def describe(pairs):
    if not pairs:
        return None
    v = torch.tensor([p for p, _ in pairs], dtype=torch.float64)
    w = torch.tensor([c for _, c in pairs], dtype=torch.float64)
    return {"count": len(pairs), "mean": v.mean().item(),
            "std": v.std().item() if len(pairs) > 1 else None,
            "min": v.min().item(), "max": v.max().item(),
            "weighted_mean": ((v * w).sum() / w.sum()).item(),}


def aggregate(segments, n):
    agg = {"segments": len(segments),
           "full_segments": sum(s["scored"] == n - 1 for s in segments),
           "last_segment_scored": segments[-1]["scored"],}
    for kind in ("ppl", "ppl_finite"):
        for label in (BASE, FTZ):
            vals = [(s[f"{kind}[{label}]"], s["scored"]) for s in segments
                    if s[f"{kind}[{label}]"] is not None]
            agg[f"{kind}[{label}]"] = describe(vals)
            agg[f"{kind}_none_segments[{label}]"] = len(segments) - len(vals)
        diffs = [(s[f"{kind}[{FTZ}]"] - s[f"{kind}[{BASE}]"], s["scored"]) for s in segments
                 if s[f"{kind}[{FTZ}]"] is not None and s[f"{kind}[{BASE}]"] is not None]
        agg[f"{kind}_diff"] = describe(diffs)
    return agg


def summarize(nll, cols, positions, segment_ids, n):
    overall = segment_stats(nll, cols, torch.ones_like(positions, dtype=torch.bool))
    segments = []
    for b in segment_ids.unique(sorted=True).tolist():
        sel = segment_ids == b
        segments.append({"segment": b,
                         "first_position": int(positions[sel].min()),
                         "last_position": int(positions[sel].max()),
                         **segment_stats(nll, cols, sel)})
    by_size = [{"segment_size": n, "segments": segments, "aggregate": aggregate(segments, n)}]
    return {"overall": overall, "by_size": by_size}
