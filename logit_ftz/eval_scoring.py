from __future__ import annotations
from e_i_and_p_i import exp_and_post_ftz_softmax

import math
import torch

REF, BASE, FTZ = "ref_fp32", "no_ftz", "exp_post_ftz"
LABELS = (REF, BASE, FTZ)
COMPARE = (BASE, FTZ)
PROB_DTYPE = "float16"


def score_rows(logits, targets, temperature):
    idx = targets.unsqueeze(-1)
    z = logits.float() / temperature
    nll = {REF: (torch.logsumexp(z, dim=-1) - z.gather(-1, idx).squeeze(-1)).double()}
    del z
    for label, apply_ftz in ((BASE, False), (FTZ, True)):
        p = exp_and_post_ftz_softmax(logits, temperature=temperature, apply_ftz=apply_ftz).probs
        mass = p.double().sum(-1)
        target_p = p.gather(-1, idx).squeeze(-1).double()
        nll[label] = torch.where((target_p > 0) & (mass > 0), -(target_p / mass).log(),
                                 torch.full_like(target_p, math.inf))
    return nll


def ppl_stats(nll, sel):
    count = int(sel.sum())
    finite = sel.clone()
    for label in COMPARE:
        finite &= torch.isfinite(nll[label])
    row = {"scored": count, "finite_tokens": int(finite.sum())}
    for label in LABELS:
        part = nll[label][sel]
        total = part.sum().item()
        zeros = int((~torch.isfinite(part)).sum())
        shared = nll[label][finite]
        row[f"ppl[{label}]"] = math.exp(total / count) if math.isfinite(total) else None
        row[f"zero_targets[{label}]"] = zeros
        row[f"zero_rate[{label}]"] = zeros / count
        row[f"ppl_finite[{label}]"] = math.exp(shared.mean().item()) if shared.numel() else None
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
           "full_segments": sum(s["last_position"] == (s["segment"] + 1) * n - 1 for s in segments),
           "last_segment_scored": segments[-1]["scored"],}
    for kind in ("ppl", "ppl_finite"):
        for label in LABELS:
            vals = [(s[f"{kind}[{label}]"], s["scored"]) for s in segments
                    if s[f"{kind}[{label}]"] is not None]
            agg[f"{kind}[{label}]"] = describe(vals)
            agg[f"{kind}_inf_segments[{label}]"] = len(segments) - len(vals)
    return agg


def summarize(nll, positions, segment_ids, n):
    overall = ppl_stats(nll, torch.ones_like(positions, dtype=torch.bool))
    segments = []
    for b in segment_ids.unique(sorted=True).tolist():
        sel = segment_ids == b
        segments.append({"segment": b,
                         "first_position": int(positions[sel].min()),
                         "last_position": int(positions[sel].max()),
                         **ppl_stats(nll, sel)})
    return {"segment_size": n, "overall": overall, "segments": segments,
            "aggregate": aggregate(segments, n)}
