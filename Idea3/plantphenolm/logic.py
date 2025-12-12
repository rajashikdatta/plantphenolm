from typing import Dict, Any, List, Optional
from collections import defaultdict


def distance_weighted_vote(neighbors: List[Dict[str, Any]], eps: float = 1e-6) -> Dict[str, float]:
    """Compute distance-weighted vote scores for each genotype from neighbors."""
    scores = defaultdict(float)
    for n in neighbors:
        g = str(n.get("genotype", "UNKNOWN"))
        d = float(n.get("distance", 1.0))
        scores[g] += 1.0 / (d + eps)
    return dict(scores)


def rerank_candidates(
    topk: List[Dict[str, Any]],
    labeled_neighbors: List[Dict[str, Any]],
    alpha: float = 0.7,
) -> List[Dict[str, Any]]:
    """
    Rerank candidates using classifier probability + neighbor evidence.
    alpha: weight on classifier prob; (1-alpha): weight on neighbor vote.
    Returns: list sorted by combined score.
    """
    vote = distance_weighted_vote(labeled_neighbors)
    # Normalize vote scores
    max_vote = max(vote.values()) if vote else 1.0
    
    out = []
    for c in topk:
        g = str(c["genotype"])
        p = float(c["prob"])
        v = float(vote.get(g, 0.0)) / max(max_vote, 1e-6)  # normalized vote
        score = alpha * p + (1 - alpha) * v
        out.append({**c, "vote": v, "score": score})
    out.sort(key=lambda x: x["score"], reverse=True)
    return out


def compute_decision_confidence(
    reranked: List[Dict[str, Any]],
    labeled_neighbors: List[Dict[str, Any]],
    min_prob_strict: float = 0.90,
    min_prob_relaxed: float = 0.85,
    min_margin: float = 0.20,
    min_vote_frac: float = 0.55,
    min_vote_frac_strong: float = 0.60,
) -> Dict[str, Any]:
    """
    Determine if prediction is confident or uncertain based on evidence.
    "Certain" if EITHER:
      - (prob >= 0.85 AND vote_frac >= 0.60) - strong vote dominance compensates
      - (prob >= 0.90 AND margin >= 0.20 AND vote_frac >= 0.55) - all conditions met
    Returns dict with decision info: certain/uncertain, and reason.
    """
    if len(reranked) < 2:
        return {"decision": "certain", "reason": "single_candidate", "prob_gap": 1.0, "vote_frac": 1.0}
    
    top1 = reranked[0]
    top2 = reranked[1]
    
    # Classifier probability margin
    top1_prob = float(top1["prob"])
    margin = top1_prob - float(top2["prob"])
    
    # Vote fraction (how dominant top genotype is in neighbor evidence)
    vote_sum = sum(float(c.get("vote", 0.0)) for c in reranked)
    vote_frac = float(top1.get("vote", 0.0)) / vote_sum if vote_sum > 0 else 0.0
    
    # Neighbor count support (raw count-based)
    total_neighbors = len(labeled_neighbors)
    top1_neighbors = sum(1 for n in labeled_neighbors if str(n.get("genotype")) == str(top1["genotype"]))
    neighbor_support = top1_neighbors / max(total_neighbors, 1)
    
    # Decision: "certain" if EITHER condition is met
    # Condition 1: Strong vote dominance with decent probability
    # Condition 2: High probability with all thresholds met
    is_certain = (
        (top1_prob >= min_prob_relaxed and vote_frac >= min_vote_frac_strong) or
        (top1_prob >= min_prob_strict and margin >= min_margin and vote_frac >= min_vote_frac)
    )
    
    if is_certain:
        return {
            "decision": "certain",
            "reason": "strong_evidence",
            "prob": top1_prob,
            "prob_gap": margin,
            "vote_frac": vote_frac,
            "neighbor_support": neighbor_support,
        }
    
    # Otherwise: uncertain with detailed reason (include thresholds for reproducibility)
    reasons = []
    if top1_prob < min_prob_relaxed:
        reasons.append(f"low_prob ({top1_prob:.3f} < τ_prob={min_prob_relaxed})")
    elif top1_prob < min_prob_strict and vote_frac < min_vote_frac_strong:
        reasons.append(f"moderate_prob ({top1_prob:.3f}) + weak_vote ({vote_frac:.2f} < τ_vote={min_vote_frac_strong})")
    if margin < min_margin:
        reasons.append(f"small_margin ({margin:.3f} < τ_gap={min_margin})")
    if vote_frac < min_vote_frac:
        reasons.append(f"weak_vote_dominance ({vote_frac:.2f} < τ_vote={min_vote_frac})")
    
    return {
        "decision": "uncertain",
        "reason": " + ".join(reasons) if reasons else "ambiguous_evidence",
        "recommendation": "return_top_k",
        "prob": top1_prob,
        "prob_gap": margin,
        "vote_frac": vote_frac,
        "neighbor_support": neighbor_support,
    }


def enforce_choice_in_topk(topk: List[Dict[str, Any]], chosen: str) -> bool:
    return chosen in {x["genotype"] for x in topk}


def enforce_min_prob(topk: List[Dict[str, Any]], chosen: str, min_prob: float = 0.0) -> bool:
    p = {x["genotype"]: float(x["prob"]) for x in topk}
    return p.get(chosen, -1.0) >= min_prob


def enforce_not_contradict(prev_state: Optional[Dict[str, Any]], chosen: str, allow_revision: bool = False) -> bool:
    """
    Multi-turn constraint:
      If we already committed to a genotype earlier, don't contradict unless allow_revision=True.
    """
    if prev_state is None:
        return True
    prev = prev_state.get("committed_genotype")
    if prev is None:
        return True
    if allow_revision:
        return True
    return chosen == prev


def apply_hard_constraints(
    topk: List[Dict[str, Any]],
    proposed: str,
) -> str:
    """
    Hard constraint: if proposed not in top-k, override to top-1.
    """
    if not enforce_choice_in_topk(topk, proposed):
        return topk[0]["genotype"]
    return proposed
