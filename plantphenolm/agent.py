import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from openai import OpenAI

from .logic import apply_hard_constraints, enforce_not_contradict, rerank_candidates, compute_decision_confidence
from .tools import PlantPhenoTools


def _safe_json_loads(s: str) -> Dict[str, Any]:
    try:
        return json.loads(s)
    except Exception:
        # Try to extract first {...} block
        start = s.find("{")
        end = s.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(s[start:end+1])
            except Exception:
                return {}
        return {}


def canonicalize_to_candidates(proposed: str, candidates: List[str]) -> Tuple[str, bool]:
    """
    Canonicalize LLM output to match candidate format.
    Returns (canonicalized_genotype, was_changed).
    """
    proposed = (proposed or "").strip()
    if proposed in candidates:
        return proposed, False

    # Remove trailing .0 from both sides
    p_norm = proposed[:-2] if proposed.endswith(".0") else proposed
    for c in candidates:
        c_norm = c[:-2] if c.endswith(".0") else c
        if p_norm == c_norm:
            return c, False  # Not a real override, just format normalization

    # Numeric equivalence fallback
    try:
        pv = float(proposed)
        for c in candidates:
            try:
                if abs(float(c) - pv) < 1e-9:
                    return c, False  # Not a real override, just format normalization
            except:
                pass
    except:
        pass

    # No match found, return top-1 as fallback
    return candidates[0] if candidates else proposed, True


@dataclass
class PlantPhenoLMConfig:
    model_name: str = "gpt-4o-mini"
    temperature: float = 0.2
    max_tokens: int = 400
    enable_api: bool = True


SYSTEM_PROMPT = """
You are PlantPhenoLM, a phenotype-to-genotype reasoning model.

You MUST follow these rules:
1) You can call tools to obtain candidate genotypes and evidence.
2) Your final output MUST be valid JSON with exactly these keys:
   - "predicted_genotype": string
   - "confidence": number in [0,1]
   - "candidates": list of { "genotype": string, "prob": number }
   - "evidence": object with:
       - "nearest_neighbors": list of { "plant_id": string, "distance": number, "genotype": string }
       - "profile": object (optional genotype profile)
   - "rationale": short text (1-4 sentences)
   - "consistency": object with:
       - "chosen_in_topk": boolean
       - "contradiction_with_history": boolean
       - "overridden_by_constraints": boolean
3) The chosen genotype MUST be one of the top-k candidates from tools. If you want something else, choose the closest candidate.
4) Be concise and grounded. Do not invent numeric evidence.

Return JSON only. No extra text.
""".strip()


TOOLS_SPEC = [
    {
        "type": "function",
        "function": {
            "name": "get_topk_genotypes",
            "description": "Get top-k genotype candidates with probabilities from the baseline phenotype->genotype classifier.",
            "parameters": {
                "type": "object",
                "properties": {
                    "k": {"type": "integer", "default": 5}
                },
                "required": ["k"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_nearest_plants",
            "description": "Retrieve k nearest plants from the training set as evidence, based on the plant feature vector.",
            "parameters": {
                "type": "object",
                "properties": {
                    "k": {"type": "integer", "default": 5}
                },
                "required": ["k"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "attach_neighbor_labels",
            "description": "Attach genotype labels to neighbor plant IDs returned by get_nearest_plants.",
            "parameters": {
                "type": "object",
                "properties": {
                    "neighbors": {
                        "type": "array",
                        "items": {"type": "string"}
                    }
                },
                "required": ["neighbors"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_genotype_profile",
            "description": "Fetch an optional genotype profile/centroid summary for interpretability.",
            "parameters": {
                "type": "object",
                "properties": {
                    "genotype": {"type": "string"}
                },
                "required": ["genotype"]
            }
        }
    }
]


class PlantPhenoLM:
    """
    LLM-backed predictor that:
      - queries deterministic tools (top-k, neighbors, profiles)
      - selects genotype under constraints
      - outputs structured JSON
    """

    def __init__(self, cfg: PlantPhenoLMConfig, tools: PlantPhenoTools):
        self.cfg = cfg
        self.tools = tools
        self.client = OpenAI()
        self.state: Dict[str, Any] = {}  # multi-turn state, optional

        self._x_row_df: Optional[pd.DataFrame] = None  # bound per prediction

    def _execute_tool(self, name: str, arguments: Dict[str, Any]) -> Any:
        if name == "get_topk_genotypes":
            return self.tools.get_topk_genotypes(self._x_row_df, k=int(arguments.get("k", 5)))
        if name == "get_nearest_plants":
            # Pass current plant_id to prevent self-neighbor leakage
            exclude_plant_id = self._x_row_df.index[0] if len(self._x_row_df) > 0 else None
            return self.tools.get_nearest_plants(self._x_row_df, k=int(arguments.get("k", 5)), exclude_plant_id=str(exclude_plant_id) if exclude_plant_id else None)
        if name == "attach_neighbor_labels":
            return self.tools.attach_neighbor_labels(arguments.get("neighbors", []))
        if name == "get_genotype_profile":
            return self.tools.get_genotype_profile(str(arguments.get("genotype", "")))
        return {"error": f"Unknown tool: {name}"}

    def _chat(self, messages: List[Dict[str, Any]], tools_spec: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        if not self.cfg.enable_api:
            # deterministic fallback: choose top-1
            topk = self.tools.get_topk_genotypes(self._x_row_df, k=5)
            chosen = topk[0]["genotype"]
            return {
                "fallback": True,
                "result": {
                    "predicted_genotype": chosen,
                    "confidence": float(topk[0]["prob"]),
                    "candidates": topk,
                    "evidence": {"nearest_neighbors": [], "profile": {}},
                    "rationale": "API disabled; returning top-1 from baseline classifier.",
                    "consistency": {
                        "chosen_in_topk": True,
                        "contradiction_with_history": False,
                        "overridden_by_constraints": False,
                    }
                }
            }

        kwargs = dict(
            model=self.cfg.model_name,
            messages=messages,
            temperature=self.cfg.temperature,
            max_tokens=self.cfg.max_tokens,
        )
        if tools_spec is not None:
            kwargs["tools"] = tools_spec
            kwargs["tool_choice"] = "auto"

        resp = self.client.chat.completions.create(**kwargs)
        return json.loads(resp.model_dump_json())

    def predict(
        self,
        x_row_df: pd.DataFrame,
        topk_k: int = 5,
        nn_k: int = 5,
        allow_revision: bool = False,
    ) -> Dict[str, Any]:
        """
        Predict genotype for one plant vector (1-row DataFrame aligned to schema).
        """
        self._x_row_df = x_row_df

        messages: List[Dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        # give a small user instruction (no raw data text needed)
        messages.append({
            "role": "user",
            "content": (
                f"Predict genotype from the plant phenotype vector. "
                f"Use tools: topk_k={topk_k}, nn_k={nn_k}. "
                f"Respect constraints."
            )
        })

        # 1st call (tool proposals)
        r1 = self._chat(messages, tools_spec=TOOLS_SPEC)
        m1 = r1["choices"][0]["message"]
        tool_calls = m1.get("tool_calls") or []
        messages.append(m1)

        tool_cache: Dict[str, Any] = {}
        last_neighbors = None

        # execute tool calls (possibly multiple)
        for tc in tool_calls:
            name = tc["function"]["name"]
            args = _safe_json_loads(tc["function"].get("arguments", "{}"))
            # Force useful args for key tools if missing
            if name == "get_topk_genotypes":
                args["k"] = int(args.get("k", topk_k))
            if name == "get_nearest_plants":
                args["k"] = int(args.get("k", nn_k))

            result = self._execute_tool(name, args)

            if name == "get_nearest_plants":
                last_neighbors = result

            tool_cache[name] = result

            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "name": name,
                "content": json.dumps(result),
            })

        # If model didn't call tools, we still supply essential evidence via user message:
        forced_context = {}
        exclude_plant_id = str(self._x_row_df.index[0]) if len(self._x_row_df) > 0 else None
        
        if "get_topk_genotypes" not in tool_cache:
            topk = self.tools.get_topk_genotypes(self._x_row_df, k=topk_k)
            tool_cache["get_topk_genotypes"] = topk
            forced_context["get_topk_genotypes"] = topk

        if "get_nearest_plants" not in tool_cache:
            neighbors = self.tools.get_nearest_plants(self._x_row_df, k=nn_k, exclude_plant_id=exclude_plant_id)
            tool_cache["get_nearest_plants"] = neighbors
            forced_context["get_nearest_plants"] = neighbors
            last_neighbors = neighbors

        if "attach_neighbor_labels" not in tool_cache:
            labeled = self.tools.attach_neighbor_labels(last_neighbors or [])
            tool_cache["attach_neighbor_labels"] = labeled
            forced_context["attach_neighbor_labels"] = labeled

        # Add forced context as a user message if any tools were missing
        if forced_context:
            context_text = "Here is the essential tool data:\n" + json.dumps(forced_context, indent=2)
            messages.append({
                "role": "user",
                "content": context_text
            })

        # 2nd call (final answer)
        r2 = self._chat(messages, tools_spec=None)
        m2 = r2["choices"][0]["message"]
        out = _safe_json_loads(m2.get("content", ""))

        # Enforce constraints
        topk = tool_cache["get_topk_genotypes"]
        cands = [x["genotype"] for x in topk]
        
        raw_proposed = str(out.get("predicted_genotype", "")).strip()
        
        # Helper to normalize genotype labels for comparison
        def normalize_genotype(s: str) -> str:
            s = s.strip()
            # Remove trailing .0
            if s.endswith(".0"):
                s = s[:-2]
            # Try to extract just the number if it's embedded in text
            import re
            match = re.search(r'(\d+(?:\.\d+)?)', s)
            if match:
                num_str = match.group(1)
                # Remove trailing .0 from extracted number too
                if num_str.endswith(".0"):
                    num_str = num_str[:-2]
                return num_str
            return s
        
        # Canonicalize raw to one of the candidate labels if it's equivalent (e.g., "3" -> "3.0")
        proposed = raw_proposed
        raw_norm = normalize_genotype(raw_proposed)
        for c in cands:
            if raw_norm == normalize_genotype(c):
                proposed = c
                break
        
        # Rerank candidates using classifier prob + neighbor evidence
        labeled_neighbors = tool_cache.get("attach_neighbor_labels", [])
        reranked = rerank_candidates(topk, labeled_neighbors, alpha=0.7)
        
        # Compute decision confidence (certain vs uncertain)
        decision_info = compute_decision_confidence(reranked, labeled_neighbors)
        
        # Use reranked top-1 as the chosen genotype (unless LLM proposed something valid)
        if proposed in cands:
            chosen = proposed
        else:
            chosen = reranked[0]["genotype"] if reranked else topk[0]["genotype"]
        
        chosen = apply_hard_constraints(topk, chosen)
        
        # Overridden means: we actually changed the model's semantic choice (not just formatting)
        # True only if raw was empty OR normalized values are different
        overridden = (raw_proposed == "") or (normalize_genotype(raw_proposed) != normalize_genotype(chosen))

        contradiction_ok = enforce_not_contradict(self.state, chosen, allow_revision=allow_revision)
        contradiction_with_history = not contradiction_ok
        if contradiction_with_history:
            # If contradiction and revision not allowed, force previous genotype
            prev = self.state.get("committed_genotype")
            if prev and prev in {x["genotype"] for x in topk}:
                chosen = prev
                overridden = True

        # Confidence: use prob from topk if exists
        prob_map = {x["genotype"]: float(x["prob"]) for x in topk}
        confidence = float(prob_map.get(chosen, 0.0))

        # Always attach genotype profile for chosen genotype
        genotype_profile = self.tools.get_genotype_profile(chosen)

        # Force rationale if empty (deterministic fallback)
        rationale = str(out.get("rationale", "")).strip()
        if not rationale:
            # Synthesize rationale from top-1 prob + neighbor votes
            neighbors = tool_cache.get("attach_neighbor_labels", [])
            neighbor_votes = {}
            for n in neighbors:
                g = n.get("genotype", "UNKNOWN")
                neighbor_votes[g] = neighbor_votes.get(g, 0) + 1
            
            top_neighbor = max(neighbor_votes.items(), key=lambda x: x[1])[0] if neighbor_votes else "N/A"
            neighbor_support = neighbor_votes.get(chosen, 0)
            
            rationale = (
                f"Predicted genotype {chosen} with {confidence:.2%} confidence from classifier. "
                f"Top neighbor vote: {top_neighbor}. "
                f"{neighbor_support}/{len(neighbors)} neighbors support this genotype."
            )

        # Build final structured response (clean, strict)
        final = {
            "predicted_genotype": chosen,
            "confidence": confidence,
            "decision": decision_info["decision"],  # "certain" or "uncertain"
            "decision_reason": decision_info.get("reason", ""),
            "candidates": reranked if reranked else topk,  # Use reranked candidates with scores
            "evidence": {
                "nearest_neighbors": tool_cache.get("attach_neighbor_labels", []),
                "profile": genotype_profile,
            },
            "rationale": rationale[:500],
            "consistency": {
                "chosen_in_topk": (chosen in {x["genotype"] for x in topk}),
                "contradiction_with_history": contradiction_with_history,
            }
        }

        # Update state
        self.state["committed_genotype"] = chosen
        self.state["last_topk"] = topk
        self.state["last_neighbors"] = tool_cache.get("attach_neighbor_labels", [])

        return final
