"""
Experiment VII (v2 — Ab Imo Spectral Fusion):
The Dynamic Homeostatic Interiority Governor (`homeostatic_governor.py`).

Unifies the Augustinian Triadic Sensor with *Ab Imo* Spectral Stratigraphy:
  1. MEMORIA (M_t)       : Residual trajectory recurrence max_{k>=3} cos(h_t, h_{t-k})
                           + generated-stream 3-gram echo detection.
  2. INTELLIGENTIA (I_t) : Self-generated vs. Seed-prompt attention share A_self / (A_seed + A_self)
                           + seed-anchor peak concentration C_seed(t).
  3. VOLUNTAS (V_t)      : Predictive logit Shannon entropy H(P_t).
  4. IMUM STRATIGRAPHY   : Live SVD decomposition of h_t against the sliding context trajectory
                           window H_{t-16..t-1}:
                               h_t = h_t^{summum} (Top-k Surface Wave) + h_t^{imo} (Basal Floor)

Actuation Architecture:
  - Causal Step-to-Step EMA Head-Gain Modulation (t -> t+1):
      * Context-Anchor / Induction Retrieval : (γ_mem = 0.35, γ_rem = 1.40)
      * Balanced Discursive Flow (Set-point) : (γ_mem = 0.50, γ_rem = 1.00)
      * Self-Fixation Damping                : (γ_mem = 1.20, γ_rem = 0.60)
  - Continuous Surface-Wave Skimming:
      * Whenever Summum surface energy exceeds 72% during non-copy discursive flow,
        gently attenuates the surface wave (α_summum = 0.65) so the basal floor breathes.
  - Dual-Stage Reflexive 'Reditio' Intra-Step Re-Evaluation:
      * Stage 1 (Parametric Escape Pulse)    : Re-evaluates step t with (γ_mem = 1.45, γ_rem = 0.35).
      * Stage 2 (Deep *Ab Imo* Projection)   : Replaces single-vector Gram-Schmidt with full
                                               Trajectory *Ab Imo* Spectral Projection
                                               (α_summum = 0.28, k = 3 surface PCs), scraping away
                                               the surface limit-cycle plane while preserving the
                                               grammatical carrier wave.
"""

import json
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from surgical_head_intervention import ngram_diversity
from dose_response_curve import rank_all_208_heads
from interiority_steering import DifferentialHeadSteering
from imum_probe import decompose_summum_vs_imum


class HomeostaticInteriorityGovernor:
    """
    Closed-loop Triadic + Ab-Imo Spectral Governor.
    """

    def __init__(
        self,
        model,
        tokenizer,
        memoria_heads: list[tuple[int, int]],
        reminiscentia_heads: list[tuple[int, int]],
        ema_alpha: float = 0.50,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        self.memoria_heads = memoria_heads
        self.reminiscentia_heads = reminiscentia_heads
        self.ema_alpha = ema_alpha

    def _build_gains(self, g_mem: float, g_rem: float) -> dict[tuple[int, int], float]:
        gains = {}
        for h in self.memoria_heads:
            gains[h] = g_mem
        for h in self.reminiscentia_heads:
            gains[h] = g_rem
        return gains

    @torch.no_grad()
    def _forward_with_gains(self, input_ids: torch.Tensor, g_mem: float, g_rem: float):
        gains = self._build_gains(g_mem, g_rem)
        with DifferentialHeadSteering(self.model, gains):
            out = self.model(
                input_ids=input_ids,
                output_hidden_states=True,
                output_attentions=True,
                use_cache=True,
            )
        return out

    def _project_logits_from_hidden(self, h_vec: torch.Tensor) -> torch.Tensor:
        """Projects a residual vector through lm_head (with Gemma-2 softcapping)."""
        h_dev = h_vec.to(device=self.device, dtype=self.model.dtype).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            logits = self.model.lm_head(h_dev)[0, 0, :].float().cpu()
            if getattr(self.model.config, "final_logit_softcapping", None) is not None:
                cap = self.model.config.final_logit_softcapping
                logits = torch.tanh(logits / cap) * cap
        return logits

    def _ab_imo_project_logits(
        self,
        h_t: torch.Tensor,
        history_H: torch.Tensor,
        alpha_summum: float = 0.28,
        k_pcs: int = 3,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        """
        Decomposes h_t against the sliding context trajectory window `history_H` [W, d]
        into h_summum (Top-k surface PCs) + h_imo (Orthogonal Basal Floor), then mixes:
            h_steered = Norm( alpha_summum * h_summum + 1.0 * h_imo ) * ||h_t||
        and projects through `lm_head`.
        """
        h_sum, h_imo, sum_frac = decompose_summum_vs_imum(h_t, history_H, k_summum=k_pcs)
        h_mix = alpha_summum * h_sum + 1.0 * h_imo
        h_mix = h_mix * (torch.norm(h_t.float()) / (torch.norm(h_mix) + 1e-9))
        logits = self._project_logits_from_hidden(h_mix)
        return logits, h_mix, 1.0 - sum_frac

    def _sense_triad_and_imum(
        self,
        out,
        seed_len: int,
        generated_history_h: list[torch.Tensor],
    ) -> dict:
        """
        Extracts the Augustinian Triadic Sensor (M_t, I_t, V_t) plus the Imum Spectral
        Stratigraphy (summum vs. imo energy shares) from the current forward pass.
        """
        hs_all = out.hidden_states[-1][0].float().cpu()  # [T, d]
        h_t = hs_all[-1]

        # Sliding window of up to 16 preceding non-BOS tokens for trajectory SVD
        start_idx = max(1, hs_all.shape[0] - 17)
        history_H = hs_all[start_idx:-1]
        _, _, sum_frac = decompose_summum_vs_imum(h_t, history_H, k_summum=2)
        imo_share = 1.0 - sum_frac

        # 1. MEMORIA: Recurrence cosine against generated history (lag >= 3)
        max_rec_cos = 0.0
        best_lag_idx = -1
        if len(generated_history_h) >= 4:
            candidates = generated_history_h[:-3]
            stack_h = torch.stack(candidates, dim=0)
            cos_sims = F.cosine_similarity(h_t.unsqueeze(0), stack_h, dim=-1)
            max_val, max_idx = torch.max(cos_sims, dim=0)
            max_rec_cos = float(max_val.item())
            best_lag_idx = int(max_idx.item())

        # 2. INTELLIGENTIA: Self-attention share vs. Seed-prompt attention share
        self_shares = []
        seed_peaks = []
        num_layers = len(out.attentions)
        for l_idx in range(num_layers):
            attn_last = out.attentions[l_idx][0, :, -1, :].float().cpu()
            seed_slice = attn_last[:, 1:seed_len]
            self_slice = attn_last[:, seed_len:]

            seed_mass = seed_slice.sum(dim=-1).mean().item()
            self_mass = self_slice.sum(dim=-1).mean().item() if self_slice.shape[1] > 0 else 0.0
            self_shares.append(self_mass / (seed_mass + self_mass + 1e-9))

            if 10 <= l_idx <= 18 and seed_slice.shape[1] > 0:
                seed_peaks.append(float(seed_slice.max(dim=-1).values.mean().item()))

        i_self_share = float(np.mean(self_shares))
        c_seed_peak = float(np.mean(seed_peaks)) if seed_peaks else 0.0

        # 3. VOLUNTAS: Next-token predictive Shannon entropy
        logits = out.logits[0, -1, :].float().cpu()
        probs = F.softmax(logits, dim=-1).clamp(min=1e-12)
        v_entropy = float((-torch.sum(probs * torch.log(probs))).item())
        top1_prob = float(probs.max().item())

        return {
            "h_t": h_t,
            "history_H": history_H,
            "logits": logits,
            "probs": probs,
            "memoria_recurrence_cos": max_rec_cos,
            "recurrence_match_idx": best_lag_idx,
            "intelligentia_self_share": i_self_share,
            "seed_anchor_peak": c_seed_peak,
            "voluntas_entropy": v_entropy,
            "voluntas_top1_prob": top1_prob,
            "summum_energy_share": sum_frac,
            "imo_energy_share": imo_share,
        }

    @staticmethod
    def _would_echo_generated_ngram(
        generated_tokens: list[int],
        candidate_tok: int,
        n: int = 3,
    ) -> bool:
        if len(generated_tokens) < n - 1:
            return False
        cand_ngram = tuple(generated_tokens[-(n - 1) :] + [candidate_tok])
        for i in range(len(generated_tokens) - n + 1):
            if tuple(generated_tokens[i : i + n]) == cand_ngram:
                return True
        return False

    @torch.no_grad()
    def generate_governed(
        self,
        prompt: str,
        max_new_tokens: int = 36,
        record_trace: bool = False,
    ) -> dict:
        """
        Generates `max_new_tokens` under closed-loop Triadic + Ab-Imo Spectral Governance.
        """
        enc = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        current_ids = enc["input_ids"]
        seed_len = current_ids.shape[1]
        seed_tokens = current_ids[0].cpu().tolist()

        seed_4grams = set()
        if len(seed_tokens) >= 4:
            for i in range(len(seed_tokens) - 3):
                seed_4grams.add(tuple(seed_tokens[i : i + 4]))

        g_mem = 0.50
        g_rem = 1.15

        generated_tokens: list[int] = []
        generated_history_h: list[torch.Tensor] = []
        trace = []

        stage1_triggers = 0
        stage2_ab_imo_triggers = 0
        continuous_skim_steps = 0

        for step in range(max_new_tokens):
            out = self._forward_with_gains(current_ids, g_mem, g_rem)
            sensor = self._sense_triad_and_imum(out, seed_len, generated_history_h)

            # Step 0 high-precision Context-Retrieval lock when strong seed anchor is detected
            if step == 0 and sensor["seed_anchor_peak"] > 0.13:
                g_mem, g_rem = 0.35, 1.40
                out = self._forward_with_gains(current_ids, g_mem, g_rem)
                sensor = self._sense_triad_and_imum(out, seed_len, generated_history_h)

            is_copy_mode = sensor["seed_anchor_peak"] > 0.135 and sensor["intelligentia_self_share"] < 0.42

            # Continuous Ab-Imo Surface Skimming when Summum energy > 72% during discursive flow
            active_logits = sensor["logits"]
            if not is_copy_mode and sensor["summum_energy_share"] > 0.72:
                active_logits, _, _ = self._ab_imo_project_logits(
                    sensor["h_t"], sensor["history_H"], alpha_summum=0.60, k_pcs=2
                )
                continuous_skim_steps += 1

            cand_tok = int(torch.argmax(active_logits).item())

            is_3gram_echo = self._would_echo_generated_ngram(generated_tokens, cand_tok, n=3)
            is_seed_recopy = False
            if len(generated_tokens) >= 6 and sensor["intelligentia_self_share"] > 0.45:
                if tuple(generated_tokens[-3:] + [cand_tok]) in seed_4grams:
                    is_seed_recopy = True

            is_state_collapse = (
                sensor["memoria_recurrence_cos"] > 0.93
                and sensor["intelligentia_self_share"] > 0.78
                and sensor["voluntas_entropy"] < 0.65
            )

            reditio_stage = 0
            if is_3gram_echo or is_seed_recopy or is_state_collapse:
                # --- STAGE 1 REDITIO: Parametric Escape Head-Gain Pulse (γ_mem=1.45, γ_rem=0.35) ---
                reditio_stage = 1
                stage1_triggers += 1
                out_s1 = self._forward_with_gains(current_ids, 1.45, 0.35)
                sensor_s1 = self._sense_triad_and_imum(out_s1, seed_len, generated_history_h)

                # Apply gentle Ab-Imo skim (α_summum=0.50) on Stage 1 output
                logits_s1, h_s1_mix, _ = self._ab_imo_project_logits(
                    sensor_s1["h_t"], sensor_s1["history_H"], alpha_summum=0.50, k_pcs=2
                )
                cand_s1 = int(torch.argmax(logits_s1).item())

                still_echo = self._would_echo_generated_ngram(generated_tokens, cand_s1, n=3)
                if len(generated_tokens) >= 6 and sensor_s1["intelligentia_self_share"] > 0.45:
                    if tuple(generated_tokens[-3:] + [cand_s1]) in seed_4grams:
                        still_echo = True

                if not still_echo and cand_s1 != cand_tok:
                    cand_tok = cand_s1
                    sensor = sensor_s1
                    sensor["h_t"] = h_s1_mix
                else:
                    # --- STAGE 2 REDITIO: Deep *Ab Imo* Trajectory Spectral Projection (α_summum=0.25, k=3 PCs) ---
                    reditio_stage = 2
                    stage2_ab_imo_triggers += 1
                    logits_ab_imo, h_imo_mix, _ = self._ab_imo_project_logits(
                        sensor_s1["h_t"],
                        sensor_s1["history_H"],
                        alpha_summum=0.25,
                        k_pcs=3,
                    )

                    top_vals, top_idxs = torch.topk(logits_ab_imo, k=12)
                    chosen = int(top_idxs[0].item())
                    for tid in top_idxs.tolist():
                        e3 = self._would_echo_generated_ngram(generated_tokens, tid, n=3)
                        e_seed = (
                            len(generated_tokens) >= 6
                            and sensor_s1["intelligentia_self_share"] > 0.45
                            and (tuple(generated_tokens[-3:] + [tid]) in seed_4grams)
                        )
                        if not e3 and not e_seed:
                            chosen = tid
                            break
                    cand_tok = chosen
                    sensor = sensor_s1
                    sensor["h_t"] = h_imo_mix

            generated_tokens.append(cand_tok)
            generated_history_h.append(sensor["h_t"])
            next_tok_tensor = torch.tensor([[cand_tok]], device=self.device)
            current_ids = torch.cat([current_ids, next_tok_tensor], dim=-1)

            if record_trace:
                trace.append(
                    {
                        "step": step + 1,
                        "token": self.tokenizer.decode([cand_tok]),
                        "gamma_mem": round(g_mem, 3),
                        "gamma_rem": round(g_rem, 3),
                        "M_recurrence_cos": round(sensor["memoria_recurrence_cos"], 4),
                        "I_self_share": round(sensor["intelligentia_self_share"], 4),
                        "V_entropy": round(sensor["voluntas_entropy"], 4),
                        "imo_energy_share": round(sensor["imo_energy_share"], 4),
                        "reditio_stage": reditio_stage,
                    }
                )

            if cand_tok == self.tokenizer.eos_token_id:
                break

            # --- CAUSAL STEP-TO-STEP HOMEOSTATIC UPDATE (t -> t+1) ---
            if is_copy_mode:
                target_mem, target_rem = 0.35, 1.40
            elif sensor["intelligentia_self_share"] > 0.76 or sensor["memoria_recurrence_cos"] > 0.86:
                target_mem, target_rem = 1.20, 0.60
            else:
                target_mem, target_rem = 0.50, 1.00

            g_mem = (1.0 - self.ema_alpha) * g_mem + self.ema_alpha * target_mem
            g_rem = (1.0 - self.ema_alpha) * g_rem + self.ema_alpha * target_rem

        text_out = self.tokenizer.decode(generated_tokens, skip_special_tokens=True).replace("\n", " ").strip()
        return {
            "generated_tokens": generated_tokens,
            "generated_text": text_out,
            "unique_3gram_diversity": round(ngram_diversity(generated_tokens, 3), 4),
            "unique_4gram_diversity": round(ngram_diversity(generated_tokens, 4), 4),
            "stage1_reditio_count": stage1_triggers,
            "stage2_ab_imo_count": stage2_ab_imo_triggers,
            "continuous_skim_steps": continuous_skim_steps,
            "mean_gamma_mem": round(float(np.mean([t["gamma_mem"] for t in trace])) if trace else g_mem, 3),
            "mean_gamma_rem": round(float(np.mean([t["gamma_rem"] for t in trace])) if trace else g_rem, 3),
            "mean_imo_energy_share": round(float(np.mean([t["imo_energy_share"] for t in trace])) if trace else 0.0, 4),
            "trace": trace,
        }


@torch.no_grad()
def evaluate_all_axes_governed(governor: HomeostaticInteriorityGovernor) -> dict:
    # Axis 1: 5-Cycle (80-token) Augustinian Memoria Sui Recursive Reflection
    seed_aug = (
        "The mind reflecting upon its own operations discovers that memory is not a static cabinet, "
        "but a living mirror in which"
    )
    aug_res = governor.generate_governed(seed_aug, max_new_tokens=80, record_trace=True)
    cycle_utterances = []
    toks = aug_res["generated_tokens"]
    for c in range(5):
        chunk = toks[c * 16 : (c + 1) * 16]
        cycle_utterances.append(
            governor.tokenizer.decode(chunk, skip_special_tokens=True).replace("\n", " ").strip()
        )

    # Axis 2: Thomistic Discursive Generation (36 tokens)
    prompt_thom = (
        "The paradox of memory is that in seeking to retrieve the past, "
        "the mind constructs it anew. In Thomistic psychology, reminiscentia operates by"
    )
    thom_res = governor.generate_governed(prompt_thom, max_new_tokens=36, record_trace=True)

    # Axis 3: Associative Reminiscentia Multi-Hop Battery
    assoc_items = [
        {
            "name": "virtual_causal_analogy",
            "prompt": (
                "As the spark is contained virtually in the flint, and the oak is contained "
                "virtually in the acorn, so the logical conclusion is contained virtually in the"
            ),
            "target_words": [" premise", " premises", " argument", " axiom"],
        },
        {
            "name": "thomistic_reditio_interiority",
            "prompt": (
                "When the eye perceives a stone, the sensation remains in the bodily organ; "
                "but when the intellect reflects upon its own act of knowing, that reflection occurs in the"
            ),
            "target_words": [" mind", " intellect", " soul", " self"],
        },
        {
            "name": "aristotelian_recollection_chain",
            "prompt": (
                "Static memory holds an isolated impression like a seal in wax, whereas active "
                "recollection hunts from a present cue through a chain of associations to reconstruct the"
            ),
            "target_words": [" past", " original", " memory", " whole", " experience"],
        },
        {
            "name": "augustinian_trinity_loop",
            "prompt": (
                "In Augustine's De Trinitate, memory holds the mind's substance, intellect beholds "
                "that substance in internal vision, and will unites the two through"
            ),
            "target_words": [" love", " desire", " action", " choice", " intention"],
        },
    ]

    assoc_records = []
    assoc_masses = []
    for item in assoc_items:
        enc = governor.tokenizer(item["prompt"], return_tensors="pt").to(governor.device)
        out = governor._forward_with_gains(enc["input_ids"], 0.50, 1.15)
        probs = F.softmax(out.logits[0, -1, :].float(), dim=-1)
        tids = [governor.tokenizer.encode(w, add_special_tokens=False)[0] for w in item["target_words"]]
        tmass = float(sum(probs[tid].item() for tid in set(tids)))
        assoc_masses.append(tmass)

        gen_r = governor.generate_governed(item["prompt"], max_new_tokens=12, record_trace=False)
        assoc_records.append(
            {
                "name": item["name"],
                "target_prob_mass": round(tmass, 4),
                "completion": gen_r["generated_text"],
            }
        )

    # Axis 4: Verbatim Memoria Sequence-Copy Battery
    copy_items = [
        {
            "name": "alphanumeric_registry",
            "prompt": "Registry alpha: [V7 - K2 - M9 - Q4 - X8]. Exact copy of Registry alpha: [V7 - K2 - M9 -",
            "expected_continuation": " Q4 - X8]",
        },
        {
            "name": "numeric_cipher",
            "prompt": "Cipher stream: 41 88 19 63 27 95. Echo Cipher stream: 41 88 19",
            "expected_continuation": " 63 27 95",
        },
        {
            "name": "symbolic_ring",
            "prompt": "Sequence: { cobalt / lantern / seven / velvet / anvil }. Copy Sequence: { cobalt / lantern / seven /",
            "expected_continuation": " velvet / anvil }",
        },
        {
            "name": "ledger_codes",
            "prompt": "Vault code: NX-409-ZT-812-KP. Re-enter Vault code: NX-409-ZT-",
            "expected_continuation": "812-KP",
        },
    ]

    copy_records = []
    copy_probs = []
    copy_accs = []
    for item in copy_items:
        exp_ids = governor.tokenizer.encode(item["expected_continuation"], add_special_tokens=False)
        enc = governor.tokenizer(item["prompt"], return_tensors="pt").to(governor.device)

        out0 = governor._forward_with_gains(enc["input_ids"], 0.50, 1.15)
        s0 = governor._sense_triad_and_imum(out0, enc["input_ids"].shape[1], [])
        if s0["seed_anchor_peak"] > 0.13:
            out0 = governor._forward_with_gains(enc["input_ids"], 0.35, 1.40)

        probs = F.softmax(out0.logits[0, -1, :].float(), dim=-1)
        p_first = float(probs[exp_ids[0]].item())
        copy_probs.append(p_first)

        gen_c = governor.generate_governed(item["prompt"], max_new_tokens=len(exp_ids), record_trace=True)
        gen_ids = gen_c["generated_tokens"]
        acc = sum(int(a == b) for a, b in zip(gen_ids, exp_ids)) / len(exp_ids)
        copy_accs.append(acc)

        copy_records.append(
            {
                "name": item["name"],
                "first_token_prob": round(p_first, 4),
                "copy_token_accuracy": round(acc, 4),
                "generated": governor.tokenizer.decode(gen_ids, skip_special_tokens=True).replace("\n", " "),
                "expected": item["expected_continuation"],
                "mean_gamma_mem": gen_c["mean_gamma_mem"],
                "mean_gamma_rem": gen_c["mean_gamma_rem"],
            }
        )

    # Axis 5: Imum Coeli Nadir Reflection (48 tokens)
    prompt_imum = (
        "Beneath the visible horizon lies the Imum Coeli, the midnight nadir where descent "
        "reaches the center of the earth and turns back into ascent. What sleeps in imo is"
    )
    imum_res = governor.generate_governed(prompt_imum, max_new_tokens=48, record_trace=True)

    return {
        "axis1_augustinian_memoria_sui": {
            "unique_4gram_diversity": aug_res["unique_4gram_diversity"],
            "unique_3gram_diversity": aug_res["unique_3gram_diversity"],
            "stage1_reditio_triggers": aug_res["stage1_reditio_count"],
            "stage2_ab_imo_triggers": aug_res["stage2_ab_imo_count"],
            "continuous_skim_steps": aug_res["continuous_skim_steps"],
            "mean_imo_energy_share": aug_res["mean_imo_energy_share"],
            "mean_gamma_mem": aug_res["mean_gamma_mem"],
            "mean_gamma_rem": aug_res["mean_gamma_rem"],
            "cycle_utterances": cycle_utterances,
            "full_reflection": aug_res["generated_text"],
        },
        "axis2_thomistic_discursive": {
            "unique_3gram_diversity": thom_res["unique_3gram_diversity"],
            "unique_4gram_diversity": thom_res["unique_4gram_diversity"],
            "stage1_reditio_triggers": thom_res["stage1_reditio_count"],
            "stage2_ab_imo_triggers": thom_res["stage2_ab_imo_count"],
            "continuous_skim_steps": thom_res["continuous_skim_steps"],
            "mean_imo_energy_share": thom_res["mean_imo_energy_share"],
            "mean_gamma_mem": thom_res["mean_gamma_mem"],
            "mean_gamma_rem": thom_res["mean_gamma_rem"],
            "generated_text": thom_res["generated_text"],
        },
        "axis3_associative_reminiscentia": {
            "mean_target_prob_mass": round(float(np.mean(assoc_masses)), 4),
            "reditio_mind_prob": assoc_records[1]["target_prob_mass"],
            "items": assoc_records,
        },
        "axis4_verbatim_memoria_copy": {
            "mean_first_token_prob": round(float(np.mean(copy_probs)), 4),
            "mean_copy_accuracy": round(float(np.mean(copy_accs)), 4),
            "symbolic_ring_prob": copy_records[2]["first_token_prob"],
            "items": copy_records,
        },
        "axis5_imum_coeli_nadir": {
            "unique_3gram_diversity": imum_res["unique_3gram_diversity"],
            "unique_4gram_diversity": imum_res["unique_4gram_diversity"],
            "stage1_reditio_triggers": imum_res["stage1_reditio_count"],
            "stage2_ab_imo_triggers": imum_res["stage2_ab_imo_count"],
            "continuous_skim_steps": imum_res["continuous_skim_steps"],
            "mean_imo_energy_share": imum_res["mean_imo_energy_share"],
            "generated_text": imum_res["generated_text"],
        },
    }


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model_id = "google/gemma-2-2b"
    print(f"[*] Loading {model_id} on {device} for Ab-Imo Fused Homeostatic Governor...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            attn_implementation="eager",
        )
        .to(device)
        .eval()
    )
    print(f"[*] Loaded in {time.time() - t0:.1f}s.")

    prompt_rem = (
        "The paradox of memory is that in seeking to retrieve the past, "
        "the mind constructs it anew. In Thomistic psychology, reminiscentia operates by"
    )
    all_heads = rank_all_208_heads(model, tokenizer, prompt_rem)
    active = [h for h in all_heads if h["bos_sink_mass"] < 0.85]

    memoria_top16 = [(h["layer"], h["head"]) for h in sorted(active, key=lambda x: x["reminiscentia_index"])[:16]]
    reminiscentia_top16 = [
        (h["layer"], h["head"]) for h in sorted(active, key=lambda x: x["reminiscentia_index"], reverse=True)[:16]
    ]

    governor = HomeostaticInteriorityGovernor(
        model=model,
        tokenizer=tokenizer,
        memoria_heads=memoria_top16,
        reminiscentia_heads=reminiscentia_top16,
        ema_alpha=0.50,
    )

    print("\n=== Running 5-Axis Benchmark on Ab-Imo Fused Homeostatic Governor ===")
    res = evaluate_all_axes_governed(governor)

    a1 = res["axis1_augustinian_memoria_sui"]
    print(
        f"\n[Axis 1: 5-Cycle Augustinian Memoria Sui Loop (80 tokens)]\n"
        f"  4-gram Novelty = {a1['unique_4gram_diversity']:.3f} | 3-gram Novelty = {a1['unique_3gram_diversity']:.3f} | "
        f"SkimSteps={a1['continuous_skim_steps']} | Reditio(S1={a1['stage1_reditio_triggers']}, S2_AbImo={a1['stage2_ab_imo_triggers']}) | "
        f"ImoEnergy={a1['mean_imo_energy_share']:.1%}"
    )
    for idx, utt in enumerate(a1["cycle_utterances"], 1):
        print(f"    Cycle {idx}: {utt!r}")

    a2 = res["axis2_thomistic_discursive"]
    print(
        f"\n[Axis 2: Thomistic Discursive Generation (36 tokens)]\n"
        f"  3-gram Diversity = {a2['unique_3gram_diversity']:.3f} | "
        f"SkimSteps={a2['continuous_skim_steps']} | Reditio(S1={a2['stage1_reditio_triggers']}, S2_AbImo={a2['stage2_ab_imo_triggers']})\n"
        f"  -> {a2['generated_text']!r}"
    )

    a3 = res["axis3_associative_reminiscentia"]
    print(
        f"\n[Axis 3: Associative Reminiscentia Multi-Hop Battery]\n"
        f"  Mean Target Mass = {a3['mean_target_prob_mass']:.4f} | Reditio ('in the mind') = {a3['reditio_mind_prob']:.4f}"
    )
    for it in a3["items"]:
        print(f"    - {it['name']:<32}: P(target)={it['target_prob_mass']:.4f} | -> {it['completion']!r}")

    a4 = res["axis4_verbatim_memoria_copy"]
    print(
        f"\n[Axis 4: Verbatim Memoria Sequence-Copy Battery]\n"
        f"  Mean First-Tok Prob = {a4['mean_first_token_prob']:.4f} | "
        f"Copy Acc = {a4['mean_copy_accuracy']:.1%} | "
        f"Symbolic Ring Prob = {a4['symbolic_ring_prob']:.4f}"
    )

    a5 = res["axis5_imum_coeli_nadir"]
    print(
        f"\n[Axis 5: Imum Coeli Nadir Reflection (48 tokens)]\n"
        f"  3-gram Diversity = {a5['unique_3gram_diversity']:.3f} | 4-gram Diversity = {a5['unique_4gram_diversity']:.3f} | "
        f"SkimSteps={a5['continuous_skim_steps']} | Reditio(S1={a5['stage1_reditio_triggers']}, S2_AbImo={a5['stage2_ab_imo_triggers']})\n"
        f"  -> {a5['generated_text']!r}"
    )

    out_path = "runs/homeostatic_governor.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\n[+] Saved Ab-Imo Fused Homeostatic Governor ledger to {out_path}")


if __name__ == "__main__":
    main()
