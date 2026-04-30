""" loss= beta * (L_intent_mix + L_slot_mix)
"""

import torch
import torch.nn as nn
from typing import Tuple

from slu_model import JointSLUModel

def compute_loss_with_mix(
    model:           JointSLUModel,
    # English tensors (used for baseline intent + slot CE)
    en_ids:          torch.Tensor,
    en_mask:         torch.Tensor,
    en_slot_labels:  torch.Tensor,
    # Urdu tensors (used for bilingual KL consistency only)
    ur_ids:          torch.Tensor,
    ur_mask:         torch.Tensor,
    # Code-mixed tensors (new branch)
    mix_ids:         torch.Tensor,
    mix_mask:        torch.Tensor,
    mix_slot_labels: torch.Tensor,
    # Shared intent labels (same for EN, UR, mix)
    intent_labels:   torch.Tensor,
    # Hyperparameters
    alpha:           float = 0.3,
    beta:            float = 0.5,
) -> Tuple[torch.Tensor, dict]:
    intent_ce = nn.CrossEntropyLoss()
    slot_ce   = nn.CrossEntropyLoss(ignore_index=-100)

    # ── Baseline bilingual forward (EN + UR) ─────────────────
    en_intent_logits, en_slot_logits = model(en_ids, en_mask)
    ur_intent_logits, _              = model(ur_ids, ur_mask)

    l_intent = intent_ce(en_intent_logits, intent_labels)
    l_slot   = slot_ce(
        en_slot_logits.view(-1, en_slot_logits.size(-1)),
        en_slot_labels.view(-1),
    )

    en_prob = torch.softmax(en_intent_logits, dim=-1)
    ur_prob = torch.softmax(ur_intent_logits, dim=-1)
    l_cons  = nn.KLDivLoss(reduction='batchmean')(
        (en_prob + 1e-8).log(), ur_prob
    )

    l_baseline = l_intent + l_slot + alpha * l_cons

    # ── Code-mixed forward ────────────────────────────────────
    mix_intent_logits, mix_slot_logits = model(mix_ids, mix_mask)

    l_mix_intent = intent_ce(mix_intent_logits, intent_labels)
    l_mix_slot   = slot_ce(
        mix_slot_logits.view(-1, mix_slot_logits.size(-1)),
        mix_slot_labels.view(-1),
    )
    l_mix = l_mix_intent + l_mix_slot

    total = l_baseline + beta * l_mix

    return total, {
        'total':       total.item(),
        'intent':      l_intent.item(),
        'slot':        l_slot.item(),
        'consistency': l_cons.item(),
        'mix_intent':  l_mix_intent.item(),
        'mix_slot':    l_mix_slot.item(),
        'mix_total':   l_mix.item(),
    }
