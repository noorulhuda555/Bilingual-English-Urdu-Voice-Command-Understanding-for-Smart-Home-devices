import re
from typing import List, Tuple
from numpy.random import Generator

Segment = Tuple  # ('lit', str) | ('slot', str, str)

_SLOT_PATTERN = re.compile(r'\[(\w+)\s*:\s*([^\]]+)\]')


def parse_annot_utt_to_segments(annot_utt: str) -> List[Segment]:
    segments: List[Segment] = []
    last = 0

    for m in _SLOT_PATTERN.finditer(annot_utt):
        # literal text before this slot
        literal = annot_utt[last:m.start()].strip()
        segments.append(('lit', literal))

        slot_type  = m.group(1).strip()
        slot_value = m.group(2).strip()
        segments.append(('slot', slot_type, slot_value))
        last = m.end()

    # trailing literal after the last slot (or the whole string if no slots)
    tail = annot_utt[last:].strip()
    segments.append(('lit', tail))

    return segments


def _bio_for_slot(slot_type: str, tokens: List[str]) -> List[str]:
    """Return BIO label list for a single slot span."""
    if not tokens:
        return []
    return [f'B-{slot_type}'] + [f'I-{slot_type}'] * (len(tokens) - 1)


def build_mixed_utt_and_labels(
    segs_en:  List[Segment],
    segs_ur:  List[Segment],
    rng:      Generator,
    p_en:     float = 0.5,
) -> Tuple[str, List[str]]:

    n = max(len(segs_en), len(segs_ur))
    en_padded = list(segs_en) + [('lit', '')] * (n - len(segs_en))
    ur_padded = list(segs_ur) + [('lit', '')] * (n - len(segs_ur))

    word_parts:  List[str] = []   # surface tokens
    label_parts: List[str] = []   # BIO labels aligned to word_parts

    for seg_en, seg_ur in zip(en_padded, ur_padded):
        pick_en = rng.random() < p_en

        seg_type = seg_en[0] if seg_en[0] in ('lit', 'slot') else seg_ur[0]

        if seg_type == 'lit':
            text = seg_en[1] if pick_en else seg_ur[1]
            tokens = text.split()
            word_parts  += tokens
            label_parts += ['O'] * len(tokens)

        else:
            # Both sides should be ('slot', slot_type, value)
            # slot_type is identical across languages (structural label)
            if seg_en[0] == 'slot' and seg_ur[0] == 'slot':
                slot_type = seg_en[1]   # e.g. 'time'
                value     = seg_en[2] if pick_en else seg_ur[2]
            elif seg_en[0] == 'slot':
                slot_type = seg_en[1]
                value     = seg_en[2]
            else:
                slot_type = seg_ur[1]
                value     = seg_ur[2]

            tokens = value.split()
            word_parts  += tokens
            label_parts += _bio_for_slot(slot_type, tokens)

    # Drop empty-string artefacts that come from empty literal spans,
    # keeping labels aligned with their surface tokens.
    seg_words:  List[str] = []
    seg_labels: List[str] = []
    for w, l in zip(word_parts, label_parts):
        if w.strip():
            seg_words.append(w)
            seg_labels.append(l)

    mixed_utt = ' '.join(seg_words)
    return mixed_utt, seg_labels

