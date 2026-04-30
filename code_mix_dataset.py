import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from numpy.random import Generator, default_rng
from torch.utils.data import Dataset
from transformers import XLMRobertaTokenizerFast

from slu_model import load_jsonl, parse_slots
from code_mix import parse_annot_utt_to_segments, build_mixed_utt_and_labels


class CodeMixedPairedSLUDataset(Dataset):
    def __init__(
        self,
        en_path:   str,
        ur_path:   str,
        split:     str,
        intent2id: Dict[str, int],
        slot2id:   Dict[str, int],
        tokenizer: XLMRobertaTokenizerFast,
        max_length: int = 128,
        p_en:       float = 0.5,
        seed:       int = 42,
    ):
        self.intent2id  = intent2id
        self.slot2id    = slot2id
        self.tokenizer  = tokenizer
        self.max_length = max_length
        self.p_en       = p_en
        self.seed       = seed

        en_map = {r['id']: r for r in load_jsonl(en_path) if r['partition'] == split}
        ur_map = {r['id']: r for r in load_jsonl(ur_path) if r['partition'] == split}

        self.samples: List[dict] = []
        for id_, en in en_map.items():
            if id_ not in ur_map:
                continue
            ur = ur_map[id_]

            en_toks, en_labels = parse_slots(en['annot_utt'])
            ur_toks, ur_labels = parse_slots(ur['annot_utt'])

            segs_en = parse_annot_utt_to_segments(en['annot_utt'])
            segs_ur = parse_annot_utt_to_segments(ur['annot_utt'])

            self.samples.append({
                'id':              id_,
                'en_utt':          en['utt'],
                'ur_utt':          ur['utt'],
                'en_slot_labels':  en_labels,
                'ur_slot_labels':  ur_labels,
                'segs_en':         segs_en,
                'segs_ur':         segs_ur,
                'intent':          en['intent'],
            })

    def __len__(self) -> int:
        return len(self.samples)
    
    def _encode_and_align(self, utt: str, word_labels: List[str]) -> dict:
        """Tokenize + align BIO labels to subword tokens (same as slu_model.py)."""
        enc = self.tokenizer(
            utt,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_offsets_mapping=True,
        )
        word_ids = enc.word_ids()
        label_ids, prev_word = [], None
        for wid in word_ids:
            if wid is None:
                label_ids.append(-100)
            elif wid != prev_word:
                tag = word_labels[wid] if wid < len(word_labels) else 'O'
                label_ids.append(self.slot2id.get(tag, self.slot2id['O']))
            else:
                label_ids.append(-100)
            prev_word = wid
        return {
            'input_ids':      enc['input_ids'],
            'attention_mask': enc['attention_mask'],
            'slot_labels':    label_ids,
        }

    def _make_mix(self, idx: int, s: dict) -> Tuple[str, List[str]]:
        """Build the mixed surface string + BIO labels for sample at idx."""
        # Per-sample RNG derived from base seed + idx → reproducible but varied
        rng = default_rng(self.seed + idx)
        return build_mixed_utt_and_labels(
            s['segs_en'], s['segs_ur'], rng, p_en=self.p_en
        )


    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]

        en  = self._encode_and_align(s['en_utt'], s['en_slot_labels'])
        ur  = self._encode_and_align(s['ur_utt'], s['ur_slot_labels'])

        mix_utt, mix_labels = self._make_mix(idx, s)
        mix = self._encode_and_align(mix_utt, mix_labels)

        intent_id = self.intent2id.get(s['intent'], 0)
        return {
            'en_input_ids':       torch.tensor(en['input_ids'],       dtype=torch.long),
            'en_attention_mask':  torch.tensor(en['attention_mask'],  dtype=torch.long),
            'en_slot_labels':     torch.tensor(en['slot_labels'],     dtype=torch.long),
            'ur_input_ids':       torch.tensor(ur['input_ids'],       dtype=torch.long),
            'ur_attention_mask':  torch.tensor(ur['attention_mask'],  dtype=torch.long),
            'ur_slot_labels':     torch.tensor(ur['slot_labels'],     dtype=torch.long),
            'mix_input_ids':      torch.tensor(mix['input_ids'],      dtype=torch.long),
            'mix_attention_mask': torch.tensor(mix['attention_mask'], dtype=torch.long),
            'mix_slot_labels':    torch.tensor(mix['slot_labels'],    dtype=torch.long),
            'intent_label':       torch.tensor(intent_id,             dtype=torch.long),
        }


def export_mixed_split(
    en_path:   str,
    ur_path:   str,
    split:     str,
    out_path:  str,
    p_en:      float = 0.5,
    seed:      int = 0,
) -> None:

    en_map = {r['id']: r for r in load_jsonl(en_path) if r['partition'] == split}
    ur_map = {r['id']: r for r in load_jsonl(ur_path) if r['partition'] == split}

    os.makedirs(Path(out_path).parent, exist_ok=True)
    written = 0

    with open(out_path, 'w', encoding='utf-8') as f:
        for i, (id_, en) in enumerate(en_map.items()):
            if id_ not in ur_map:
                continue
            ur = ur_map[id_]

            segs_en = parse_annot_utt_to_segments(en['annot_utt'])
            segs_ur = parse_annot_utt_to_segments(ur['annot_utt'])
            rng = default_rng(seed + i)
            mix_utt, mix_labels = build_mixed_utt_and_labels(
                segs_en, segs_ur, rng, p_en=p_en
            )

            # Build a readable annotated form: wrap slot spans back in brackets
            words = mix_utt.split()
            annotated_parts, buf_words, buf_type = [], [], None
            for w, lbl in zip(words, mix_labels):
                if lbl.startswith('B-'):
                    if buf_words and buf_type:
                        annotated_parts.append(f'[{buf_type} : {" ".join(buf_words)}]')
                    buf_words = [w]
                    buf_type  = lbl[2:]
                elif lbl.startswith('I-') and buf_words:
                    buf_words.append(w)
                else:
                    if buf_words and buf_type:
                        annotated_parts.append(f'[{buf_type} : {" ".join(buf_words)}]')
                        buf_words, buf_type = [], None
                    annotated_parts.append(w)
            if buf_words and buf_type:
                annotated_parts.append(f'[{buf_type} : {" ".join(buf_words)}]')

            rec = {
                'id':        id_,
                'partition': split,
                'intent':    en['intent'],
                'utt':       mix_utt,
                'annot_utt': ' '.join(annotated_parts),
                'locale':    'mix',
            }
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            written += 1

    print(f"[export_mixed_split] wrote {written} mixed rows → {out_path}")
