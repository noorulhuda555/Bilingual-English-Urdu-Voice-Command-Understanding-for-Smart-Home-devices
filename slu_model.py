""" Joint Intent Detection + Slot Filling Model
Also contains the data loading and label-building utilities.
"""

import json
import re
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
# XLMroberta tokenizer = raw text -> numeric tokens
# XLMroberta model = convert tokenizedinput to high dim vectors
from transformers import XLMRobertaModel, XLMRobertaTokenizerFast 
from torch.utils.data import Dataset
from typing import List, Dict, Tuple, Optional

#read json file data 
def load_jsonl(path: str) -> List[dict]:
    with open(path, encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


# slot parsing
# converting human-readable slot annotations into model-ready BIO labels
# the MASSIVE dataset is already annotated
# B - begining slot
# I - inside slot
# O - outside slot
def parse_slots(annot_utt: str) -> Tuple[List[str], List[str]]:
    
    tokens, labels = [], []
    # regex = slot name : slot value 
    pattern = re.compile(r'\[(\w+)\s*:\s*([^\]]+)\]')
    last = 0 #last processed index 
    for m in pattern.finditer(annot_utt):
        # Tokens before the slot annotation
        before = annot_utt[last:m.start()].split()
        tokens += before
        labels += ['O'] * len(before)

        # Slot tokens
        slot_tokens = m.group(2).strip().split()
        slot_type   = m.group(1).strip()

        #assign BIO labels 
        labels += ([f'B-{slot_type}'] +
                   [f'I-{slot_type}'] * (len(slot_tokens) - 1))
        tokens += slot_tokens
        last = m.end() #move forward in senetnce 

    # Remaining text after last slot
    rest = annot_utt[last:].split()
    tokens += rest
    labels += ['O'] * len(rest)
    return tokens, labels


#create label vocab
# each intent converted to intent2id
# each slot converted to slot2id
def build_label_vocabs(
    en_path: str, ur_path: str, splits: List[str] = ['train', 'dev', 'test']
) -> Tuple[Dict[str, int], Dict[str, int]]:
    
    #use set for unique ids + O (common)
    intents, slot_tags = set(), {'O'}

    for path in [en_path, ur_path]:
        if not Path(path).exists():
            continue
        for r in load_jsonl(path):
            if r.get('partition') not in splits:
                continue
            intents.add(r['intent']) #get from data 
            # call parse function
            # will parse annotated sentence
            # return BIO labels
            _, labels = parse_slots(r.get('annot_utt', ''))
            slot_tags.update(labels) #get from fun

    #sorted mapping slots, intents = ids 
    intent2id  = {v: i for i, v in enumerate(sorted(intents))}
    slot2id    = {v: i for i, v in enumerate(sorted(slot_tags))}
    return intent2id, slot2id


class BilingualSLUDataset(Dataset):

    def __init__(
        self,
        en_path: str,
        ur_path: str,
        split: str,
        intent2id: Dict[str, int],
        slot2id:   Dict[str, int],
        tokenizer: XLMRobertaTokenizerFast,
        max_length: int = 128,
    ):
        self.intent2id  = intent2id
        self.slot2id    = slot2id
        self.tokenizer  = tokenizer
        self.max_length = max_length

        #load datasets 
        en_map = {r['id']: r for r in load_jsonl(en_path) if r['partition'] == split}
        ur_map = {r['id']: r for r in load_jsonl(ur_path) if r['partition'] == split}

        self.samples = []
        for id_, en in en_map.items():
            if id_ not in ur_map:
                continue
            ur = ur_map[id_]
            en_toks, en_labels = parse_slots(en['annot_utt'])
            ur_toks, ur_labels = parse_slots(ur['annot_utt'])
            self.samples.append({
                'id':           id_,
                'en_utt':       en['utt'],
                'ur_utt':       ur['utt'],
                'en_tokens':    en_toks,
                'ur_tokens':    ur_toks,
                'en_slot_labels': en_labels,
                'ur_slot_labels': ur_labels,
                'intent':       en['intent'],
            })

    def __len__(self):
        return len(self.samples)

    #align labels to tokens
    # To fix word vs token mismatch 
    # use -100 to ignore 

    # Sentence ko tokenize karta hai
    # Har token ko original word se match karta hai kaunsa token kis word se belong karta hai
    # First token of word par original label lagao, ignor subwords
    def _encode_and_align(self, utt: str, word_labels: List[str]) -> dict:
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
                label_ids.append(-100)           # special token → ignore
            elif wid != prev_word:
                tag = word_labels[wid] if wid < len(word_labels) else 'O'
                label_ids.append(self.slot2id.get(tag, self.slot2id['O']))
            else:
                label_ids.append(-100)           # subsequent subword → ignore
            prev_word = wid
        return {
            'input_ids':      enc['input_ids'],
            'attention_mask': enc['attention_mask'],
            'slot_labels':    label_ids,
        }
    
    #convert training example to model friendly format
    #model needs tensor format 
    #converts both en and urdu dataset sample into tokenized tensors + intent labels 
    def __getitem__(self, idx: int) -> dict:
        s  = self.samples[idx]
        en = self._encode_and_align(s['en_utt'], s['en_slot_labels'])
        ur = self._encode_and_align(s['ur_utt'], s['ur_slot_labels'])

        intent_id = self.intent2id.get(s['intent'], 0)
        return {
            'en_input_ids':      torch.tensor(en['input_ids'],      dtype=torch.long),
            'en_attention_mask': torch.tensor(en['attention_mask'], dtype=torch.long),
            'en_slot_labels':    torch.tensor(en['slot_labels'],    dtype=torch.long),
            'ur_input_ids':      torch.tensor(ur['input_ids'],      dtype=torch.long),
            'ur_attention_mask': torch.tensor(ur['attention_mask'], dtype=torch.long),
            'ur_slot_labels':    torch.tensor(ur['slot_labels'],    dtype=torch.long),
            'intent_label':      torch.tensor(intent_id,            dtype=torch.long),
        }

#solves intent detection and slot filling
# What is the user trying to do + Which words are important
# Encoder-only Transformer model
class JointSLUModel(nn.Module):
    def __init__(
        self,
        num_intents:    int,
        num_slot_labels: int,
        model_name:     str = 'xlm-roberta-base',
        dropout:        float = 0.1,
    ):
        super().__init__()
        self.encoder     = XLMRobertaModel.from_pretrained(model_name) #read input and convert to vectors
        hidden           = self.encoder.config.hidden_size  #word matrix size: Each word is now described in 768 features of meaning
        self.intent_head = nn.Linear(hidden, num_intents) #predicts intent of whole sentence, takes one vector of whole sentence and outpuits score for each intent class
        self.slot_head   = nn.Linear(hidden, num_slot_labels)  #This predicts labels for every word in the sentence
        self.dropout     = nn.Dropout(dropout) #to avoid overfitting, 10 percent neurons shut down randomly

    def forward(
        self,
        input_ids:      torch.Tensor,   # [Batch, Tokens]
        attention_mask: torch.Tensor,   # [Batch, Tokens]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask) #sentence converted to embeddinsg
        cls = self.dropout(out.last_hidden_state[:, 0, :])   #CLS token is a special token that represents the entire sentenc
        tok = self.dropout(out.last_hidden_state)     # all word embeddings
        #returns prediction of whole sentence + for each word slots 
        return self.intent_head(cls), self.slot_head(tok)    # logits

# compute intent loss + slot loss 
# also measure consistensy loss
# total = l_intent + l_slot + alpha * l_cons
def compute_loss(
    model:          JointSLUModel,
    en_ids:         torch.Tensor,
    en_mask:        torch.Tensor,
    ur_ids:         torch.Tensor,
    ur_mask:        torch.Tensor,
    intent_labels:  torch.Tensor,
    en_slot_labels: torch.Tensor,
    alpha:          float = 0.3,
) -> Tuple[torch.Tensor, dict]:
    #for classification problem+also has ignore index 
    intent_ce = nn.CrossEntropyLoss()
    slot_ce   = nn.CrossEntropyLoss(ignore_index=-100)

    en_intent_logits, en_slot_logits = model(en_ids, en_mask)
    ur_intent_logits, _              = model(ur_ids, ur_mask)

    l_intent = intent_ce(en_intent_logits, intent_labels)
    l_slot   = slot_ce(
        en_slot_logits.view(-1, en_slot_logits.size(-1)),
        en_slot_labels.view(-1),
    )
    #kldiv need probabilities, model gives logits 
    # so use softmax to convert logits -> probabilites
    en_prob = torch.softmax(en_intent_logits, dim=-1)
    ur_prob = torch.softmax(ur_intent_logits, dim=-1)
    #KLdivloss ensures English sentence prediction should match Urdu sentence prediction
    l_cons  = nn.KLDivLoss(reduction='batchmean')(
        (en_prob + 1e-8).log(), ur_prob
    )

    total = l_intent + l_slot + alpha * l_cons
    return total, {
        'intent': l_intent.item(),
        'slot':   l_slot.item(),
        'consistency': l_cons.item(),
        'total':  total.item(),
    }


@torch.no_grad() #stops construction of computational graph
# predicts intent and slots 
def predict(
    model:       JointSLUModel,
    tokenizer:   XLMRobertaTokenizerFast,
    text:        str,
    id2intent:   Dict[int, str],
    id2slot:     Dict[int, str],
    device:      str = 'cpu',
    max_length:  int = 128,
) -> dict:
    
    model.eval() #testing mode 
    enc = tokenizer(
        text,
        max_length=max_length,
        padding='max_length',
        truncation=True,
        return_tensors='pt',
    )

    #tokenize input text
    input_ids      = enc['input_ids'].to(device)
    #
    attention_mask = enc['attention_mask'].to(device) #tells which are real , which are masks

    #model predictions
    intent_logits, slot_logits = model(input_ids, attention_mask)
    intent_id = intent_logits.argmax(dim=-1).item() #highest score wali class select
    slot_ids  = slot_logits.argmax(dim=-1)[0].tolist()

    #word back to tokens 
    word_ids = tokenizer(text, return_offsets_mapping=True).word_ids()
    words    = text.split()
    slots, seen = [], set()
    #align predictions with words 
    for i, wid in enumerate(word_ids):
        if wid is None or wid in seen:
            continue
        seen.add(wid)
        label = id2slot.get(slot_ids[i], 'O')
        if wid < len(words):
            slots.append({'token': words[wid], 'label': label})

    return {
        'intent': id2intent.get(intent_id, 'unknown'),
        'slots':  slots,
    }
