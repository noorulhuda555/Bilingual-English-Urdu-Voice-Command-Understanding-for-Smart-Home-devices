"""
paraphrase.py: Para-SSL Paraphrase Generation
Uses a pretrained T5 model to generate N paraphrases of a given utterance.
Filters them by semantic similarity to keep only task-relevant ones.
"""

from transformers import T5ForConditionalGeneration, T5Tokenizer
from sentence_transformers import SentenceTransformer, util
import torch
from typing import List

# Paraphrase generation: fine-tuned T5 on PAWS paraphrase dataset
PARA_MODEL_NAME = 'Vamsi/T5_Paraphrase_Paws'

# Semantic similarity filter: multilingual, handles Urdu + English
SIM_MODEL_NAME  = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'


class ParaphraseGenerator:
    def __init__(
        self,
        para_model_name: str = PARA_MODEL_NAME,
        sim_model_name:  str = SIM_MODEL_NAME,
        sim_threshold:   float = 0.82,   # minimum cosine similarity to keep
        device:          str = None,
    ):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.sim_threshold = sim_threshold

        print(f"[Para] Loading paraphrase model: {para_model_name}")
        self.tokenizer   = T5Tokenizer.from_pretrained(para_model_name)
        self.para_model  = T5ForConditionalGeneration.from_pretrained(para_model_name).to(self.device)

        print(f"[Para] Loading similarity model: {sim_model_name}")
        self.sim_model   = SentenceTransformer(sim_model_name, device=self.device)

    def generate(
        self,
        text: str,
        n: int = 5,
        num_beams: int = 10,
        max_length: int = 128,
    ) -> List[str]:
        """
        Generate up to N paraphrases of the input text.

        Args:
            text:       input utterance (English or Urdu)
            n:          number of paraphrases to return after filtering
            num_beams:  beam width (generate more candidates before filtering)
            max_length: max token length of output

        Returns:
            List of filtered paraphrase strings (may be < n if filter is strict)
        """
        # T5 expects a prefix for this model
        input_text = f"paraphrase: {text} </s>"
        inputs = self.tokenizer.encode(
            input_text, return_tensors='pt', max_length=max_length,
            truncation=True
        ).to(self.device)

        # Beam search with num_return_sequences to get candidates
        with torch.no_grad():
            outputs = self.para_model.generate(
                inputs,
                max_length=max_length,
                num_beams=num_beams,
                num_return_sequences=min(num_beams, n * 2),  # over-generate then filter
                early_stopping=True,
                no_repeat_ngram_size=2,
                temperature=1.0,
            )

        candidates = [
            self.tokenizer.decode(o, skip_special_tokens=True, clean_up_tokenization_spaces=True)
            for o in outputs
        ]

        # Remove duplicates and the original
        candidates = [c for c in set(candidates) if c.lower() != text.lower()]

        # Filter by semantic similarity to the original
        filtered = self._filter_by_similarity(text, candidates, n)
        return filtered

    def _filter_by_similarity(
        self, original: str, candidates: List[str], top_n: int
    ) -> List[str]:
        """
        Keep only candidates with cosine similarity >= threshold to original.
        Returns up to top_n, sorted by similarity descending.
        """
        if not candidates:
            return []

        orig_emb  = self.sim_model.encode(original,    convert_to_tensor=True)
        cand_embs = self.sim_model.encode(candidates,  convert_to_tensor=True)

        scores = util.cos_sim(orig_emb, cand_embs)[0]  # shape: (len(candidates),)

        # Keep those above threshold
        scored = [
            (candidates[i], float(scores[i]))
            for i in range(len(candidates))
            if float(scores[i]) >= self.sim_threshold
        ]
        scored.sort(key=lambda x: x[1], reverse=True)

        return [text for text, _ in scored[:top_n]]

    def augment_hypotheses(
        self, hypotheses: List[str], n_per_hyp: int = 3
    ) -> List[str]:
        """
        Given multiple ASR hypotheses, generate paraphrases for each
        and return a deduplicated expanded set.

        Args:
            hypotheses:   list of ASR transcripts (from asr.py output)
            n_per_hyp:    paraphrases to generate per hypothesis

        Returns:
            Expanded list: originals + paraphrases, deduplicated
        """
        expanded = list(hypotheses)
        seen = set(h.lower() for h in hypotheses)

        for hyp in hypotheses:
            paras = self.generate(hyp, n=n_per_hyp)
            for p in paras:
                if p.lower() not in seen:
                    expanded.append(p)
                    seen.add(p.lower())

        return expanded

