"""
paraphrase.py: Para-SSL Paraphrase Generation Uses a pretrained T5 model to generate N paraphrases of a given utterance.
Filters them by semantic similarity to keep only task-relevant ones.
"""

#T5forconditionalgeneration = paraphrasing
#T5toeknizer = convert text to tokens 
from transformers import T5ForConditionalGeneration, T5Tokenizer
from sentence_transformers import SentenceTransformer, util
import torch
#to specify types of elements contained within a list
from typing import List


# Paraphrase generation: 
# fine-tuned T5 on PAWS paraphrase dataset
PARA_MODEL_NAME = 'Vamsi/T5_Paraphrase_Paws'

#similarity model
#multilingual = both english and urdu
SIM_MODEL_NAME  = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2' #to handle both english and urdu 

class ParaphraseGenerator:
    def __init__(
        self,
        para_model_name: str = PARA_MODEL_NAME,
        sim_model_name:  str = SIM_MODEL_NAME,
        sim_threshold:   float = 0.82,   #strict to prevent bad paraphrases 
        device:          str = None,
    ):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.sim_threshold = sim_threshold

        #lioad T5 model
        print(f"[Para] Loading paraphrase model: {para_model_name}")
        self.tokenizer   = T5Tokenizer.from_pretrained(para_model_name)
        self.para_model  = T5ForConditionalGeneration.from_pretrained(para_model_name).to(self.device)

        #loading similarity model
        #convertes sentences to embeddings for sematic comparison of paraphrases and original sentences
        print(f"[Para] Loading similarity model: {sim_model_name}")
        self.sim_model   = SentenceTransformer(sim_model_name, device=self.device)

    def generate(
        self,
        text: str,
        n: int = 5, # 5 paraphrase sentences 
        num_beams: int = 10, # explore 10 candidates to ensure good qulity
        max_length: int = 128,
    ) -> List[str]:
        
        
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
                num_beams=num_beams, #5
                num_return_sequences=min(num_beams, n * 2),  # over-generate 
                early_stopping=True,
                no_repeat_ngram_size=2, #prevents repeating 2-word tokens/phtrases
                temperature=1.0, #balanced diversity 
            )

        #decode outputs 
        #convert id to text
        candidates = [
            self.tokenizer.decode(o, skip_special_tokens=True, clean_up_tokenization_spaces=True)
            for o in outputs
        ]

        #Remove duplicates and original to avoid redundancy
        candidates = [c for c in set(candidates) if c.lower() != text.lower()]

        #filter using similarity to original 
        filtered = self._filter_by_similarity(text, candidates, n)
        return filtered



#helper function to remove filter by similarity
    def _filter_by_similarity(
        self, original: str, candidates: List[str], top_n: int
    ) -> List[str]:
        if not candidates:
            return [] #nothing is returned incase empty candidates
        
        #convert to embeddings 
        orig_emb  = self.sim_model.encode(original,    convert_to_tensor=True)
        cand_embs = self.sim_model.encode(candidates,  convert_to_tensor=True)

        #cosin similarity score
        scores = util.cos_sim(orig_emb, cand_embs)[0]  # shape: (len(candidates),)

        # Keep those above threshold
        scored = [
            (candidates[i], float(scores[i]))
            for i in range(len(candidates))
            if float(scores[i]) >= self.sim_threshold
        ] 
        #get best similaity by sorting in descending order 
        scored.sort(key=lambda x: x[1], reverse=True)

        #return top N similar texts 
        return [text for text, _ in scored[:top_n]]

    #Simply a loop that runs generate() 
    # on a whole list of sentences to create a massive dataset for training.
    def augment_hypotheses(
        self, hypotheses: List[str], n_per_hyp: int = 3
    ) -> List[str]:
        expanded = list(hypotheses)
        seen = set(h.lower() for h in hypotheses) #track duplicates

        for hyp in hypotheses:
            #generated multiple versions of each sentence
            paras = self.generate(hyp, n=n_per_hyp)
            for p in paras:
                #add unique ones 
                if p.lower() not in seen:
                    expanded.append(p)
                    seen.add(p.lower())

        return expanded #full list of hypotheses
