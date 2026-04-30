"""
asr.py: Speech Input & ASR using OpenAI Whisper Accepts audio file path or microphone input. Returns N-best transcription hypotheses.
"""

import whisper #wrapper/package to use whisper model 
import torch  #whisper runs on pytorch 
import numpy as np

#if we speak a sentence having both, it will map to more dominating lang
LANG_MAP = {
    'en': 'english',
    'ur': 'urdu',
}

#load the whisper model 
#we choose base as size as its balanced
def load_model(model_size: str = 'base') -> whisper.Whisper: #base is used for good speed 
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[ASR] Loading Whisper '{model_size}' on {device}...")
    model = whisper.load_model(model_size, device=device)
    return model

#Convert audio to text and return multiple possible transcriptions (N-best)
def transcribe(
    model: whisper.Whisper,
    audio_path: str,
    language: str = None,        #if none then auto detect
    n_hypotheses: int = 3,       #returns top N candidates
    beam_size: int = 5, #to control beam search 
) -> dict:

    whisper_lang = LANG_MAP.get(language) if language else None
   
    #returns multiple hypotheses
    result = model.transcribe(
        audio_path,
        language=whisper_lang,
        beam_size=beam_size, #explore 5 possible sequences
        best_of=n_hypotheses, ##return top N candidates 
        verbose=False, 
        word_timestamps=False,
        without_timestamps=True,
    )

    detected_lang = result.get('language', language or 'unknown')

    #Extract segments and join into full transcript
    best_text = result['text'].strip() #extra space remove

    segments = result.get('segments', []) #audio is split into segemnts
    
    #each segment in audio has a log probability
    #get avergae of that probability
    avg_logprob = np.mean([s['avg_logprob'] for s in segments]) if segments else 0.0

    #create hypotheses list
    hypotheses = [{'text': best_text, 'avg_logprob': float(avg_logprob)}]

    if n_hypotheses > 1:
        temps = [0.2, 0.5, 0.8]
        #Loop to generate additional variants
        for t in temps[:n_hypotheses - 1]:
            r = model.transcribe(
                audio_path,
                language=whisper_lang,
                temperature=t,
                verbose=False,
                without_timestamps=True,
            )
            text = r['text'].strip() #re run with temp
            segs = r.get('segments', [])
            lp = np.mean([s['avg_logprob'] for s in segs]) if segs else -999.0
            if text and text != best_text: #avoid dupliacted 
                hypotheses.append({'text': text, 'avg_logprob': float(lp)})

    # Sort by logprob descending ,higher = more confident
    hypotheses.sort(key=lambda x: x['avg_logprob'], reverse=True)

    return {
        'language':   detected_lang,
        'hypotheses': hypotheses,
        'best':       hypotheses[0]['text'],
    }

#optional functionality 
def record_from_mic(duration: int = 5, sample_rate: int = 16000) -> str:

    try:
        import sounddevice as sd
        from scipy.io.wavfile import write
        import tempfile, os
    except ImportError:
        raise ImportError("Install sounddevice and scipy: pip install sounddevice scipy")

    print(f"[ASR] Recording for {duration} seconds... Speak now!")
    audio = sd.rec(int(duration * sample_rate), samplerate=sample_rate,
                   channels=1, dtype='float32')
    sd.wait()
    print("[ASR] Recording complete.")

    tmp = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
    #Writes audio data into file
    write(tmp.name, sample_rate, audio)
    return tmp.name #file path is returned 


