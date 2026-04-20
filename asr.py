"""
asr.py: Speech Input & ASR using OpenAI Whisper
Accepts audio file path or microphone input.
Returns N-best transcription hypotheses.
"""

import whisper
import torch
import numpy as np

LANG_MAP = {
    'en': 'english',
    'ur': 'urdu',
}

def load_model(model_size: str = 'base') -> whisper.Whisper:
    """
    Load Whisper model.
    Sizes: tiny, base, small, medium, large
    'base' is a good balance of speed and accuracy for both en + ur.
    'medium' or 'large' recommended for better Urdu performance.
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[ASR] Loading Whisper '{model_size}' on {device}...")
    model = whisper.load_model(model_size, device=device)
    return model


def transcribe(
    model: whisper.Whisper,
    audio_path: str,
    language: str = None,        # None = auto-detect
    n_hypotheses: int = 3,       # number of beam hypotheses to return
    beam_size: int = 5,
) -> dict:
    """
    Transcribe audio and return top-N hypotheses.

    Args:
        model:        loaded Whisper model
        audio_path:   path to .wav / .mp3 / .m4a file
        language:     'en', 'ur', or None for auto-detect
        n_hypotheses: how many alternative transcriptions to return
        beam_size:    beam search width (larger = better but slower)

    Returns:
        {
          'language':    detected/specified language code,
          'hypotheses':  [{'text': str, 'avg_logprob': float}, ...],
          'best':        str   (top hypothesis text)
        }
    """
    whisper_lang = LANG_MAP.get(language) if language else None

    # Whisper beam search — returns multiple hypotheses
    result = model.transcribe(
        audio_path,
        language=whisper_lang,
        beam_size=beam_size,
        best_of=n_hypotheses,
        verbose=False,
        word_timestamps=False,
        without_timestamps=True,
    )

    detected_lang = result.get('language', language or 'unknown')

    # Extract segments → join into full transcript
    best_text = result['text'].strip()

    # Build hypothesis list from segments (Whisper returns per-segment logprobs)
    segments = result.get('segments', [])
    avg_logprob = np.mean([s['avg_logprob'] for s in segments]) if segments else 0.0

    # For N-best: re-run with temperature sampling as fallback variants
    hypotheses = [{'text': best_text, 'avg_logprob': float(avg_logprob)}]

    if n_hypotheses > 1:
        temps = [0.2, 0.5, 0.8]
        for t in temps[:n_hypotheses - 1]:
            r = model.transcribe(
                audio_path,
                language=whisper_lang,
                temperature=t,
                verbose=False,
                without_timestamps=True,
            )
            text = r['text'].strip()
            segs = r.get('segments', [])
            lp = np.mean([s['avg_logprob'] for s in segs]) if segs else -999.0
            if text and text != best_text:
                hypotheses.append({'text': text, 'avg_logprob': float(lp)})

    # Sort by logprob descending (higher = more confident)
    hypotheses.sort(key=lambda x: x['avg_logprob'], reverse=True)

    return {
        'language':   detected_lang,
        'hypotheses': hypotheses,
        'best':       hypotheses[0]['text'],
    }


def record_from_mic(duration: int = 5, sample_rate: int = 16000) -> str:
    """
    Record audio from microphone and save to a temp file.
    Requires: pip install sounddevice scipy

    Args:
        duration:    seconds to record
        sample_rate: Hz (Whisper expects 16000)

    Returns:
        path to saved .wav file
    """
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
    write(tmp.name, sample_rate, audio)
    return tmp.name


