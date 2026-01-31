"""
Audio Pipeline for Lab 3:
Process an audio file – perform STT, multi-factor confidence scoring,
PII redaction, summarization, TTS generation, and structured audit logging.
"""

import os
import json
import datetime
from typing import Tuple, List

from dotenv import load_dotenv
from google.cloud import speech, texttospeech
import librosa
import numpy as np
import spacy
import re


# -------------------------------------------------
# 1. LOAD ENVIRONMENT
# -------------------------------------------------
def load_env(env_path: str = ".env") -> None:
    """Load Google Cloud credentials if provided."""
    load_dotenv(env_path)
    creds = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    if creds:
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = creds


# -------------------------------------------------
# 3. SPEECH TO TEXT
# -------------------------------------------------
def transcribe_audio(audio_path: str) -> Tuple[str, List]:
    """Transcribe audio and return transcript + word confidences."""
    client = speech.SpeechClient()

    with open(audio_path, "rb") as f:
        audio_bytes = f.read()

    audio = speech.RecognitionAudio(content=audio_bytes)
    config = speech.RecognitionConfig(
        encoding=speech.RecognitionConfig.AudioEncoding.MP3,
        sample_rate_hertz=44100,
        audio_channel_count=2,
        enable_automatic_punctuation=True,
        enable_word_time_offsets=True,
        language_code="en-US",
    )

    response = client.recognize(config=config, audio=audio)

    words = []
    transcript_parts = []
    print(f"Speech-to-Text response: {len(response.results)} results")
    
    for result in response.results:
        alt = result.alternatives[0]
        print(f"Transcript: '{alt.transcript}' (confidence: {alt.confidence})")
        transcript_parts.append(alt.transcript)
        for w in alt.words:
            words.append({"word": w.word, "confidence": alt.confidence})

    transcript = " ".join(transcript_parts)
    print(f"Final transcript: '{transcript}'")
    return transcript, words


# -------------------------------------------------
# 4. SIGNAL-TO-NOISE RATIO
# -------------------------------------------------
def calculate_snr(audio_path: str) -> float:
    """Compute rough signal-to-noise ratio in dB."""
    y, sr = librosa.load(audio_path, sr=None)
    rms_signal = np.mean(np.square(y))
    # crude noise estimate (using median absolute deviation)
    noise_est = np.median(np.abs(y - np.mean(y))) ** 2 + 1e-10
    snr = 10 * np.log10(rms_signal / noise_est)
    return round(float(snr), 2)


# -------------------------------------------------
# 5. PERPLEXITY-LIKE METRIC
# -------------------------------------------------
def calculate_perplexity(word_confidences: List[float]) -> float:
    """Inverse of average confidence."""
    if not word_confidences:
        return float("inf")
    avg_conf = sum(word_confidences) / len(word_confidences)
    return 1.0 / max(avg_conf, 1e-6)


# -------------------------------------------------
# 6. MULTI-FACTOR CONFIDENCE
# -------------------------------------------------
def multi_factor_confidence(api_conf: float, snr: float, perplexity: float) -> Tuple[float, str]:
    """Combine API, SNR, and perplexity into one weighted confidence."""
    snr_norm = min(max(snr / 30.0, 0.0), 1.0)
    perp_norm = 1.0 - min(max(perplexity / 5.0, 0.0), 1.0)  # lower perplexity = higher confidence
    combined = round((api_conf * 0.6) + (snr_norm * 0.25) + (perp_norm * 0.15), 3)
    if combined >= 0.85:
        label = "HIGH"
    elif combined >= 0.6:
        label = "MEDIUM"
    else:
        label = "LOW"
    return combined, label


# -------------------------------------------------
# 7. PII REDACTION
# -------------------------------------------------
def redact_pii(text: str) -> Tuple[str, List[dict]]:
    """Redact credit card numbers, names, etc."""
    nlp = spacy.load("en_core_web_sm")
    redacted = text
    redactions = []

    # credit-card numbers
    pattern = r"\b(?:\d[ -]?){13,16}\b"
    for match in re.findall(pattern, text):
        redacted = redacted.replace(match, "[REDACTED_CARD]")
        redactions.append({"type": "CREDIT_CARD", "text": match})

    # NER-based person names
    doc = nlp(text)
    for ent in doc.ents:
        if ent.label_ == "PERSON":
            redacted = redacted.replace(ent.text, "[REDACTED_NAME]")
            redactions.append({"type": "PERSON", "text": ent.text})

    return redacted, redactions


# -------------------------------------------------
# 8. SUMMARISATION
# -------------------------------------------------
def summarize_text(text: str, max_sentences: int = 5) -> str:
    """Simple extractive summary: take first N sentences."""
    sentences = re.split(r'(?<=[.!?]) +', text)
    # Take more sentences for a better summary
    summary = " ".join(sentences[:max_sentences]).strip()
    return summary


# -------------------------------------------------
# 9. TEXT-TO-SPEECH
# -------------------------------------------------
def synthesize_speech(text: str, output_path: str, voice_name: str = "en-US-Neural2-F") -> str:
    """Generate speech from text using Google Cloud TTS."""
    client = texttospeech.TextToSpeechClient()
    synthesis_input = texttospeech.SynthesisInput(text=text)
    voice = texttospeech.VoiceSelectionParams(
        language_code="en-US",
        name=voice_name,
        ssml_gender=texttospeech.SsmlVoiceGender.FEMALE,
    )
    audio_config = texttospeech.AudioConfig(audio_encoding=texttospeech.AudioEncoding.MP3)
    response = client.synthesize_speech(
        input=synthesis_input, voice=voice, audio_config=audio_config
    )
    with open(output_path, "wb") as out:
        out.write(response.audio_content)
    return output_path


# -------------------------------------------------
# 10. STRUCTURED AUDIT LOG
# -------------------------------------------------
def write_audit_log(log_data: dict, log_path: str) -> None:
    """Append JSON log line to file."""
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_data) + "\n")


# -------------------------------------------------
# 11. MAIN PIPELINE
# -------------------------------------------------
def main():
    load_env()
    # Get the directory where this script is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_audio = os.path.join(script_dir, "test_audio.mp3")
    input_file = os.getenv("INPUT_AUDIO", default_audio)
    
    # Skip preprocessing and use original audio directly
    transcript, words = transcribe_audio(input_file)
    word_conf = [w.get("confidence", 0.0) for w in words]
    api_conf = round(sum(word_conf) / len(word_conf), 3) if word_conf else 0.0
    snr_val = calculate_snr(input_file)
    perplex = calculate_perplexity(word_conf)
    combined_score, level = multi_factor_confidence(api_conf, snr_val, perplex)

    redacted_text, redactions = redact_pii(transcript)
    summary = summarize_text(redacted_text)
    print(f"Summary text: '{summary}'")
    synthesize_speech(summary, "output_summary.mp3")

    # write transcript
    with open("output_transcript.txt", "w", encoding="utf-8") as f:
        f.write(redacted_text)

    # structured audit
    log_entry = {
        "timestamp": datetime.datetime.utcnow().isoformat(),
        "input": input_file,
        "api_confidence": api_conf,
        "snr_db": snr_val,
        "perplexity": perplex,
        "combined_score": combined_score,
        "confidence_level": level,
        "redactions": redactions,
    }
    write_audit_log(log_entry, "audit.log")

    print("✅ Audio pipeline completed successfully.")
    print(f"Confidence Level: {level} ({combined_score})")


if __name__ == "__main__":
    main()
