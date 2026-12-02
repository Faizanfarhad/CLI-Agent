###################TTS part

# if TTS failed then try to install the "alsa-utils" package and run again 
from pocket_tts import TTSModel, export_model_state
import scipy.io.wavfile
import subprocess
from typing import Optional 
from pathlib import Path
import platform
from config import OWN_VOICE_PATH,VOICE_DEVICE,COMPUTE_TYPE

tts_model = TTSModel.load_model(language="english")

def speak_model(text:str,own_voice:Optional[str | None] = OWN_VOICE_PATH):
    """_summary_

    Args:
        text (str): the text that you want the model to spell 
        own_voice (Optional[str  |  None]): str should be the path of your own voice or ['alba' (en) for english
'giovanni' (it) for italin, 
'lola' (es) for spanish,
'juergen' (de) ,
'rafael' (pt),
'estelle' (fr) for french,
'anna' (en) for english,
'azelma' (en) for english,
'bill_boerst' (en) for english,
'caro_davy' (en) for english,
'charles' (en) for english,
'cosette' (en) for english,
'eponine' (en) for english,
'eve' (en) for english,
'fantine' (en) for english,
'george' (en) for english,
'jane' (en) for english,
'jean' (en) for english,
'javert' (en) for english,
'marius' (en) for english,
'mary' (en) for english,
'michael' (en) for english,
'paul' (en) for english,
'peter_yearsley' (en) for english,
'stuart_bell' (en) for english,
'vera' (en) for english
]
    """
    
    global tts_model
    
    available_voices = ['bill_boerst','caro_davy','charles','cosette','eponine','eve',
        'fantine',
        'george' ,
        'jane' ,
        'jean' ,
        'javert' ,
        'marius' ,
        'mary',
        'michael',
        'paul' ,
        'peter_yearsley',
        'stuart_bell' ,
        'vera' 
        ]
    
    
    if own_voice is None:
        voice_prompt = "eve"
    elif own_voice in available_voices:
        voice_prompt = own_voice
    elif Path(own_voice).is_file():
        voice_prompt = own_voice
    else:
        raise ValueError(
            "own_voice must be a supported voice name or an existing audio file."
        )

    model_state = tts_model.get_state_for_audio_prompt(voice_prompt)
        
    export_model_state(model_state, "testing/some_voice.safetensors")
        
    # Later, load it quickly, this is quite fast as it's just reading the kvcache
    # from disk and doesn't do any others computations.
    model_state_copy = tts_model.get_state_for_audio_prompt("testing/some_voice.safetensors")

    audio = tts_model.generate_audio(model_state_copy, text)
    scipy.io.wavfile.write("testing/output.wav", tts_model.sample_rate, audio.numpy())
    
    player = "afplay" if platform.system() == "Darwin" else "aplay"
    
    result = subprocess.run(
        [player, "testing/output.wav"],
        capture_output=True,
        text=True,
        )
    if result.returncode != 0:
        return (result.stderr or "Audio playback failed", False)
    return True

#################mic listener

from collections import deque
import numpy as np
import sounddevice as sd
import torch
from silero_vad import load_silero_vad
from faster_whisper import WhisperModel

from config import (
    ASR_BEAM_SIZE,
    ASR_INITIAL_PROMPT,
    ASR_LANGUAGE,
    ASR_MODEL_NAME,
    SAMPLE_RATE,
    PRE_BUFFER_CHUNKS,
    CHUNK_SAMPLES,
    SPEECH_THRESHOLD,
    SILENCE_CHUNKS
    )

device = VOICE_DEVICE

vad_model = load_silero_vad()
asr_model = WhisperModel(ASR_MODEL_NAME, device=device, compute_type=COMPUTE_TYPE)


def transcribe(audio_np: np.ndarray) -> str:
    # Whisper expects 16 kHz float32 in [-1, 1]; normalize quiet microphone input.
    peak = float(np.max(np.abs(audio_np))) if audio_np.size else 0.0
    if peak > 0:
        audio_np = audio_np * (0.95 / peak)
    segments, _ = asr_model.transcribe(
        audio_np,
        beam_size=ASR_BEAM_SIZE,
        language=ASR_LANGUAGE,
        initial_prompt=ASR_INITIAL_PROMPT,
        condition_on_previous_text=False,
    )
    return "".join(seg.text for seg in segments).strip()

def listen_loop():
    pre_buffer = deque(maxlen=PRE_BUFFER_CHUNKS)
    speech_buffer = []
    speaking = False
    silence_counter = 0
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=CHUNK_SAMPLES) as stream:
        print("Listening...")
        while True:
            chunk, _ = stream.read(CHUNK_SAMPLES)
            chunk_1d = chunk.squeeze().copy()
            speech_prob = vad_model(torch.from_numpy(chunk_1d), SAMPLE_RATE).item()
            if speech_prob >= SPEECH_THRESHOLD:
                if not speaking:
                    speaking = True
                    speech_buffer.extend(pre_buffer)  # prepend audio right before trigger
                speech_buffer.append(chunk_1d)
                silence_counter = 0
            elif speaking:
                speech_buffer.append(chunk_1d)
                silence_counter += 1
                if silence_counter >= SILENCE_CHUNKS:
                    # Utterance finished -> run ASR
                    utterance = np.concatenate(speech_buffer)
                    text = transcribe(utterance)
                    if text:
                        print(f"You: {text}")
                    # Reset state
                    speaking = False
                    silence_counter = 0
                    speech_buffer.clear()
                    pre_buffer.clear()
                    return text
            else:
                pre_buffer.append(chunk_1d)

def listen_to_mic()->str:
    """_summary_
    model listen the user voice until the threshold of silence   
    Returns:
        _type_: str
    """

    text = listen_loop()
    return text
