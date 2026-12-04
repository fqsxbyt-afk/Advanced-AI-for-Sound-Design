import numpy as np
import sounddevice as sd
import torch
from pythonosc.udp_client import SimpleUDPClient
from transformers import pipeline

pipe = pipeline("audio-classification", model="firdhokk/speech-emotion-recognition-with-openai-whisper-large-v3")
from transformers import AutoProcessor, AutoModelForAudioClassification

processor = AutoProcessor.from_pretrained("firdhokk/speech-emotion-recognition-with-openai-whisper-large-v3")
model = AutoModelForAudioClassification.from_pretrained("firdhokk/speech-emotion-recognition-with-openai-whisper-large-v3", device_map="auto")

EMOTION_MODEL_ID = "firdhokk/speech-emotion-recognition-with-openai-whisper-large-v3"
MAX_HOST = "127.0.0.1"
MAX_PORT  = 8000

SAMPLE_RATE = 16000
BLOCK_DURATION = 0.25
SILENCE_THRESHOLD  = 0.015
SILENCE_HANGOVER = 0.70
MIN_SPEECH_SEC = 0.45
MAX_UTTERANCE_SEC = 8.0


def get_device_and_dtype():
    if torch.cuda.is_available():
        return 0, torch.float16
    if torch.backends.mps.is_available():
        return "mps", torch.float16
    return -1, torch.float32 


def main():
    device, dtype = get_device_and_dtype()
    print(f"Loading emotion model '{EMOTION_MODEL_ID}'...")

    classifier = pipeline(
        "audio-classification",
        model=EMOTION_MODEL_ID,
        device=device,
        torch_dtype=dtype,
    )

    osc = SimpleUDPClient(MAX_HOST, MAX_PORT)
    print(f"Listening to mic and sending OSC to {MAX_HOST}:{MAX_PORT}. Press Ctrl+C to stop.\n")

    block_samples = int(SAMPLE_RATE * BLOCK_DURATION)
    hangover_blocks = max(1, int(round(SILENCE_HANGOVER / BLOCK_DURATION)))
    min_blocks = max(1, int(round(MIN_SPEECH_SEC / BLOCK_DURATION)))
    max_blocks = max(1, int(round(MAX_UTTERANCE_SEC / BLOCK_DURATION)))

    audio_buffer = []
    speech_blocks = 0
    silent_blocks =  0
    in_speech = False

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=block_samples,
    ) as stream:
        try:
            while True:
                data, _ = stream.read(block_samples)
                mono = np.squeeze(data)
                rms = float(np.sqrt(np.mean(np.square(mono)))) if mono.size else 0.0
                is_voice = rms >= SILENCE_THRESHOLD   

                if is_voice:
                    if not in_speech:
                        in_speech = True
                        audio_buffer = [] 
                        speech_blocks = 0
                    audio_buffer.append(mono)
                    speech_blocks += 1
                    silent_blocks = 0
                elif in_speech:
                    audio_buffer.append(mono)
                    silent_blocks += 1

                if in_speech and (
                    silent_blocks >= hangover_blocks or len(audio_buffer) >= max_blocks
                ):
                    if speech_blocks >= min_blocks:
                        utterance = np.concatenate(audio_buffer).astype(np.float32)

                        preds = classifier(
                            {"array": utterance, "sampling_rate": SAMPLE_RATE},
                            top_k=1,   
                        )
                        if preds:
                            top = preds[0]
                            label = str(top["label"])
                            score =  float(top["score"])
                            print(f"[Emotion -> Max] {label} ({score:.2f})")
                            osc.send_message("/emotion", label)
                            osc.send_message("/emotion/score", score)

                    audio_buffer = []
                    speech_blocks = 0
                    silent_blocks = 0
                    in_speech = False          
 
        except KeyboardInterrupt:
            print("\nStopped.")


if __name__ == "__main__":
    main()