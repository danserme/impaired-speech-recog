import queue
import sys
import sounddevice as sd
import soundfile as sf
import numpy as np
from faster_whisper import WhisperModel

# --- Configuration ---
MODEL_PATH = "./faster_whisper_finetuned"

# For MacOS only, "cpu" with "int8" compression is usually the fastest and safest configuration
DEVICE = "cpu"
COMPUTE_TYPE = "int8"
SAMPLE_RATE = 16000 # Whisper models expect 16kHz audio
TEMP_AUDIO_FILE = "temp_recording.wav"

def record_audio():
    """Records audio from the microphone until the user presses Enter."""
    q = queue.Queue()

    def callback(indata, frames, time, status):
        """This runs in the background and grabs chunks of audio."""
        if status:
            print(status, file=sys.stderr)
        q.put(indata.copy())

    print("\n--- Audio Recorder ---")
    input("Press ENTER to START recording...")
    print("🎙️ Recording... (Press ENTER again to STOP)")

    # Start the microphone stream
    stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, callback=callback)
    with stream:
        input() # Wait for the user to press Enter
    print("✅ Recording stopped. Processing...")

    # Compile the recorded chunks into a single audio array
    audio_data = []
    while not q.empty():
        audio_data.append(q.get())

    audio_data = np.concatenate(audio_data, axis=0)

    # Save to a temporary WAV file
    sf.write(TEMP_AUDIO_FILE, audio_data, SAMPLE_RATE)
    return TEMP_AUDIO_FILE

def main():
    print("Loading AI Model into memory... (This takes a few seconds)")
    # Load the fine-tuned model
    model = WhisperModel(MODEL_PATH, device=DEVICE, compute_type=COMPUTE_TYPE)
    print("Model loaded successfully!")

    while True:
        try:
            # 1. Record the audio
            audio_file = record_audio()

            # 2. Transcribe the audio
            print("🧠 Transcribing...")
            segments, info = model.transcribe(audio_file, beam_size=5, language="en")

            # 3. Print the results!
            print("\n" + "="*40)
            print("📝 TRANSCRIPTION RESULT:")
            for segment in segments:
                print(f"[{segment.start:.2f}s -> {segment.end:.2f}s] {segment.text}")
            print("="*40 + "\n")

        except KeyboardInterrupt:
            print("\nExiting application. Goodbye!")
            break

if __name__ == "__main__":
    main()