import json
import os
import warnings
import librosa
from transformers import pipeline

# Suppress some of the messy HuggingFace/Librosa warnings to keep the terminal clean
warnings.filterwarnings("ignore")

def detect_audio_events(audio_path, output_json_path, chunk_duration=2.0):
    """
    Slices the audio file into chunks and uses an Audio Spectrogram Transformer
    to classify the dominant ambient sound or event in each chunk.
    """
    print("Loading Audio Event Detection Model (AST)...")
    print("(This will download the model weights on the first run)\n")
    
    # Load the MIT AST model fine-tuned on AudioSet
    classifier = pipeline("audio-classification", model="MIT/ast-finetuned-audioset-10-10-0.4593")

    print(f"Loading audio file: {audio_path}")
    # librosa loads the audio into a mathematical array at a 16kHz sample rate
    audio_array, sample_rate = librosa.load(audio_path, sr=16000)
    
    total_duration = len(audio_array) / sample_rate
    events_data = []

    print("\n--- Audio Event Labels ---")
    
    # Loop through the audio in 2-second chunks
    for start_time in range(0, int(total_duration), int(chunk_duration)):
        end_time = min(start_time + chunk_duration, total_duration)
        
        # Calculate the exact array indices for this chunk of time
        start_sample = int(start_time * sample_rate)
        end_sample = int(end_time * sample_rate)
        audio_chunk = audio_array[start_sample:end_sample]
        
        # If the chunk is empty (end of file), break
        if len(audio_chunk) == 0:
            break
            
        # Pass the chunk to the model
        predictions = classifier(audio_chunk)
        
        # The model returns a list of probabilities. We just want the top 1 prediction.
        top_event = predictions[0]['label']
        
        print(f"[{int(start_time):02d}s - {int(end_time):02d}s]: {top_event}")
        
        events_data.append({
            "start": start_time,
            "end": end_time,
            "event": top_event
        })

    # Save to outputs
    with open(output_json_path, 'w') as f:
        json.dump(events_data, f, indent=4)
        
    print(f"\nSuccess! Audio event labels saved to: {output_json_path}")

if __name__ == "__main__":
    AUDIO_INPUT = "extracted_audio/audio.wav"
    OUTPUT_JSON = "outputs/audio_events.json"
    
    if not os.path.exists(AUDIO_INPUT):
        print(f"Error: Could not find '{AUDIO_INPUT}'. Did you run Step 1?")
    else:
        detect_audio_events(AUDIO_INPUT, OUTPUT_JSON, chunk_duration=2.0)