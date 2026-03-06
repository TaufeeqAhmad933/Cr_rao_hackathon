import whisper
import json
import os

def transcribe_audio_with_timestamps(audio_path, output_json_path, model_size="base"):
    """
    Loads a local Whisper model, transcribes the audio, and saves timestamped segments to JSON.
    """
    print(f"Loading Whisper '{model_size}' model...")
    print("(This might take a minute to download the model weights on the very first run)")
    
    # Load the model (base is a great balance of speed and accuracy for testing)
    model = whisper.load_model(model_size)
    
    print(f"\nTranscribing: {audio_path}")
    # The transcribe function does all the heavy lifting (VAD, processing, timestamps)
    result = model.transcribe(audio_path)
    
    # Create a clean list to hold our formatted data
    transcript_data = []
    
    print("\n--- Transcription Results ---")
    for segment in result["segments"]:
        # Extract the start time, end time, and the spoken text
        segment_info = {
            "start": round(segment["start"], 2),
            "end": round(segment["end"], 2),
            "text": segment["text"].strip()
        }
        transcript_data.append(segment_info)
        print(f"[{segment_info['start']:05.2f}s - {segment_info['end']:05.2f}s]: {segment_info['text']}")
        
    # Save the structured data to our outputs folder
    with open(output_json_path, 'w') as f:
        json.dump(transcript_data, f, indent=4)
        
    print(f"\nSuccess! Timestamped transcript saved to: {output_json_path}")

if __name__ == "__main__":
    AUDIO_INPUT = "extracted_audio/audio.wav"
    OUTPUT_JSON = "outputs/audio_transcript.json"
    
    if not os.path.exists(AUDIO_INPUT):
        print(f"Error: Could not find '{AUDIO_INPUT}'. Did you run Step 1?")
    else:
        transcribe_audio_with_timestamps(AUDIO_INPUT, OUTPUT_JSON)