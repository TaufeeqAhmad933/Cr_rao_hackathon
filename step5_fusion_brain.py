import json
import os
import warnings
import torch
from transformers import pipeline

# Suppress warnings to keep the terminal output clean
warnings.filterwarnings("ignore")

def load_json(filepath):
    """Utility to safely load a JSON file."""
    if not os.path.exists(filepath):
        return []
    with open(filepath, 'r') as f:
        return json.load(f)

def fuse_all_modalities(audio_file, vision_file, events_file, output_file, chunk_size=5):
    """
    Chunks the timeline and uses a local LLM to fuse Vision, Speech, and Audio Events 
    into a single cohesive scene description.
    """
    print("Loading TinyLlama LLM for Multimodal Fusion...")
    print("(Loading cleanly onto CPU...)\n")
    
    # FIX: Forcing device to CPU and removing the float16 mapping that causes Windows CPU crashes
    generator = pipeline(
        "text-generation", 
        model="Qwen/Qwen2.5-0.5B-Instruct", 
        device="cpu"  # <-- Forces standard execution
    )
    
    # Load our three data streams
    speech_data = load_json(audio_file)
    vision_data = load_json(vision_file)
    events_data = load_json(events_file)
    
    if not vision_data:
        print("Error: Vision data is missing!")
        return

    fused_results = []
    
    # Determine the total length of the video based on the last visual frame
    max_time = max([v['timestamp'] for v in vision_data]) + chunk_size
    
    print(f"--- Fusing Modalities (Processing in {chunk_size}s chunks) ---")
    
    for start_time in range(0, max_time, chunk_size):
        end_time = start_time + chunk_size
        
        # 1. Gather Visuals for this chunk
        visuals_in_chunk = [v['description'] for v in vision_data if start_time <= v['timestamp'] < end_time]
        unique_visuals = list(set(visuals_in_chunk)) # Remove BLIP's duplicate descriptions
        visual_context = ", ".join(unique_visuals) if unique_visuals else "No visual changes."
        
        # 2. Gather Speech for this chunk
        speech_in_chunk = [a['text'] for a in speech_data if (a['start'] < end_time and a['end'] > start_time)]
        speech_context = " ".join(speech_in_chunk) if speech_in_chunk else "No speech."
        
        # 3. Gather Audio Events for this chunk
        events_in_chunk = [e['event'] for e in events_data if (e['start'] < end_time and e['end'] > start_time)]
        unique_events = list(set(events_in_chunk))
        events_context = ", ".join(unique_events) if unique_events else "Silence."
        
        # --- The Prompt Engineering ---
        prompt = f"""<|system|>
You are an AI that combines visual descriptions, spoken words, and background sounds into exactly one short, cohesive sentence summarizing the scene. Do not add extra fluff.
<|user|>
Visuals: {visual_context}
Background Sounds: {events_context}
Spoken words: "{speech_context}"
Write exactly one sentence describing what is happening in this specific timeframe.
<|assistant|>
"""
        # Generate the fused text (return_full_text=False prevents it from echoing the prompt)
        output = generator(prompt, max_new_tokens=60, temperature=0.3, do_sample=True, return_full_text=False)
        
        # Extract just the Assistant's reply
        fused_text = output[0]['generated_text'].strip()
        
        # Clean up the output (sometimes TinyLlama adds weird quotes or newlines)
        fused_text = fused_text.replace('\n', ' ').strip('"')
        
        print(f"[{start_time:02d}s - {end_time:02d}s]: {fused_text}")
        
        fused_results.append({
            "start_time": start_time,
            "end_time": end_time,
            "fused_caption": fused_text
        })
        
    # Save the final Master Transcript
    with open(output_file, 'w') as f:
        json.dump(fused_results, f, indent=4)
        
    print(f"\nSuccess! Final Fused Master Transcript saved to: {output_file}")

if __name__ == "__main__":
    AUDIO_JSON = "outputs/audio_transcript.json"
    VISION_JSON = "outputs/vision_transcript.json"
    EVENTS_JSON = "outputs/audio_events.json"
    OUTPUT_JSON = "outputs/final_master_transcript.json"
    
    fuse_all_modalities(AUDIO_JSON, VISION_JSON, EVENTS_JSON, OUTPUT_JSON, chunk_size=5)