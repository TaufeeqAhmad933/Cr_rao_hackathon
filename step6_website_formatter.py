import json
import os
import warnings
from transformers import pipeline

warnings.filterwarnings("ignore")

def load_json(filepath):
    if not os.path.exists(filepath):
        return []
    with open(filepath, 'r') as f:
        return json.load(f)

def format_for_website(fused_json, audio_json, output_txt):
    if not os.path.exists(fused_json) or not os.path.exists(audio_json):
        print("Error: Could not find the required JSON files in the outputs folder.")
        return

    print("Loading Qwen Editor to format the final website article...")
    print("(Loading cleanly onto CPU...)\n")
    
    # Load BOTH the fused timeline and the raw audio transcript
    fused_data = load_json(fused_json)
    audio_data = load_json(audio_json)
    
    # Extract the fused timeline (The "What is happening visually and structurally" part)
    raw_captions = [item['fused_caption'] for item in fused_data]
    timeline_text = " ".join(raw_captions)
    
    # Extract the exact spoken words (The "What was exactly said" part)
    exact_quotes = " ".join([item['text'] for item in audio_data])
    
    # Load our lightweight Qwen model
    generator = pipeline(
        "text-generation", 
        model="Qwen/Qwen2.5-0.5B-Instruct", 
        device="cpu" 
    )
    
    # The New, Smarter Prompt combining both modalities
    prompt = f"""<|system|>
You are an expert copywriter. Your job is to write a single, beautifully flowing paragraph summarizing a video for a website. 
You have two sources of data: the visual timeline of what happens, and the exact spoken quotes.
Blend the visual actions with the exact spoken quotes naturally. Do not repeat robotic phrases (like "A man is sitting").
<|user|>
Visual & Action Timeline: {timeline_text}
Exact Spoken Words: "{exact_quotes}"

Write one clean, natural, and engaging paragraph summarizing this video. Include some of the exact spoken words in quotes.
<|assistant|>
"""
    
    # Generate the smooth paragraph (Gave it a few more tokens so it can include quotes)
    output = generator(prompt, max_new_tokens=200, temperature=0.3, return_full_text=False)
    final_paragraph = output[0]['generated_text'].strip()
    
    # Save it to a text file for your website to read
    with open(output_txt, 'w') as f:
        f.write(final_paragraph)
        
    print("--- FINAL WEBSITE OUTPUT ---")
    print(final_paragraph)
    print("----------------------------")
    print(f"\nSuccess! Rich, quote-filled paragraph saved to: {output_txt}")

if __name__ == "__main__":
    FUSED_JSON = "outputs/final_master_transcript.json"
    AUDIO_JSON = "outputs/audio_transcript.json"
    OUTPUT_TXT = "outputs/website_output.txt"
    
    format_for_website(FUSED_JSON, AUDIO_JSON, OUTPUT_TXT)