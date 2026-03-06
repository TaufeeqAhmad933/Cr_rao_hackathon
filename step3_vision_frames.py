import os
import json
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

def generate_frame_descriptions(frames_dir, output_json_path):
    """
    Loads a local BLIP Vision model, generates a caption for each extracted frame,
    and saves the timestamped descriptions to a JSON log.
    """
    print("Loading BLIP Vision Model...")
    print("(This will take a minute to download the model weights on the first run)\n")
    
    # Load the processor and model from HuggingFace
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

    vision_data = []
    
    # Sort files to ensure we process them in chronological order
    frame_files = sorted([f for f in os.listdir(frames_dir) if f.endswith('.jpg')])
    
    print(f"Found {len(frame_files)} frames. Generating descriptions...\n")
    print("--- Visual Descriptions ---")
    
    for filename in frame_files:
        # Extract the exact timestamp from our filename (e.g., 'frame_0004s.jpg' -> 4)
        try:
            timestamp_str = filename.replace("frame_", "").replace("s.jpg", "")
            timestamp = int(timestamp_str)
        except ValueError:
            continue
            
        img_path = os.path.join(frames_dir, filename)
        
        # Open the image and convert to RGB (required by BLIP)
        raw_image = Image.open(img_path).convert('RGB')
        
        # Generate the caption
        inputs = processor(raw_image, return_tensors="pt")
        out = model.generate(**inputs)
        caption = processor.decode(out[0], skip_special_tokens=True)
        
        print(f"[Time: {timestamp:02d}s]: {caption}")
        
        # Store the data
        vision_data.append({
            "timestamp": timestamp,
            "description": caption
        })
        
    # Save to our outputs folder
    with open(output_json_path, 'w') as f:
        json.dump(vision_data, f, indent=4)
        
    print(f"\nSuccess! Visual descriptions saved to: {output_json_path}")

if __name__ == "__main__":
    FRAMES_DIR = "extracted_frames"
    OUTPUT_JSON = "outputs/vision_transcript.json"
    
    if not os.path.exists(FRAMES_DIR) or len(os.listdir(FRAMES_DIR)) == 0:
        print(f"Error: Could not find frames in '{FRAMES_DIR}'. Did you run Step 1?")
    else:
        generate_frame_descriptions(FRAMES_DIR, OUTPUT_JSON)