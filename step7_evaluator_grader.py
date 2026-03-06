import json
import os
import warnings
from sentence_transformers import SentenceTransformer, util

warnings.filterwarnings("ignore")

def load_json(filepath):
    if not os.path.exists(filepath):
        print(f"Error: Could not find {filepath}")
        return []
    with open(filepath, 'r') as f:
        return json.load(f)

def calculate_timestamp_similarity(generated_json, ground_truth_json):
    print("Loading Sentence-BERT Evaluator Model...")
    evaluator = SentenceTransformer('all-MiniLM-L6-v2')

    # Load both JSON files
    pipeline_data = load_json(generated_json)
    truth_data = load_json(ground_truth_json)

    if not pipeline_data or not truth_data:
        return

    total_score = 0
    valid_chunks = 0

    print("\n--- TIMESTAMP AWARE EVALUATION ---")
    
    # Loop through the ground truth chunks
    for truth_chunk in truth_data:
        start = truth_chunk['start_time']
        end = truth_chunk['end_time']
        gt_text = truth_chunk['ground_truth_caption']
        
        # Find the matching chunk in your pipeline's output
        matching_pipeline_chunk = next((item for item in pipeline_data if item['start_time'] == start and item['end_time'] == end), None)
        
        if matching_pipeline_chunk:
            gen_text = matching_pipeline_chunk['fused_caption']
            
            # Convert to vectors and calculate similarity for this specific timestamp
            embedding_gen = evaluator.encode(gen_text, convert_to_tensor=True)
            embedding_gt = evaluator.encode(gt_text, convert_to_tensor=True)
            chunk_score = util.cos_sim(embedding_gen, embedding_gt).item()
            
            # Convert to percentage
            chunk_percentage = round(chunk_score * 100, 2)
            
            print(f"\n[{start:02d}s - {end:02d}s] Score: {chunk_percentage}%")
            print(f"Truth: {gt_text}")
            print(f"Model: {gen_text}")
            
            total_score += chunk_percentage
            valid_chunks += 1
        else:
            print(f"\n[{start:02d}s - {end:02d}s] Warning: No matching chunk found in pipeline output.")

    # Calculate the final average potency score
    if valid_chunks > 0:
        average_score = round(total_score / valid_chunks, 2)
        print("\n==============================================")
        print(f"🔥 FINAL AVERAGE SIMILARITY SCORE: {average_score}% 🔥")
        print("==============================================")
    else:
        print("Error: Could not calculate average. No matching timestamps found.")

if __name__ == "__main__":
    GENERATED_JSON = "outputs/final_master_transcript.json"
    GROUND_TRUTH_JSON = "outputs/ground_truth.json"
    
    calculate_timestamp_similarity(GENERATED_JSON, GROUND_TRUTH_JSON)