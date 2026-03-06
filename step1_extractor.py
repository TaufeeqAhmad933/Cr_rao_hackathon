import os
import cv2
from moviepy.video.io.ffmpeg_tools import ffmpeg_extract_audio

def extract_audio_and_frames(video_path, audio_output_path, frames_output_dir, frame_rate=2):
    """
    Extracts audio from a video and samples frames at a specific interval.
    
    :param video_path: Path to the input .mp4 file.
    :param audio_output_path: Path to save the extracted .wav file.
    :param frames_output_dir: Directory to save the extracted .jpg frames.
    :param frame_rate: Extract 1 frame every 'frame_rate' seconds.
    """
    
    print(f"Processing video: {video_path}")
    
   # --- 1. Audio Extraction ---
    print("Extracting audio...")
    try:
        # This streams the extraction directly, using almost zero RAM!
        ffmpeg_extract_audio(video_path, audio_output_path)
        print(f"Audio successfully saved to {audio_output_path}")
    except Exception as e:
        print(f"Error extracting audio: {e}")
        return

    # --- 2. Frame Extraction ---
    print(f"Extracting frames (1 frame every {frame_rate} seconds)...")
    try:
        vidcap = cv2.VideoCapture(video_path)
        fps = vidcap.get(cv2.CAP_PROP_FPS) # Get the original frames per second
        frame_interval = int(fps * frame_rate) # Calculate how many frames to skip
        
        success, image = vidcap.read()
        count = 0
        saved_count = 0
        
        while success:
            # Only save the frame if it matches our desired interval
            if count % frame_interval == 0:
                # Calculate the timestamp in seconds for naming
                timestamp = count // fps 
                frame_name = os.path.join(frames_output_dir, f"frame_{int(timestamp):04d}s.jpg")
                cv2.imwrite(frame_name, image)
                saved_count += 1
                
            success, image = vidcap.read()
            count += 1
            
        print(f"Successfully extracted {saved_count} frames to {frames_output_dir}")
    except Exception as e:
        print(f"Error extracting frames: {e}")
    finally:
        vidcap.release()

if __name__ == "__main__":
    # Define our paths based on the folders we created
    INPUT_VIDEO = "input_videos/sample.mp4" 
    AUDIO_OUT = "extracted_audio/audio.wav"
    FRAMES_DIR = "extracted_frames"
    
    # Make sure to drop a video named 'sample.mp4' in your input_videos folder!
    if not os.path.exists(INPUT_VIDEO):
        print(f"Error: Please place a video file at '{INPUT_VIDEO}' before running.")
    else:
        extract_audio_and_frames(INPUT_VIDEO, AUDIO_OUT, FRAMES_DIR, frame_rate=2)