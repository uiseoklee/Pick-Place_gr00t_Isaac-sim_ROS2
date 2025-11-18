import pandas as pd
import os
from os import listdir
from os.path import isfile, join
import pyarrow as pa
import pyarrow.parquet as pq
import json
import numpy as np
from pathlib import Path
from PIL import Image as PILImage
import cv2
import shutil

# --- Helper functions (estimate_num_samples, load_image_as_numpy, etc.) remain unchanged ---
# ... (Keep all the helper functions from your original script here) ...
def estimate_num_samples(
    dataset_len: int, min_num_samples: int = 100, max_num_samples: int = 10_000, power: float = 0.75
) -> int:
    if dataset_len < min_num_samples:
        min_num_samples = dataset_len
    return max(min_num_samples, min(int(dataset_len**power), max_num_samples))

def load_image_as_numpy(
    fpath: str | Path, dtype: np.dtype = np.float32, channel_first: bool = True
) -> np.ndarray:
    img = PILImage.open(fpath).convert("RGB")
    img_array = np.array(img, dtype=dtype)
    if channel_first:  # (H, W, C) -> (C, H, W)
        img_array = np.transpose(img_array, (2, 0, 1))
    if np.issubdtype(dtype, np.floating):
        img_array /= 255.0
    return img_array

def sample_indices(data_len: int) -> list[int]:
    num_samples = estimate_num_samples(data_len)
    return np.round(np.linspace(0, data_len - 1, num_samples)).astype(int).tolist()

def auto_downsample_height_width(img: np.ndarray, target_size: int = 150, max_size_threshold: int = 300):
    _, height, width = img.shape
    if max(width, height) < max_size_threshold:
        return img
    downsample_factor = int(width / target_size) if width > height else int(height / target_size)
    return img[:, ::downsample_factor, ::downsample_factor]

def sample_images(image_paths: list[str]) -> np.ndarray:
    sampled_indices = sample_indices(len(image_paths))
    images = None
    for i, idx in enumerate(sampled_indices):
        path = image_paths[idx]
        img = load_image_as_numpy(path, dtype=np.uint8, channel_first=True)
        img = auto_downsample_height_width(img)
        if images is None:
            images = np.empty((len(sampled_indices), *img.shape), dtype=np.uint8)
        images[i] = img
    return images

def get_feature_stats(array: np.ndarray, axis: tuple | int, keepdims: bool) -> dict[str, list]:
    # Ensure input is a NumPy array for calculations
    if isinstance(array, list):
        array = np.array(array)
    return {
        "min": np.min(array, axis=axis, keepdims=keepdims).tolist(),
        "max": np.max(array, axis=axis, keepdims=keepdims).tolist(),
        "mean": np.mean(array, axis=axis, keepdims=keepdims).tolist(),
        "std": np.std(array, axis=axis, keepdims=keepdims).tolist(),
        "count": np.array([len(array)]).tolist(),
    }

def get_feature_stats_img(array: np.ndarray, axis: tuple | int, keepdims: bool) -> dict[str, np.ndarray]:
    return {
        "min": np.min(array, axis=axis, keepdims=keepdims),
        "max": np.max(array, axis=axis, keepdims=keepdims),
        "mean": np.mean(array, axis=axis, keepdims=keepdims),
        "std": np.std(array, axis=axis, keepdims=keepdims),
        "count": np.array([len(array)]),
    }
# --- End of Helper Functions ---

# --- Main Script Logic ---
mypath = '/robo_imitate/ros2_ws/src/robo_imitate/xarm_bringup/scripts/eef_abs_auto_manual_drop_rp_left/data/chunk-000'
video_base_path = '/robo_imitate/ros2_ws/src/robo_imitate/xarm_bringup/scripts/eef_abs_auto_manual_drop_rp_left/videos/chunk-000/' # Base path for videos
camera_names = ["wrist", "front"] # List of cameras to process

onlyfiles = [f for f in listdir(mypath) if isfile(join(mypath, f)) and f.endswith('.parquet')]
onlyfiles.sort()

jsonl_data = []

for file in onlyfiles:
    parquet_filepath = join(mypath, file)
    try:
        df = pd.read_parquet(parquet_filepath)
        print(f"Processing file: {file} | First index: {df['index'][0]}, Last index: {df['index'][len(df)-1]}")
    except Exception as e:
        print(f"Error reading {parquet_filepath}: {e}")
        continue # Skip to the next file if reading fails

    episode_dic = {}
    episode_dic['episode_index'] = int(df['episode_index'].iloc[0]) # Use iloc for safety
    episode_dic['stats'] = {}

    # --- ✨ Loop through each camera START ---
    for camera_name in camera_names:
        print(f"  Processing camera: {camera_name}")
        observation_image_path = join(video_base_path, f"observation.images.{camera_name}")
        video_filename = file.replace('.parquet', '.mp4')
        video_path = join(observation_image_path, video_filename)
        temp_img_path = join(observation_image_path, 'temp_imgs') # Unique temp path per camera? maybe share? Let's share for now.
        temp_img_path_unique = join(observation_image_path, f'temp_imgs_{file}_{camera_name}') # Use unique temp path

        # Check if video file exists
        if not isfile(video_path):
            print(f"    WARNING: Video file not found for {camera_name}: {video_path}")
            continue # Skip processing for this camera if video is missing

        # --- Video to Image Conversion ---
        img_index = 0
        os.makedirs(temp_img_path_unique, exist_ok=True) # Create unique temp dir
        print(f"    Extracting frames from: {video_path}")
        cap = cv2.VideoCapture(video_path)
        while(cap.isOpened()):
            ret, cv2_img = cap.read()
            if ret:
                img_name = join(temp_img_path_unique, f"img{img_index}.png")
                cv2.imwrite(img_name, cv2_img)
                img_index += 1
            else:
                break
        cap.release()
        print(f"    Extracted {img_index} frames.")

        if img_index == 0:
             print(f"    WARNING: No frames extracted from {video_path}. Skipping stats calculation.")
             shutil.rmtree(temp_img_path_unique) # Clean up empty temp dir
             continue

        # --- Image Sampling and Statistics ---
        img_paths = [join(temp_img_path_unique, f) for f in listdir(temp_img_path_unique) if isfile(join(temp_img_path_unique, f))]
        # Sorting is important if sample_indices relies on order, though linspace shouldn't strictly need it.
        img_paths.sort(key=lambda x: int(os.path.basename(x).replace('img','').replace('.png','')))

        try:
            ep_ft_array = sample_images(img_paths)
            temp_video_stats = get_feature_stats_img(ep_ft_array, axis=(0, 2, 3), keepdims=True)
            # Normalize image stats (assuming uint8 input)
            video_stats = {k: v if k == "count" else np.squeeze(v / 255.0, axis=0) for k, v in temp_video_stats.items()}
            video_stats = {k: v.tolist() for k, v in video_stats.items()}

            # ✨ Store stats under the correct camera key
            stats_key = f'observation.images.{camera_name}'
            episode_dic['stats'][stats_key] = video_stats
            print(f"    Calculated stats for {stats_key}")

        except Exception as e:
            print(f"    ERROR calculating image stats for {camera_name}: {e}")
        finally:
             shutil.rmtree(temp_img_path_unique) # Always clean up temp dir

    # --- ✨ Loop through each camera END ---


    # --- Process other features (state, action, etc.) ---
    # Convert DataFrame columns to lists/numpy arrays before calculating stats
    try:
        # Check if columns exist and handle potential errors during conversion/stats calculation
        if 'observation.state' in df.columns:
            # Handle potential nested lists or complex structures if needed
            observation_state_list = df['observation.state'].tolist()
            episode_dic['stats']['observation.state'] = get_feature_stats(observation_state_list, axis=0, keepdims=False) # keepdims=False for state/action

        if 'action' in df.columns:
            action_list = df['action'].tolist()
            episode_dic['stats']['action'] = get_feature_stats(action_list, axis=0, keepdims=False) # keepdims=False

        # Process metadata columns (using keepdims=True as originally)
        meta_cols = ['episode_index', 'frame_index', 'timestamp', 'next.reward', 'next.done', 'next.success', 'index', 'task_index']
        for col in meta_cols:
            if col in df.columns:
                 # Check if column is empty or has unexpected data
                if not df[col].empty:
                    try:
                        episode_dic['stats'][col] = get_feature_stats(df[col].to_numpy(), axis=0, keepdims=True)
                    except Exception as e_stat:
                        print(f"    ERROR calculating stats for column '{col}': {e_stat}")
                else:
                    print(f"    WARNING: Column '{col}' is empty.")
            else:
                 print(f"    WARNING: Column '{col}' not found in Parquet file.")

    except Exception as e_df:
        print(f"  ERROR processing non-image features for {file}: {e_df}")


    jsonl_data.append(episode_dic)
#''' # This comment seems misplaced, removing for clarity

# --- Write to JSONL file ---
output_file = 'episodes_stats.jsonl'
try:
    with open(output_file, 'w') as f:
        for l in jsonl_data:
            # Only write if stats were successfully calculated
            if 'stats' in l and l['stats']:
                 f.write(json.dumps(l) + "\n") # Use write instead of writelines for single line
    print(f"\nSuccessfully wrote statistics to {output_file}")
except Exception as e:
    print(f"\nError writing to {output_file}: {e}")