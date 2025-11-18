#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Int32
from cv_bridge import CvBridge, CvBridgeError
import transforms3d as t3d

import numpy as np
import cv2
import os
import argparse
import time
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import json
import re  # For file scanning
import glob # For file scanning
import sys  # ( [FIX] Added missing import for sys.argv

class CartesianEpisodeRecorder(Node):
    def __init__(self, data_dir, hz, precision):
        super().__init__('cartesian_episode_recorder')

        # === ( [MODIFIED] Added left camera subscription ===
        self.image_wrist_sub = self.create_subscription(Image, '/rgb_wrist', self.wrist_image_callback, 1)
        self.image_front_sub = self.create_subscription(Image, '/rgb_front', self.front_image_callback, 1)
        self.image_left_sub = self.create_subscription(Image, '/rgb_left', self.left_image_callback, 1) # <-- Added
        # === [MODIFIED] END ===

        self.pose_sub = self.create_subscription(PoseStamped, '/current_pose', self.pose_callback, 1)
        self.joint_sub = self.create_subscription(JointState, '/joint_states', self.joint_state_callback, 1)
        self.control_sub = self.create_subscription(Int32, '/start_episode_saving', self.control_callback, 10)

        self.cv_bridge = CvBridge()
        self.Hz = hz
        self.decimal_precision = precision
        self.DATA_DIR = data_dir

        # === ( [MODIFIED] Added left image variable ===
        self.latest_wrist_image = None
        self.latest_front_image = None
        self.latest_left_image = None # <-- Added
        self.latest_pose = None
        self.latest_gripper_pos = None
        # === [MODIFIED] END ===

        # (timestamp, wrist_img, front_img, left_img, pose, gripper_pos)
        self.episode_data = [] 

        self.is_recording = False
        
        self.episode_index = -1
        self.global_frame_index = 0

        self.setup_directories() 
        self.load_existing_dataset_info() # File scanning logic
        
        self.timer = self.create_timer(1.0 / self.Hz, self.timer_callback)
        self.get_logger().info(f"Cartesian Episode Recorder started. Saving to '{self.DATA_DIR}' at {self.Hz}Hz.")
        self.get_logger().info(f"Waiting for start signal... (Next episode index will be: {self.episode_index + 1})")

    def setup_directories(self):
        self.root_dir = os.path.abspath(self.DATA_DIR)
        self.data_chunk_dir = os.path.join(self.root_dir, "data", "chunk-000")
        self.wrist_video_chunk_dir = os.path.join(self.root_dir, "videos", "chunk-000", "observation.images.wrist")
        self.front_video_chunk_dir = os.path.join(self.root_dir, "videos", "chunk-000", "observation.images.front")
        # === ( [MODIFIED] Added left camera directory ===
        self.left_video_chunk_dir = os.path.join(self.root_dir, "videos", "chunk-000", "observation.images.left") # <-- Added
        os.makedirs(self.data_chunk_dir, exist_ok=True)
        os.makedirs(self.wrist_video_chunk_dir, exist_ok=True)
        os.makedirs(self.front_video_chunk_dir, exist_ok=True)
        os.makedirs(self.left_video_chunk_dir, exist_ok=True) # <-- Added
        # === [MODIFIED] END ===

    # Robust index loading logic (as corrected before)
    def load_existing_dataset_info(self):
        parquet_files = glob.glob(os.path.join(self.data_chunk_dir, "episode_*.parquet"))
        
        max_index = -1
        if parquet_files:
            self.get_logger().info(f"Found {len(parquet_files)} existing parquet files. Scanning...")
            episode_regex = re.compile(r"episode_(\d{6})\.parquet")
            for f in parquet_files:
                match = episode_regex.search(os.path.basename(f))
                if match:
                    idx = int(match.group(1))
                    if idx > max_index:
                        max_index = idx
        
        self.episode_index = max_index
        self.global_frame_index = 0
        
        if self.episode_index == -1:
            self.get_logger().info("No existing episodes found. Starting new dataset from index 0.")
            return

        self.get_logger().info(f"Filesystem scan found episodes up to index {self.episode_index}.")

        info_path = os.path.join(self.root_dir, "info.json")
        info_json_valid = False
        try:
            if os.path.exists(info_path):
                with open(info_path, 'r') as f: info = json.load(f)
                expected_total_episodes = self.episode_index + 1
                
                if "total_episodes" in info and info["total_episodes"] == expected_total_episodes:
                    self.global_frame_index = int(info.get("total_frames", 0)) # Cast to int
                    self.get_logger().info(f"Resuming from in-sync info.json. Total frames: {self.global_frame_index}.")
                    info_json_valid = True
                else:
                    self.get_logger().warn("WARNING: 'info.json' is OUT OF SYNC with filesystem data.")
                    self.get_logger().warn(f"info.json says {info.get('total_episodes')} episodes, but filesystem has {expected_total_episodes}.")
            else:
                self.get_logger().warn("WARNING: 'info.json' not found.")
        except Exception as e:
            self.get_logger().warn(f"Error reading 'info.json': {e}.")

        if not info_json_valid:
            self.get_logger().warn("Attempting to recover global_frame_index from last parquet file...")
            try:
                last_parquet_path = os.path.join(self.data_chunk_dir, f"episode_{self.episode_index:06d}.parquet")
                df = pd.read_parquet(last_parquet_path, columns=['index'])
                if not df.empty:
                    last_global_index = df['index'].iloc[-1]
                    self.global_frame_index = int(last_global_index) + 1 # Cast to int
                    self.get_logger().info(f"Recovered global_frame_index from parquet. Next index will start at: {self.global_frame_index}")
                else:
                    self.get_logger().warn(f"Last parquet file '{last_parquet_path}' was empty. Resetting global_frame_index to 0.")
                    self.global_frame_index = 0
            except Exception as e:
                self.get_logger().error(f"Failed to read last parquet file: {e}. Resetting global_frame_index to 0.")
                self.global_frame_index = 0

    def wrist_image_callback(self, msg):
        try:
            self.latest_wrist_image = self.cv_bridge.imgmsg_to_cv2(msg, "bgr8")
        except CvBridgeError as e:
            self.get_logger().error(f"Wrist CV Bridge Error: {e}")

    def front_image_callback(self, msg):
        try:
            self.latest_front_image = self.cv_bridge.imgmsg_to_cv2(msg, "bgr8")
        except CvBridgeError as e:
            self.get_logger().error(f"Front CV Bridge Error: {e}")

    # === ( [NEW CALLBACK] ===
    def left_image_callback(self, msg):
        try:
            self.latest_left_image = self.cv_bridge.imgmsg_to_cv2(msg, "bgr8")
        except CvBridgeError as e:
            self.get_logger().error(f"Left CV Bridge Error: {e}")
    # === [NEW CALLBACK] END ===

    def pose_callback(self, msg):
        self.latest_pose = msg

    def joint_state_callback(self, msg):
        try:
            gripper_index = msg.name.index('gripper_left_joint') 
            self.latest_gripper_pos = msg.position[gripper_index]
        except (ValueError, IndexError):
            if self.latest_gripper_pos is None:
                   self.get_logger().warn("Could not find 'gripper_left_joint' in /joint_states. Using 0.0 for gripper.", once=True)
                   self.latest_gripper_pos = 0.0

    def control_callback(self, msg):
        if msg.data == 2:
            if not self.is_recording: self.start_new_episode()
        elif msg.data == -1:
            if self.is_recording: self.finalize_episode()

    def timer_callback(self):
        # === ( [MODIFIED] Check for left_image ===
        if self.is_recording and all(v is not None for v in [
            self.latest_wrist_image, 
            self.latest_front_image, 
            self.latest_left_image, # <-- Added
            self.latest_pose, 
            self.latest_gripper_pos
        ]):
        # === [MODIFIED] END ===
            current_time = self.get_clock().now()
            resized_wrist_image = cv2.resize(self.latest_wrist_image, (224, 224))
            resized_front_image = cv2.resize(self.latest_front_image, (224, 224))
            resized_left_image = cv2.resize(self.latest_left_image, (224, 224)) # <-- Added
            
            # === ( [MODIFIED] Append left_image ===
            self.episode_data.append((
                current_time, 
                resized_wrist_image, 
                resized_front_image, 
                resized_left_image, # <-- Added
                self.latest_pose, 
                self.latest_gripper_pos
            ))
            # === [MODIFIED] END ===

    def start_new_episode(self):
        self.is_recording = True
        self.episode_index += 1
        self.episode_data = []
        # === ( [MODIFIED] Reset left_image ===
        self.latest_wrist_image = None
        self.latest_front_image = None
        self.latest_left_image = None # <-- Added
        self.latest_pose = None
        self.latest_gripper_pos = None
        # === [MODIFIED] END ===
        self.get_logger().info(f"----------------- STARTING EPISODE {self.episode_index:06d} -----------------")

    def finalize_episode(self):
        if len(self.episode_data) < 2:
            self.get_logger().warn("Not enough data to save episode. Cancelling.")
            self.is_recording = False
            self.episode_index -= 1
            return

        self.get_logger().info(f"----------------- FINALIZING EPISODE {self.episode_index:06d} ({len(self.episode_data)} frames) -----------------")
        self.is_recording = False

        df = self.create_dataframe() 

        parquet_path = os.path.join(self.data_chunk_dir, f'episode_{self.episode_index:06d}.parquet')
        table = pa.Table.from_pandas(df)
        pq.write_table(table, parquet_path)
        self.get_logger().info(f"Saved data to {parquet_path}")

        # === ( [MODIFIED] Extract left_images ===
        wrist_images = [data[1] for data in self.episode_data]
        front_images = [data[2] for data in self.episode_data]
        left_images = [data[3] for data in self.episode_data] # <-- Added
        # === [MODIFIED] END ===

        wrist_video_path = os.path.join(self.wrist_video_chunk_dir, f'episode_{self.episode_index:06d}.mp4')
        self.save_video(wrist_images, wrist_video_path, "Wrist")

        front_video_path = os.path.join(self.front_video_chunk_dir, f'episode_{self.episode_index:06d}.mp4')
        self.save_video(front_images, front_video_path, "Front")

        # === ( [MODIFIED] Save left_video ===
        left_video_path = os.path.join(self.left_video_chunk_dir, f'episode_{self.episode_index:06d}.mp4') # <-- Added
        self.save_video(left_images, left_video_path, "Left") # <-- Added
        # === [MODIFIED] END ===

        self.global_frame_index += len(df)
        self.update_info_json() 

        self.get_logger().info("Episode finalized successfully.")

    # ( [MODIFIED] create_dataframe (Obs=Abs, Act=Abs)
    def create_dataframe(self):
        observations = []
        actions = []
        timestamps_ns = [] # Store timestamps for dataframe

        # 1. Observation list creation (Absolute EEF Pose)
        # (timestamp, wrist_img, front_img, left_img, pose_msg, gripper_pos)
        for timestamp, _, _, _, pose_msg, gripper_pos in self.episode_data:
            if pose_msg is None or gripper_pos is None: continue
            
            p, o = pose_msg.pose.position, pose_msg.pose.orientation
            roll, pitch, yaw = t3d.euler.quat2euler([o.w, o.x, o.y, o.z], axes='sxyz')
            
            state = [p.x, p.y, p.z, roll, pitch, yaw, float(gripper_pos)]
            
            observations.append(np.round(state, self.decimal_precision))
            timestamps_ns.append(timestamp.nanoseconds)

        # 2. Action list creation (Absolute EEF Pose at t+1)
        if len(observations) >= 2:
            for i in range(len(observations) - 1):
                actions.append(observations[i+1]) # Action[t] is Observation[t+1]
            actions.append(observations[-1]) # Last action is copy of last obs
        elif len(observations) == 1:
            actions.append(observations[0]) # Only one frame, action is same as obs
            
        # 3. Construct DataFrame
        df_data = []
        
        num_frames = min(len(observations), len(actions))
        if num_frames == 0:
            self.get_logger().warn("No valid frames to create dataframe.")
            return pd.DataFrame(df_data)

        start_time_ns = timestamps_ns[0]
        for i in range(num_frames):
            elapsed_time_ns = timestamps_ns[i] - start_time_ns
            df_data.append({
                'observation.state': observations[i].tolist(),
                'action': actions[i].tolist(), 
                'episode_index': self.episode_index,
                'frame_index': i,
                'timestamp': round(elapsed_time_ns / 1e9, self.decimal_precision),
                'next.reward': 1.0 if i == num_frames - 1 else 0.0,
                'next.done': True if i == num_frames - 1 else False,
                'next.success': True if i == num_frames - 1 else False,
                'index': self.global_frame_index + i,
                'task_index': 0
            })

        return pd.DataFrame(df_data)
    # === [MODIFICATION] END ===

    # Robust save_video function
    def save_video(self, images, video_path, camera_name="Video"):
        if not images:
            self.get_logger().warn(f"No images to save for {camera_name} video.")
            return

        valid_images = [img for img in images if img is not None and hasattr(img, 'shape')]
        if not valid_images:
            self.get_logger().error(f"No valid images found for {camera_name}.")
            return
            
        height, width, channels = valid_images[0].shape
        if channels != 3:
             self.get_logger().error(f"Invalid image shape {valid_images[0].shape} for {camera_name}.")
             return

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(video_path, fourcc, float(self.Hz), (width, height))
        if not out.isOpened():
             self.get_logger().error(f"Failed to open video writer {video_path}"); return
        
        fc = 0
        for frame in images:
            if frame is not None and frame.shape == (height, width, channels):
                out.write(frame)
                fc += 1
            else:
                self.get_logger().warn(f"Invalid frame in {camera_name}, skipping.", throttle_duration_sec=5.0)
        out.release()
        
        if fc > 0: self.get_logger().info(f"Saved {camera_name} video ({fc} frames) to {video_path}")
        else: self.get_logger().warn(f"No valid frames written for {camera_name}."); os.remove(video_path)


    # === ( [MODIFIED] Add left camera to info.json ===
    def update_info_json(self):
        info_path = os.path.join(self.root_dir, "info.json")
        
        # Names match Absolute/Absolute logic
        action_names = ["x", "y", "z", "roll", "pitch", "yaw", "gripper_pos"]
        observation_names = ["x", "y", "z", "roll", "pitch", "yaw", "gripper_pos"]

        # Cast to standard python types for JSON serialization
        total_episodes_int = int(self.episode_index + 1)
        total_frames_int = int(self.global_frame_index)

        info = {
            "total_episodes": total_episodes_int,
            "total_frames": total_frames_int,
            "fps": float(self.Hz),
            "features": {
                "action": {"dtype": "float32", "shape": [7], "names": action_names},
                "observation.state": {"dtype": "float32", "shape": [7], "names": observation_names},
                "observation.images.wrist": {"dtype": "str", "shape": [1], "names": None},
                "observation.images.front": {"dtype": "str", "shape": [1], "names": None},
                "observation.images.left": {"dtype": "str", "shape": [1], "names": None}, # <-- Added
                "index": {"dtype": "int64", "shape": [1], "names": None},
                "task_index": {"dtype": "int64", "shape": [1], "names": None}
            }
        }
        with open(info_path, 'w') as f:
            json.dump(info, f, indent=4)
    # === [MODIFIED] END ===

def main(args=None):
    rclpy.init(args=args)
    
    parser = argparse.ArgumentParser(description='Cartesian Space Data Recorder for LeRobot format')
    parser.add_argument('--data_dir', type=str, default='eef_abs_auto_manual_drop_rp_left', help='Directory to save the dataset')
    parser.add_argument('--hz', type=float, default=10.0, help='Recording frequency')
    parser.add_argument('--precision', type=int, default=5, help='Decimal precision for float values')
    
    # This script uses parse_args(), which doesn't need sys.argv explicitly
    parsed_args = parser.parse_args() 
    
    if os.path.exists(parsed_args.data_dir):
        print(f"Data directory '{parsed_args.data_dir}' already exists. Attempting to resume...")
    else:
        print(f"Data directory '{parsed_args.data_dir}' not found. Creating new directory.")
    
    recorder_node = CartesianEpisodeRecorder(
        data_dir=parsed_args.data_dir,
        hz=parsed_args.hz,
        precision=parsed_args.precision
    )
    
    try:
        rclpy.spin(recorder_node)
    except KeyboardInterrupt:
        recorder_node.get_logger().info("Interrupted by user. Finalizing if recording...")
        if recorder_node.is_recording:
            recorder_node.finalize_episode()
    finally:
        recorder_node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()