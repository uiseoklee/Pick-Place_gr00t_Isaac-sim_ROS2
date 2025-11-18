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
import re  # ✨ 필요함
import glob # ✨ 필요함

class CartesianEpisodeRecorder(Node):
    def __init__(self, data_dir, hz, precision):
        super().__init__('cartesian_episode_recorder')

        self.image_wrist_sub = self.create_subscription(Image, '/rgb_wrist', self.wrist_image_callback, 1)
        self.image_front_sub = self.create_subscription(Image, '/rgb_front', self.front_image_callback, 1)

        self.pose_sub = self.create_subscription(PoseStamped, '/current_pose', self.pose_callback, 1)
        self.joint_sub = self.create_subscription(JointState, '/joint_states', self.joint_state_callback, 1)
        self.control_sub = self.create_subscription(Int32, '/start_episode_saving', self.control_callback, 10)

        self.cv_bridge = CvBridge()
        self.Hz = hz
        self.decimal_precision = precision
        self.DATA_DIR = data_dir

        self.latest_wrist_image = None
        self.latest_front_image = None
        self.latest_pose = None
        self.latest_gripper_pos = None

        self.episode_data = [] # (timestamp, wrist_img, front_img, pose, gripper_pos)

        self.is_recording = False
        
        self.episode_index = -1
        self.global_frame_index = 0

        self.setup_directories() 
        self.load_existing_dataset_info() # ✨ 로직 변경됨
        
        self.timer = self.create_timer(1.0 / self.Hz, self.timer_callback)
        self.get_logger().info(f"Cartesian Episode Recorder started. Saving to '{self.DATA_DIR}' at {self.Hz}Hz.")
        self.get_logger().info(f"Waiting for start signal... (Next episode index will be: {self.episode_index + 1})")

    def setup_directories(self):
            self.root_dir = os.path.abspath(self.DATA_DIR)
            self.data_chunk_dir = os.path.join(self.root_dir, "data", "chunk-000")
            self.wrist_video_chunk_dir = os.path.join(self.root_dir, "videos", "chunk-000", "observation.images.wrist")
            self.front_video_chunk_dir = os.path.join(self.root_dir, "videos", "chunk-000", "observation.images.front")
            os.makedirs(self.data_chunk_dir, exist_ok=True)
            os.makedirs(self.wrist_video_chunk_dir, exist_ok=True)
            os.makedirs(self.front_video_chunk_dir, exist_ok=True)

    # === ✨ (핵심 수정) 파일 시스템 우선 스캔 ===
    def load_existing_dataset_info(self):
        """
        항상 파일 시스템을 먼저 스캔하여 실제 마지막 에피소드 인덱스를 찾습니다.
        그 후에 info.json을 읽어 global_frame_index를 복원하려고 시도합니다.
        """
        
        # 1. 파일 시스템을 스캔하여 'episode_index'의 사실(ground truth)을 확인합니다.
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
        
        # self.episode_index는 이제 실제 파일 기준 마지막 인덱스입니다 (예: 14)
        self.episode_index = max_index

        # 2. global_frame_index의 기본값을 0으로 설정합니다.
        self.global_frame_index = 0
        
        if self.episode_index == -1:
            # 파일이 전혀 없음 -> 새로 시작
            self.get_logger().info("No existing episodes found. Starting new dataset from index 0.")
            return

        # 파일이 존재함 (max_index >= 0)
        self.get_logger().info(f"Filesystem scan found episodes up to index {self.episode_index}.")

        # 3. 이제 info.json을 읽어 'global_frame_index'를 복원 시도합니다.
        info_path = os.path.join(self.root_dir, "info.json")
        try:
            if os.path.exists(info_path):
                with open(info_path, 'r') as f:
                    info = json.load(f)
                
                # info.json이 파일 시스템과 동기화되었는지 확인합니다.
                # total_episodes는 (마지막 인덱스 + 1)이어야 합니다. (예: 14 + 1 = 15)
                expected_total_episodes = self.episode_index + 1
                
                if "total_episodes" in info and info["total_episodes"] == expected_total_episodes:
                    # 동기화됨! -> global_frame_index를 신뢰합니다.
                    self.global_frame_index = info.get("total_frames", 0)
                    self.get_logger().info(f"Resuming from in-sync info.json. Total frames: {self.global_frame_index}.")
                else:
                    # 동기화 안됨! -> info.json을 무시하고 경고합니다.
                    self.get_logger().warn("WARNING: 'info.json' is OUT OF SYNC with filesystem data.")
                    self.get_logger().warn(f"info.json says {info.get('total_episodes')} episodes, but filesystem has {expected_total_episodes}.")
                    self.get_logger().warn("Ignoring info.json 'total_frames'. Resetting global frame index to 0.")
                    self.global_frame_index = 0
            else:
                # info.json이 없음 -> 경고하고 frame_index를 0으로 둡니다.
                self.get_logger().warn("WARNING: 'info.json' not found. Cannot resume 'total_frames'.")
                self.get_logger().warn("Resetting global frame index to 0 for new data.")
                self.global_frame_index = 0
                
        except Exception as e:
            self.get_logger().warn(f"Error reading 'info.json': {e}. Resetting global frame index to 0.")
            self.global_frame_index = 0
    # === ✨ 수정 끝 ===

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
            if self.is_recording and all(v is not None for v in [self.latest_wrist_image, self.latest_front_image, self.latest_pose, self.latest_gripper_pos]):
                current_time = self.get_clock().now()
                resized_wrist_image = cv2.resize(self.latest_wrist_image, (224, 224))
                resized_front_image = cv2.resize(self.latest_front_image, (224, 224))
                self.episode_data.append((current_time, resized_wrist_image, resized_front_image, self.latest_pose, self.latest_gripper_pos))

    def start_new_episode(self):
        self.is_recording = True
        # self.episode_index는 14 (또는 -1)로 설정되어 있습니다.
        self.episode_index += 1 # 15 (또는 0)이 됩니다.
        self.episode_data = []
        self.get_logger().info(f"----------------- STARTING EPISODE {self.episode_index:06d} -----------------")

    def finalize_episode(self):
            if len(self.episode_data) < 2:
                self.get_logger().warn("Not enough data to save episode. Cancelling.")
                self.is_recording = False
                self.episode_index -= 1 # 인덱스 원복
                return

            self.get_logger().info(f"----------------- FINALIZING EPISODE {self.episode_index:06d} ({len(self.episode_data)} frames) -----------------")
            self.is_recording = False

            # global_frame_index는 info.json에서 복원되었거나 0으로 리셋되었습니다.
            df = self.create_dataframe() 

            parquet_path = os.path.join(self.data_chunk_dir, f'episode_{self.episode_index:06d}.parquet')
            table = pa.Table.from_pandas(df)
            pq.write_table(table, parquet_path)
            self.get_logger().info(f"Saved data to {parquet_path}")

            wrist_images = [data[1] for data in self.episode_data]
            front_images = [data[2] for data in self.episode_data]

            wrist_video_path = os.path.join(self.wrist_video_chunk_dir, f'episode_{self.episode_index:06d}.mp4')
            self.save_video(wrist_images, wrist_video_path, "Wrist")

            front_video_path = os.path.join(self.front_video_chunk_dir, f'episode_{self.episode_index:06d}.mp4')
            self.save_video(front_images, front_video_path, "Front")

            # 현재 에피소드의 프레임 수를 더합니다.
            self.global_frame_index += len(df)
            self.update_info_json() # info.json 업데이트

            self.get_logger().info("Episode finalized successfully.")

    def create_dataframe(self):
            observations, actions = [], []

            for _, _, _, pose_msg, gripper_pos in self.episode_data:
                p, o = pose_msg.pose.position, pose_msg.pose.orientation
                roll, pitch, yaw = t3d.euler.quat2euler([o.w, o.x, o.y, o.z], axes='sxyz')
                
                state = [p.x, p.y, p.z, roll, pitch, yaw, gripper_pos]
                
                observations.append(np.round(state, self.decimal_precision))

            for i in range(len(observations) - 1):
                actions.append(observations[i+1]) 
            
            if observations:
                actions.append(observations[-1])
            
            df_data = []
            start_time_ns = self.episode_data[0][0].nanoseconds
            for i, (timestamp, _, _, _, _) in enumerate(self.episode_data):
                elapsed_time_ns = timestamp.nanoseconds - start_time_ns
                df_data.append({
                    'observation.state': observations[i].tolist(),
                    'action': actions[i].tolist(), 
                    'episode_index': self.episode_index,
                    'frame_index': i,
                    'timestamp': round(elapsed_time_ns / 1e9, self.decimal_precision),
                    'next.reward': 1.0 if i == len(self.episode_data) - 1 else 0.0,
                    'next.done': True if i == len(self.episode_data) - 1 else False,
                    'next.success': True if i == len(self.episode_data) - 1 else False,
                    # 'index'는 이 에피소드가 시작된 global frame index부터 시작합니다.
                    'index': self.global_frame_index + i,
                    'task_index': 0
                })

            return pd.DataFrame(df_data)

    def save_video(self, images, video_path, camera_name="Video"):
        if not images:
            self.get_logger().warn(f"No images to save for {camera_name} video.")
            return

        height, width, _ = images[0].shape
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(video_path, fourcc, float(self.Hz), (width, height))
        for frame in images:
            out.write(frame)
        out.release()
        self.get_logger().info(f"Saved {camera_name} video to {video_path}")

    def update_info_json(self):
            info_path = os.path.join(self.root_dir, "info.json")
            
            action_names = ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]
            observation_names = ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]

            info = {
                "total_episodes": self.episode_index + 1, # (예: 14 + 1 = 15)
                "total_frames": self.global_frame_index, # 복원되었거나 새로 누적된 총 프레임 수
                "fps": self.Hz,
                "features": {
                    "action": {"dtype": "float32", "shape": [7], "names": action_names},
                    "observation.state": {"dtype": "float32", "shape": [7], "names": observation_names},
                    "observation.images.wrist": {"dtype": "str", "shape": [1], "names": None},
                    "observation.images.front": {"dtype": "str", "shape": [1], "names": None},
                    "index": {"dtype": "int64", "shape": [1], "names": None},
                    "task_index": {"dtype": "int64", "shape": [1], "names": None}
                }
            }
            with open(info_path, 'w') as f:
                json.dump(info, f, indent=4)

def main(args=None):
    rclpy.init(args=args)
    
    parser = argparse.ArgumentParser(description='Cartesian Space Data Recorder for LeRobot format')
    parser.add_argument('--data_dir', type=str, default='test', help='Directory to save the dataset')
    parser.add_argument('--hz', type=float, default=10.0, help='Recording frequency')
    parser.add_argument('--precision', type=int, default=5, help='Decimal precision for float values')
    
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