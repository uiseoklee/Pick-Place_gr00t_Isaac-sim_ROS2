#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
# geometry_msgs/PoseStamped는 더 이상 주 명령에 사용되지 않음
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float64MultiArray
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from cv_bridge import CvBridge

import numpy as np
import cv2
import time
import subprocess
import re
import io
import zmq
import msgpack
import threading
# transforms3d와 ros2_numpy는 더 이상 필요하지 않습니다.
# import transforms3d as t3d
# from ros2_numpy import numpify, msgify

# --- call_ros2_service 함수 전체 삭제 ---
# (이 스크립트는 'joint_trajectory_controller'가 이미 활성화되었다고 가정합니다)


# --- 인코딩/디코딩 함수 (변경 없음) ---
def encode_custom_classes(obj):
    if isinstance(obj, np.ndarray):
        buf = io.BytesIO()
        np.save(buf, obj, allow_pickle=False)
        return {"__ndarray_class__": True, "as_npy": buf.getvalue()}
    return obj

def decode_custom_classes(obj):
    if isinstance(obj, dict) and "__ndarray_class__" in obj:
        return np.load(io.BytesIO(obj["as_npy"]), allow_pickle=False)
    return obj

# --- Gr00tPolicyClient 클래스 (변경 없음) ---
class Gr00tPolicyClient:
    def __init__(self, host="localhost", port=5555, timeout_ms=15000):
        self.host, self.port, self.timeout_ms = host, port, timeout_ms
        self.context = zmq.Context()
        self._create_socket()
        print(f"Connected to GR00T policy server at tcp://{host}:{port}")

    def _create_socket(self):
        if hasattr(self, "socket"): self.socket.close(0)
        self.socket = self.context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        self.socket.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
        self.socket.connect(f"tcp://{self.host}:{self.port}")

    def get_action(self, obs_dict):
        try:
            payload = msgpack.packb(obs_dict, default=encode_custom_classes, use_bin_type=True)
            self.socket.send(payload)
            resp_raw = self.socket.recv()
            return msgpack.unpackb(resp_raw, object_hook=decode_custom_classes, raw=False)
        except zmq.error.Again:
            print("Timeout waiting for server response. Reconnecting...")
            self._create_socket()
        except Exception as e:
            print(f"Policy client error: {e}. Reconnecting...")
            self._create_socket()
        return None

    def close(self):
        if hasattr(self, "socket"): self.socket.close(0)
        self.context.term()
        print("Disconnected from GR00T policy server.")


# --- PickAndPlaceGR00T 클래스 -> Joint 제어로 수정 ---
class PickAndPlaceGR00T_Joint(Node): # 클래스 이름
    def __init__(self):
        super().__init__('pick_and_place_gr00t_joint') # 노드 이름
        self.get_logger().info("GR00T Joint Control Node (Absolute Action) started")

        self.declare_parameter('instruction', "pick the red block and place it in the basket")
        self.declare_parameter('gr00t_host', "localhost")
        self.declare_parameter('gr00t_port', 5555)
        self.declare_parameter('control_hz', 3.0) #20

        self.LANGUAGE_INSTRUCTION = self.get_parameter('instruction').get_parameter_value().string_value
        host, port = self.get_parameter('gr00t_host').get_parameter_value().string_value, self.get_parameter('gr00t_port').get_parameter_value().integer_value
        self.control_hz = self.get_parameter('control_hz').get_parameter_value().double_value
        self.control_period = 1.0 / self.control_hz

        self.GRIPPER_JOINT_NAME = 'gripper_left_joint'
        self.GRIPPER_MIN, self.GRIPPER_MAX = -0.01, 0.0
        
        self.arm_joint_names_ordered = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']

        # 센서 데이터 저장 변수
        self.latest_wrist_image = None
        self.latest_front_image = None
        self.latest_joint_positions = None # 6-DOF np.array
        self.latest_gripper_qpos = None      # float

        self.action_buffer = []
        self.is_moving = False
        self.control_lock = threading.Lock()

        self.bridge = CvBridge()
        
        # 구독자
        self.wrist_image_sub = self.create_subscription(Image, '/rgb_wrist', self.wrist_image_callback, 10)
        self.front_image_sub = self.create_subscription(Image, '/rgb_front', self.front_image_callback, 10)
        self.joint_state_sub = self.create_subscription(JointState, '/joint_states', self.joint_state_callback, 10)

        # 발행자
        self.joint_trajectory_pub = self.create_publisher(JointTrajectory, '/joint_trajectory_controller/joint_trajectory', 10)
        self.gripper_pub = self.create_publisher(Float64MultiArray, '/position_controller/commands', 1)

        self.policy_client = Gr00tPolicyClient(host=host, port=port)
        
        # 초기 자세 이동 함수 (컨트롤러 전환 없음)
        self.move_arm_to_init_pose()

        self.timer = self.create_timer(self.control_period, self.control_loop)
        self.get_logger().info(f"Node initialized. Control loop @ {self.control_hz}Hz using Joint Trajectory Controller.")

    def move_arm_to_init_pose(self):
        """활성화된 joint_trajectory_controller에 초기 자세 명령 발행"""
        self.get_logger().info("Moving arm to initial pose (using joint_trajectory_controller)...")
        
        jt = JointTrajectory()
        jt.header.stamp = self.get_clock().now().to_msg()
        jt.joint_names = self.arm_joint_names_ordered
        point = JointTrajectoryPoint(
            positions=[0.00148, 0.06095, 1.164, -0.00033, 1.122, -0.00093],
            time_from_start=rclpy.duration.Duration(seconds=4).to_msg()
        )
        jt.points = [point]
        self.joint_trajectory_pub.publish(jt)
        
        self.get_logger().info("Waiting for initial pose movement (4.5s)...")
        time.sleep(4.5) # 이동 대기
        self.get_logger().info("Initial pose reached (assumed).")

    # --- Callbacks ---
    def wrist_image_callback(self, msg):
        self.latest_wrist_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")

    def front_image_callback(self, msg):
        self.latest_front_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")

    def joint_state_callback(self, msg: JointState):
        """관절 순서를 정렬하여 np.array로 저장하고, 그리퍼 위치 저장"""
        if self.latest_joint_positions is None:
             self.latest_joint_positions = np.zeros(len(self.arm_joint_names_ordered), dtype=np.float32)

        pos_dict = dict(zip(msg.name, msg.position))
        all_found = True
        
        for i, name in enumerate(self.arm_joint_names_ordered):
            if name in pos_dict:
                self.latest_joint_positions[i] = pos_dict[name]
            else:
                all_found = False
                
        if not all_found:
             missing = [n for n in self.arm_joint_names_ordered if n not in pos_dict]
             self.get_logger().warn(f"JointState missing joints: {missing}. State not fully updated.", throttle_duration_sec=5.0)
        
        if self.GRIPPER_JOINT_NAME in pos_dict:
            self.latest_gripper_qpos = pos_dict[self.GRIPPER_JOINT_NAME]
        elif self.latest_gripper_qpos is None:
            self.get_logger().warn(f"Could not find '{self.GRIPPER_JOINT_NAME}'. Using 0.0.", once=True)
            self.latest_gripper_qpos = 0.0

    def prepare_obs_dict(self):
        """관절 공간 데이터(state.single_arm, state.gripper)로 obs_dict 생성"""
        if self.latest_wrist_image is None or \
           self.latest_front_image is None or \
           self.latest_joint_positions is None or \
           self.latest_gripper_qpos is None:
            return None

        # 상태 벡터 생성 (데이터 수집 스크립트와 동일)
        single_arm_state = self.latest_joint_positions.reshape(1, 6).astype(np.float32)
        gripper_state = np.array([self.latest_gripper_qpos]).reshape(1, 1).astype(np.float32)

        # 이미지 처리
        wrist_img_resized = cv2.resize(cv2.cvtColor(self.latest_wrist_image, cv2.COLOR_BGR2RGB), (224, 224))
        front_img_resized = cv2.resize(cv2.cvtColor(self.latest_front_image, cv2.COLOR_BGR2RGB), (224, 224))
        wrist_img_obs = np.expand_dims(wrist_img_resized, axis=0).astype(np.uint8)
        front_img_obs = np.expand_dims(front_img_resized, axis=0).astype(np.uint8)

        return { "data": {
                    "video.wrist": wrist_img_obs,
                    "video.front": front_img_obs,
                    "state.single_arm": single_arm_state,
                    "state.gripper": gripper_state,
                    "annotation.human.task_description": [self.LANGUAGE_INSTRUCTION],
                }}

# ✨ --- execute_joint_action (그리퍼 임계값 적용) ---
    def execute_joint_action(self, arm_target, gripper_target):
        """모델이 예측한 *절대 목표 관절 각도*를 계산하고 실행"""
        
        # 1. 모델이 예측한 (1, 6) 또는 (6,) 형태의 배열을 (6,)로 맞춤
        next_joint_pos = arm_target.flatten()
        
        # 2. 모델이 예측한 그리퍼 값 (스칼라)
        predicted_gripper_pos = gripper_target.flatten()[0]
        print(f"Predicted gripper pos: {predicted_gripper_pos:.4f}")

        # ✨ --- 그리퍼 임계값(Threshold) 로직 시작 ---
        
        # 임계값 설정 (예: -0.005)
        # 이 값보다 작으면 'CLOSE', 크면 'OPEN'으로 간주합니다.
        # 데이터 수집 시 사용한 값(GRIPPER_MIN, GRIPPER_MAX)을 기반으로 조정하세요.
        GRIPPER_THRESHOLD = (self.GRIPPER_MIN + self.GRIPPER_MAX) / 2.0  # 예: (-0.01 + 0.0) / 2 = -0.005

        if predicted_gripper_pos < -0.0003:  #GRIPPER_THRESHOLD:
            # 예측값이 임계값보다 작으면, 확실하게 'CLOSE' 명령(-0.01)을 보냅니다.
            next_gripper_pos = self.GRIPPER_MIN 
            log_gripper_state = "CLOSE"
        else:
            # 예측값이 임계값보다 크거나 같으면, 확실하게 'OPEN' 명령(0.0)을 보냅니다.
            next_gripper_pos = self.GRIPPER_MAX
            log_gripper_state = "OPEN"
            
        # ✨ --- 그리퍼 임계값(Threshold) 로직 끝 ---

        # 3. JointTrajectory 메시지 생성 및 발행
        traj_msg = JointTrajectory()
        traj_msg.header.stamp = self.get_clock().now().to_msg()
        traj_msg.joint_names = self.arm_joint_names_ordered

        point = JointTrajectoryPoint()
        point.positions = next_joint_pos.tolist()
        point.time_from_start = rclpy.duration.Duration(seconds=self.control_period * 1.5).to_msg() 
        
        traj_msg.points = [point]
        self.joint_trajectory_pub.publish(traj_msg)

        # 4. 그리퍼 명령 발행 (임계값이 적용된 값 사용)
        self.gripper_pub.publish(Float64MultiArray(data=[float(next_gripper_pos)]))
        
        # 디버깅 로그 (그리퍼 상태 포함)
        self.get_logger().debug(f"Executing action. Gripper command: {log_gripper_state} ({next_gripper_pos:.4f})",
                                throttle_duration_sec=0.5) # 0.5초마다 로그 출력

        # 5. 낙관적 업데이트 제거 (이전과 동일)
        #    다음 루프에서는 실제 /joint_states 콜백이 
        #    self.latest_joint_positions 와 self.latest_gripper_qpos를 
        #    업데이트하기를 기다립니다. (오차 보정 효과)
        # self.latest_joint_positions = next_joint_pos  <- 제거
        # self.latest_gripper_qpos = next_gripper_pos  <- 제거

    # --- control_loop (변수명 수정) ---
    def control_loop(self):
        if len(self.action_buffer) == 0:
            with self.control_lock:
                if self.is_moving: return
                self.is_moving = True

            obs_dict = self.prepare_obs_dict()
            if obs_dict is None:
                self.get_logger().info("Waiting for observations (wrist, front, joint_states)...", throttle_duration_sec=2)
                with self.control_lock: self.is_moving = False
                return

            self.get_logger().info("Querying GR00T model for new action plan...")
            response = self.policy_client.get_action(obs_dict)

            # 모델 출력 키 (`action.single_arm`) 확인
            if response and isinstance(response, dict) and 'action.single_arm' in response:
                # ✨ 변수명을 target (목표값)으로 변경
                arm_actions = response['action.single_arm'] # (16, 6)
                gripper_actions = response.get('action.gripper', np.zeros_like(arm_actions[:, :1])) # (16, 1)

                self.action_buffer = list(zip(arm_actions, gripper_actions))
                self.get_logger().info(f"Received and buffered {len(self.action_buffer)} Joint steps.")
            else:
                self.get_logger().warn("Failed to get a valid action plan from the server.")

            with self.control_lock: self.is_moving = False

        if self.action_buffer:
            # ✨ 델타(delta)가 아닌 타겟(target)을 가져옴
            next_arm_target, next_gripper_target = self.action_buffer.pop(0)
            # ✨ 수정된 실행 함수 호출
            self.execute_joint_action(next_arm_target, next_gripper_target)

    # --- destroy_node (변경 없음) ---
    def destroy_node(self):
        self.get_logger().info("Shutting down node...")
        self.policy_client.close()
        super().destroy_node()

# --- main 함수 (클래스 이름 변경) ---
def main(args=None):
    rclpy.init(args=args)
    gr00t_node = PickAndPlaceGR00T_Joint() # ✨ 수정된 클래스 이름 사용
    try:
        rclpy.spin(gr00t_node)
    except KeyboardInterrupt:
        pass
    finally:
        gr00t_node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()