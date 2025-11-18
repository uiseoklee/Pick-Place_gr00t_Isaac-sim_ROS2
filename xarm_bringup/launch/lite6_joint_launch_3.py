# lite6_joint_launch_4.py
import os
from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import xacro
import launch
from launch.substitutions import LaunchConfiguration
from launch.conditions import IfCondition, UnlessCondition
from launch.actions import OpaqueFunction, DeclareLaunchArgument

def create_image_compression_nodes(topic_names):
    # ... (function remains the same) ...
    nodes = []
    for topic_name in topic_names:
        if not topic_name.startswith('/'):
            topic_name = '/' + topic_name
        node = Node(
            package='image_transport',
            executable='republish',
            name=f'republish_{topic_name.replace("/", "_")}',
            arguments=['raw', 'compressed'],
            remappings=[
                ('in', topic_name),
                ('out/compressed', topic_name + '/compressed'),
            ],
            output='screen',
        )
        nodes.append(node)
    return nodes


def launch_setup(context):
    robot_description_path = os.path.join(
        get_package_share_directory('xarm_bringup'), 'urdf', 'lite6.urdf.xacro')

    controllers = os.path.join(get_package_share_directory(
        'xarm_bringup'), 'resource', 'controllers.yaml')

    use_rviz = LaunchConfiguration('rviz', default=True)
    use_sim = LaunchConfiguration('sim', default=True)
    robot_ip = LaunchConfiguration('robot_ip', default='192.168.1.184')

    ros2_control_plugin = 'uf_robot_hardware/UFRobotSystemHardware' if use_sim.perform(context) == 'false' else 'topic_based_ros2_control/TopicBasedSystem'
    print('[SYSTEM INFO] Started controler: ', ros2_control_plugin)

    robot_description = xacro.process_file(robot_description_path, mappings={'robot_ip': robot_ip.perform(context), 'ros2_control_plugin': ros2_control_plugin}).toprettyxml(indent='  ')

    # ✨ Define controller_manager ONCE, NO remappings needed for current_pose now
    controller_manager = Node(
        package='controller_manager',
        executable='ros2_control_node',
        parameters=[
            {'robot_description': robot_description},
            controllers
        ],
        # No remappings needed here if using TF for pose
        output='screen'
    )

    # --- Controller Spawners ---
    # ✨ Activate ONLY joint_trajectory_controller
    joint_trajectory_controller_spawner = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['joint_trajectory_controller'], # Active
        output='screen'
    )

    # ✨ Keep cartesian_motion_controller INACTIVE (or remove spawner entirely if not needed)
    cartesian_motion_controller_spawner = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['cartesian_motion_controller', '--inactive'], # Keep inactive
        output='screen'
    )

    # --- Other Essential Nodes ---
    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        output="both",
        parameters=[ {'robot_description': robot_description} ]
    )

    joint_state_broadcaster_spawner = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['joint_state_broadcaster'],
        output='screen'
    )

    position_controller_spawner = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['position_controller'], # Gripper
        output='screen'
    )

    rviz = Node( package='rviz2', executable='rviz2', output='screen', condition=IfCondition(use_rviz) )

    # --- Hardware Specific Nodes ---
    wrist_cam_topic = '/rgb_wrist'
    front_cam_topic = '/rgb_front'
    realsense_camera = Node( package='realsense2_camera', executable='realsense2_camera_node', parameters=[{'serial_no': "021222071076"}], remappings=[('/camera/color/image_raw', wrist_cam_topic)], output='screen', condition=UnlessCondition(use_sim) )
    gripper_service = Node( package='xarm_api', executable='xarm_driver_node', output='screen', parameters=[ {'robot_ip': robot_ip}, {'services.set_mode': True}, {'services.set_state': True}, {'services.open_lite6_gripper': True}, {'services.close_lite6_gripper': True}, {'services.stop_lite6_gripper': True}, ], condition=UnlessCondition(use_sim) )
    image_compression_nodes = create_image_compression_nodes([wrist_cam_topic, front_cam_topic])
    foxglove_bridge = Node( package='foxglove_bridge', executable='foxglove_bridge', output='screen' )

    # --- Assemble Node List ---
    nodes_to_start = [
        controller_manager,
        robot_state_publisher,
        joint_state_broadcaster_spawner,
        joint_trajectory_controller_spawner, # Active
        cartesian_motion_controller_spawner, # Inactive
        position_controller_spawner,
        rviz,
        realsense_camera,
        gripper_service,
        foxglove_bridge,
    ]
    nodes_to_start.extend(image_compression_nodes)
    return nodes_to_start


def generate_launch_description():
    declared_arguments = []
    declared_arguments.append( DeclareLaunchArgument("rviz", default_value="false", description="Start RViz2") ) # Default rviz to false
    declared_arguments.append( DeclareLaunchArgument("sim", default_value="true", description="Use sim interface") )
    declared_arguments.append( DeclareLaunchArgument("robot_ip", default_value="192.168.1.184", description="Robot IP") )
    return launch.LaunchDescription(declared_arguments + [ OpaqueFunction(function=launch_setup) ])