#!/usr/bin/env python3
from copy import deepcopy
import threading

import rclpy
from rclpy.node import Node
from rclpy.action import ActionServer, ActionClient, GoalResponse, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor


from std_srvs.srv import Trigger

from sensor_msgs.msg import JointState
from geometry_msgs.msg import Pose, WrenchStamped, PointStamped, Quaternion, PoseStamped
from moveit_msgs.srv import GetCartesianPath, GetMotionPlan, GetPositionIK
from moveit_msgs.msg import (
    RobotState,
    DisplayTrajectory,
    MotionPlanRequest,
    Constraints,
    JointConstraint,
    PositionConstraint,
    OrientationConstraint,
    BoundingVolume,
    PositionIKRequest,
    PlanningScene,
    AttachedCollisionObject,
    CollisionObject


)
from noecker_interfaces.action import (
    RelativeCartesianMove,
    Position,
    ForceLinear,
    GetBottle,
    IkPose,
)
from moveit_msgs.action import ExecuteTrajectory
from builtin_interfaces.msg import Duration

import tf2_ros

from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from control_msgs.msg import JointTrajectoryControllerState
from control_msgs.action import FollowJointTrajectory
from shape_msgs.msg import SolidPrimitive


def duration_to_sec(d: Duration) -> float:
    return float(d.sec) + float(d.nanosec) * 1e-9


def sec_to_duration(t: float) -> Duration:
    d = Duration()
    if t < 0.0:
        t = 0.0
    d.sec = int(t)
    d.nanosec = int((t - d.sec) * 1e9)
    return d


def time_scale_trajectory(robot_traj, time_scale: float):
    if time_scale <= 0.0 or abs(time_scale - 1.0) < 1e-9:
        return robot_traj

    traj = deepcopy(robot_traj)
    jt = traj.joint_trajectory

    for p in jt.points:
        t = duration_to_sec(p.time_from_start)
        p.time_from_start = sec_to_duration(t * time_scale)

        if p.velocities:
            p.velocities = [v / time_scale for v in p.velocities]

        if p.accelerations:
            p.accelerations = [a / (time_scale * time_scale) for a in p.accelerations]

    return traj


class FR3ActionServer(Node):

    def __init__(self):
        super().__init__("fr3_action_server")

        self.group = "fr3_arm"
        self.base_frame = "fr3_link0"
        self.ee_link = "fr3_hand_tcp"

        self.cartesian_plan_service = "/compute_cartesian_path"
        self.joint_plan_service = "/plan_kinematic_path"
        self.exec_action = "/execute_trajectory"
        self.display_topic = "/display_planned_path"

        self.force_linear_ee_link = "fr3_link8"
        self.default_force_linear_delta_z = -0.25
        self.default_force_z_threshold = 8.0
        self.default_force_linear_time_scale = 6.0
        self._force_baseline_z = 0.0
        self._force_delta_z = 0.0

        self._latest_force_z = 0.0
        self._force_monitor_active = False
        self._force_stop_triggered = False
        self._force_goal_handle = None
        self._active_force_threshold = self.default_force_z_threshold

        self.wrench_topic = "/franka_robot_state_broadcaster/external_wrench_in_base_frame"
        self.jtc_topic = "/fr3_arm_controller/joint_trajectory"

        self.pose_topic_target_topic = "/detected_circle_center_franka"
        self.pose_topic_base_frame = "base"
        self.pose_topic_ee_link = "fr3_link8"

        self.ik_service = "/compute_ik"

        self._force_mode_relative = False
        self._trigger_force_z = 0.0
        self._trigger_force_delta_z = 0.0

        
        self._sim_joint_state = None          # type: JointState | None
        self._sim_pose_valid = False
        self._sim_pose_link = self.ee_link
        self._sim_pose = None                 # type: Pose | None    

        self._target_point = None
        self._target_point_time = None
        self._last_consumed_target_stamp_ns = None
        self.target_point_timeout_sec = 1.0
        self.wait_for_new_target_timeout_sec = 2.0

        self.cb_group = ReentrantCallbackGroup()

        self.create_subscription(
            PointStamped,
            self.pose_topic_target_topic,
            self._on_target_point,
            10,
            callback_group=self.cb_group,
        )

        self.ik_client = self.create_client(
            GetPositionIK,
            self.ik_service,
            callback_group=self.cb_group,
        )

        self.cart_client = self.create_client(
            GetCartesianPath,
            self.cartesian_plan_service,
            callback_group=self.cb_group,
        )

        self.joint_plan_client = self.create_client(
            GetMotionPlan,
            self.joint_plan_service,
            callback_group=self.cb_group,
        )

        self.exec_client = ActionClient(
            self,
            ExecuteTrajectory,
            self.exec_action,
            callback_group=self.cb_group,
        )

        self.display_pub = self.create_publisher(
            DisplayTrajectory,
            self.display_topic,
            1,
        )

        self._last_js = None
        self.create_subscription(
            JointState,
            "/joint_states",
            self._on_js,
            10,
            callback_group=self.cb_group,
        )

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(
            self.tf_buffer,
            self,
            spin_thread=False,
        )

        self.jtc_pub = self.create_publisher(
            JointTrajectory,
            self.jtc_topic,
            10,
        )

        self.fjt_client = ActionClient(
            self,
            FollowJointTrajectory,
            "/fr3_arm_controller/follow_joint_trajectory",
            callback_group=self.cb_group,
        )

        self.planning_scene_pub = self.create_publisher(
            PlanningScene,
            "/planning_scene",
            10,
        )

        self.attach_bottle_srv = self.create_service(
            Trigger,
            "~/attach_bottle",
            self.attach_bottle_cb,
            callback_group=self.cb_group,
        )

        self.detach_bottle_srv = self.create_service(
            Trigger,
            "~/detach_bottle",
            self.detach_bottle_cb,
            callback_group=self.cb_group,
        )

        self.attached_bottle_id = "carried_bottle"
        self.attached_bottle_link = "fr3_link8"

        self.attached_bottle_height = 0.23
        self.attached_bottle_radius = 0.033

        self.attached_bottle_touch_links = [
            "fr3_link8",
            "fr3_hand_tcp",
        ]

        self.attached_bottle_active = False

        self.create_subscription(
            WrenchStamped,
            self.wrench_topic,
            self._on_wrench,
            50,
            callback_group=self.cb_group,
        )

        self._ctrl_joint_names = None
        self._ctrl_actual_positions = None
        self.create_subscription(
            JointTrajectoryControllerState,
            "/fr3_arm_controller/state",
            self._on_ctrl_state,
            10,
            callback_group=self.cb_group,
        )

        self.arm_joints = [
            "fr3_joint1",
            "fr3_joint2",
            "fr3_joint3",
            "fr3_joint4",
            "fr3_joint5",
            "fr3_joint6",
            "fr3_joint7",
        ]

        self.home_positions = {
            "fr3_joint1": 0.21530959590189674,
            "fr3_joint2": 0.13124619574771473,
            "fr3_joint3": 2.8876022560938868,
            "fr3_joint4": -1.7842235579488626,
            "fr3_joint5": -0.08433383005887185,
            "fr3_joint6": 1.6778079741013878,
            "fr3_joint7": 0.7816554683320486,
        }

        self.target_positions = {
            "fr3_joint1": 1.0510227609439358,
            "fr3_joint2": -0.025221197078246528,
            "fr3_joint3": 2.8738139541283876,
            "fr3_joint4": -1.599105246546016,
            "fr3_joint5": -0.0025314235592611136,
            "fr3_joint6": 1.6242165464310248,
            "fr3_joint7": 2.3957310448456055,
        }

        self.target_positions_opposite = {
            "fr3_joint1": 0.05861541452090604,
            "fr3_joint2": 0.3798576717076443,
            "fr3_joint3": 2.4776037222396843,
            "fr3_joint4": -1.9452727148995128,
            "fr3_joint5": -0.2330705561481521,
            "fr3_joint6": 1.635255115093013,
            "fr3_joint7": 0.2581819620463452,
        }

        self.allowed_planning_time = 3.0
        self.num_planning_attempts = 5
        self.joint_tolerance = 0.001

        self._cartesian_action_server = ActionServer(
            self,
            RelativeCartesianMove,
            "fr3_cartesian_relative",
            execute_callback=self.execute_cartesian_callback,
            goal_callback=self.cartesian_goal_callback,
            cancel_callback=self.cancel_callback,
            callback_group=self.cb_group,
        )

        self._home_action_server = ActionServer(
            self,
            Position,
            "fr3_home",
            execute_callback=self.execute_home_callback,
            goal_callback=self.home_goal_callback,
            cancel_callback=self.cancel_callback,
            callback_group=self.cb_group,
        )

        self._force_linear_relative_action_server = ActionServer(
            self,
            ForceLinear,
            "fr3_force_linear_relative",
            execute_callback=self.execute_force_linear_relative_callback,
            goal_callback=self.force_linear_goal_callback,
            cancel_callback=self.cancel_callback,
            callback_group=self.cb_group,
        )

        self._target_position_action_server = ActionServer(
            self,
            Position,
            "fr3_target_position",
            execute_callback=self.execute_target_position_callback,
            goal_callback=self.target_position_goal_callback,
            cancel_callback=self.cancel_callback,
            callback_group=self.cb_group,
        )

        self._force_linear_action_server = ActionServer(
            self,
            ForceLinear,
            "fr3_force_linear",
            execute_callback=self.execute_force_linear_callback,
            goal_callback=self.force_linear_goal_callback,
            cancel_callback=self.cancel_callback,
            callback_group=self.cb_group,
        )

        self._pose_topic_action_server = ActionServer(
            self,
            GetBottle,
            "fr3_pose_topic_goal",
            execute_callback=self.execute_pose_topic_callback,
            goal_callback=self.pose_topic_goal_callback,
            cancel_callback=self.cancel_callback,
            callback_group=self.cb_group,
        )

        self._ik_pose_action_server = ActionServer(
            self,
            IkPose,
            "fr3_ik_pose_goal",
            execute_callback=self.execute_ik_pose_callback,
            goal_callback=self.ik_pose_goal_callback,
            cancel_callback=self.cancel_callback,
            callback_group=self.cb_group,
        )

        self._target_position_opposite_action_server = ActionServer(
            self,
            Position,
            "fr3_target_position_opposite",
            execute_callback=self.execute_target_position_opposite_callback,
            goal_callback=self.target_position_opposite_goal_callback,
            cancel_callback=self.cancel_callback,
            callback_group=self.cb_group,
        )

        self.get_logger().info(
            "Actions: /fr3_cartesian_relative, /fr3_home, "
            "/fr3_target_position, /fr3_target_position_opposite, "
            "/fr3_force_linear, /fr3_pose_topic_goal, "
            "/fr3_ik_pose_goal, /fr3_force_linear_relative"
        )

    def _on_js(self, msg: JointState):
        if msg.name and msg.position:
            self._last_js = msg
            if self._sim_joint_state is None:
                self._sim_joint_state = self.clone_joint_state(msg)

    def _on_target_point(self, msg: PointStamped):
        self._target_point = msg
        self._target_point_time = self.get_clock().now()

    def point_stamp_to_ns(self, msg: PointStamped) -> int:
        return int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)

    def get_latest_target_point_if_new(self):
        if self._target_point is None or self._target_point_time is None:
            return None

        age_sec = (
            self.get_clock().now() - self._target_point_time
        ).nanoseconds * 1e-9

        if age_sec > self.target_point_timeout_sec:
            return None

        stamp_ns = self.point_stamp_to_ns(self._target_point)

        if self._last_consumed_target_stamp_ns is not None:
            if stamp_ns <= self._last_consumed_target_stamp_ns:
                return None

        return self._target_point

    def wait_for_new_target_point(self, timeout_sec: float):
        deadline = self.get_clock().now().nanoseconds + int(timeout_sec * 1e9)

        while rclpy.ok() and self.get_clock().now().nanoseconds < deadline:
            point = self.get_latest_target_point_if_new()
            if point is not None:
                return point
            threading.Event().wait(0.05)

        return None

    def mark_target_point_consumed(self, msg: PointStamped):
        self._last_consumed_target_stamp_ns = self.point_stamp_to_ns(msg)

    def get_fresh_target_point(self):
        if self._target_point is None or self._target_point_time is None:
            return None

        age_sec = (
            self.get_clock().now() - self._target_point_time
        ).nanoseconds * 1e-9

        if age_sec > self.target_point_timeout_sec:
            self.get_logger().warn(
                f"Target point is stale: age={age_sec:.2f}s "
                f"(timeout={self.target_point_timeout_sec:.2f}s)"
            )
            return None

        return self._target_point

    def pose_topic_goal_callback(self, goal_request):
        self.get_logger().info(
            f"Received pose-topic goal: z={goal_request.z}, "
            f"pos_tol={goal_request.pos_tolerance}, "
            f"ori_tol={goal_request.ori_tolerance}, "
            f"time_scale={goal_request.time_scale}, "
            f"allowed_planning_time={goal_request.allowed_planning_time}, "
            f"num_planning_attempts={goal_request.num_planning_attempts}, "
            f"execute={goal_request.execute}"
        )
        return GoalResponse.ACCEPT


    def ik_pose_goal_callback(self, goal_request):
        self.get_logger().info(
            f"Received IK-pose goal: x={goal_request.x}, y={goal_request.y}, z={goal_request.z}, "
            f"allowed_planning_time={goal_request.allowed_planning_time}, "
            f"num_planning_attempts={goal_request.num_planning_attempts}, "
            f"time_scale={goal_request.time_scale}, "
            f"ik_timeout={goal_request.ik_timeout}, "
            f"joint_goal_tolerance={goal_request.joint_goal_tolerance}, "
            f"avoid_collisions={goal_request.avoid_collisions}, "
            f"execute={goal_request.execute}"
        )
        return GoalResponse.ACCEPT

    def publish_ik_pose_feedback(
        self,
        goal_handle,
        stage: str,
        progress: float,
        target_x: float = 0.0,
        target_y: float = 0.0,
        target_z: float = 0.0,
    ):
        feedback = IkPose.Feedback()
        feedback.stage = stage
        feedback.progress = progress
        feedback.target_x = float(target_x)
        feedback.target_y = float(target_y)
        feedback.target_z = float(target_z)
        goal_handle.publish_feedback(feedback)

    def build_joint_goal_constraints(self, joint_state: JointState, tol: float = 1e-3) -> Constraints:
        goal = Constraints()
        goal.name = "target_joint_goal"

        for name, pos in zip(joint_state.name, joint_state.position):
            if name not in self.arm_joints:
                continue
            jc = JointConstraint()
            jc.joint_name = name
            jc.position = float(pos)
            jc.tolerance_above = float(tol)
            jc.tolerance_below = float(tol)
            jc.weight = 1.0
            goal.joint_constraints.append(jc)

        return goal
    
    def publish_pose_topic_feedback(
        self,
        goal_handle,
        stage: str,
        progress: float,
        target_x: float = 0.0,
        target_y: float = 0.0,
        target_z: float = 0.0,
    ):
        feedback = GetBottle.Feedback()
        feedback.stage = stage
        feedback.progress = progress
        feedback.target_x = float(target_x)
        feedback.target_y = float(target_y)
        feedback.target_z = float(target_z)
        goal_handle.publish_feedback(feedback)

    def filtered_arm_joint_state(self, js: JointState) -> JointState:
        name_to_pos = dict(zip(js.name, js.position))
        out = JointState()
        out.name = list(self.arm_joints)
        out.position = [float(name_to_pos[j]) for j in self.arm_joints if j in name_to_pos]

        if len(out.position) != len(self.arm_joints):
            return js
        return out

    def _on_ctrl_state(self, msg: JointTrajectoryControllerState):
        if msg.joint_names and msg.actual.positions:
            self._ctrl_joint_names = list(msg.joint_names)
            self._ctrl_actual_positions = list(msg.actual.positions)

    def _on_wrench(self, msg: WrenchStamped):
        self._latest_force_z = float(msg.wrench.force.z)
        self._force_delta_z = self._latest_force_z - self._force_baseline_z

        if not self._force_monitor_active or self._force_stop_triggered:
            return

        if self._force_mode_relative:
            current_value = self._force_delta_z
        else:
            current_value = self._latest_force_z

        if abs(current_value) > self._active_force_threshold:
            self._force_stop_triggered = True
            self._trigger_force_z = self._latest_force_z
            self._trigger_force_delta_z = self._force_delta_z

            if self._force_mode_relative:
                self.get_logger().warn(
                    f"Relative force stop triggered: "
                    f"Fz={self._latest_force_z:.3f} N, "
                    f"baseline={self._force_baseline_z:.3f} N, "
                    f"delta={self._force_delta_z:.3f} N, "
                    f"threshold={self._active_force_threshold:.3f} N"
                )
            else:
                self.get_logger().warn(
                    f"Absolute force stop triggered: "
                    f"Fz={self._latest_force_z:.3f} N, "
                    f"threshold={self._active_force_threshold:.3f} N"
                )

            self.stop_force_motion()

    def publish_force_linear_feedback(self, goal_handle, stage: str, progress: float):
        feedback = ForceLinear.Feedback()
        feedback.stage = stage
        feedback.progress = progress
        feedback.measured_force_z = float(self._force_delta_z)
        goal_handle.publish_feedback(feedback)

    def force_linear_goal_callback(self, goal_request):
        self.get_logger().info(
            f"Received force-linear goal: delta_z={goal_request.delta_z}, "
            f"time_scale={goal_request.time_scale}, "
            f"force_z_threshold={goal_request.force_z_threshold}, "
            f"execute={goal_request.execute}"
        )
        return GoalResponse.ACCEPT

    def measure_force_baseline(self, num_samples: int = 20, sample_dt: float = 0.02):
        values = []

        for _ in range(num_samples):
            values.append(float(self._latest_force_z))
            threading.Event().wait(sample_dt)

        if not values:
            return 0.0

        baseline = sum(values) / len(values)
        self.get_logger().info(
            f"Measured force baseline: {baseline:.3f} N from {len(values)} samples"
        )
        return baseline

    def override_controller_hold(self):
        if not self._ctrl_joint_names or not self._ctrl_actual_positions:
            self.get_logger().warn("No controller state available; cannot publish HOLD.")
            return

        msg = JointTrajectory()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.joint_names = self._ctrl_joint_names

        pt = JointTrajectoryPoint()
        pt.positions = self._ctrl_actual_positions
        pt.velocities = [0.0] * len(pt.positions)
        pt.time_from_start = Duration(sec=0, nanosec=200_000_000)

        msg.points = [pt]
        self.jtc_pub.publish(msg)
        self.get_logger().warn(f"Published HOLD to {self.jtc_topic}")

    def preempt_with_follow_joint_hold(self):
        if not self._ctrl_joint_names or not self._ctrl_actual_positions:
            self.get_logger().warn("No controller state available; cannot send HOLD goal.")
            return

        if not self.fjt_client.wait_for_server(timeout_sec=0.5):
            self.get_logger().warn(
                "/fr3_arm_controller/follow_joint_trajectory not available."
            )
            return

        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = self._ctrl_joint_names

        pt = JointTrajectoryPoint()
        pt.positions = self._ctrl_actual_positions
        pt.velocities = [0.0] * len(pt.positions)
        pt.time_from_start = Duration(sec=0, nanosec=200_000_000)

        goal.trajectory.points = [pt]
        self.fjt_client.send_goal_async(goal)
        self.get_logger().warn("Sent FollowJointTrajectory HOLD goal.")

    def stop_force_motion(self):
        if self._force_goal_handle is not None:
            try:
                self._force_goal_handle.cancel_goal_async()
            except Exception as e:
                self.get_logger().error(f"Cancel /execute_trajectory failed: {e}")

        self.override_controller_hold()
        self.preempt_with_follow_joint_hold()

    def cartesian_goal_callback(self, goal_request):
        self.get_logger().info(
            f"Received cartesian goal: x={goal_request.x_mm} y={goal_request.y_mm} "
            f"z={goal_request.z_mm} mm, time_scale={goal_request.time_scale}, "
            f"execute={goal_request.execute}"
        )
        return GoalResponse.ACCEPT

    def home_goal_callback(self, goal_request):
        self.get_logger().info(
            f"Received home goal: execute={goal_request.execute}, "
            f"time_scale={goal_request.time_scale}"
        )
        return GoalResponse.ACCEPT

    def target_position_goal_callback(self, goal_request):
        self.get_logger().info(
            f"Received target-position goal: execute={goal_request.execute}, "
            f"time_scale={goal_request.time_scale}"
        )
        return GoalResponse.ACCEPT

    def target_position_opposite_goal_callback(self, goal_request):
        self.get_logger().info(
            f"Received target-position-opposite goal: execute={goal_request.execute}, "
            f"time_scale={goal_request.time_scale}"
        )
        return GoalResponse.ACCEPT    

    def cancel_callback(self, goal_handle):
        self.get_logger().info("Received cancel request")
        return CancelResponse.ACCEPT

    def publish_cartesian_feedback(self, goal_handle, stage: str, progress: float):
        feedback = RelativeCartesianMove.Feedback()
        feedback.stage = stage
        feedback.progress = progress
        goal_handle.publish_feedback(feedback)

    def publish_position_feedback(self, goal_handle, stage: str, progress: float):
        feedback = Position.Feedback()
        feedback.stage = stage
        feedback.progress = progress
        goal_handle.publish_feedback(feedback)

    def wait_future(self, future, timeout_sec=None):
        done = threading.Event()

        def _done(_):
            done.set()

        future.add_done_callback(_done)
        finished = done.wait(timeout=timeout_sec)
        if not finished:
            return None

        try:
            return future.result()
        except Exception as e:
            self.get_logger().error(f"Future failed: {e}")
            return None

    def publish_planning_scene_diff(self, collision_objects=None, attached_collision_objects=None):
        msg = PlanningScene()
        msg.is_diff = True

        if collision_objects is not None:
            msg.world.collision_objects = collision_objects

        if attached_collision_objects is not None:
            msg.robot_state.attached_collision_objects = attached_collision_objects
            msg.robot_state.is_diff = True

        self.planning_scene_pub.publish(msg)

    def remove_world_collision_object(self, object_id: str):
        co = CollisionObject()
        co.header.frame_id = self.base_frame
        co.id = object_id
        co.operation = CollisionObject.REMOVE

        self.publish_planning_scene_diff(collision_objects=[co])
        self.get_logger().info(
            f"Requested REMOVE for world collision object '{object_id}'"
        )

    def build_attached_bottle_msg(self):
        aco = AttachedCollisionObject()
        aco.link_name = self.attached_bottle_link
        aco.touch_links = list(self.attached_bottle_touch_links)

        aco.object = CollisionObject()
        aco.object.header.frame_id = self.attached_bottle_link
        aco.object.id = self.attached_bottle_id
        aco.object.operation = CollisionObject.ADD

        primitive = SolidPrimitive()
        primitive.type = SolidPrimitive.CYLINDER
        primitive.dimensions = [
            float(self.attached_bottle_height),   # height
            float(self.attached_bottle_radius),   # radius
        ]

        pose = Pose()

        pose.position.x = 0.0
        pose.position.y = 0.0
        pose.position.z = 0.12

        pose.orientation.x = 0.0
        pose.orientation.y = 0.0
        pose.orientation.z = 0.0
        pose.orientation.w = 1.0

        aco.object.primitives.append(primitive)
        aco.object.primitive_poses.append(pose)

        return aco

    def attach_bottle_to_gripper(self):
        self.remove_world_collision_object(self.attached_bottle_id)

        aco = self.build_attached_bottle_msg()
        self.publish_planning_scene_diff(attached_collision_objects=[aco])
        self.attached_bottle_active = True
        self.get_logger().info(
            f"Attached bottle '{self.attached_bottle_id}' to link '{self.attached_bottle_link}'"
        )

    def detach_bottle_from_gripper(self):
        aco = AttachedCollisionObject()
        aco.link_name = self.attached_bottle_link
        aco.object = CollisionObject()
        aco.object.id = self.attached_bottle_id
        aco.object.operation = CollisionObject.REMOVE

        self.publish_planning_scene_diff(attached_collision_objects=[aco])

        self.remove_world_collision_object(self.attached_bottle_id)

        self.attached_bottle_active = False
        self.get_logger().info(
            f"Detached bottle '{self.attached_bottle_id}' from link '{self.attached_bottle_link}' "
            f"and removed it from world collision objects"
        )
        
    def attach_bottle_cb(self, request, response):
        del request
        try:
            self.attach_bottle_to_gripper()
            response.success = True
            response.message = "Bottle attached to gripper planning scene."
        except Exception as e:
            response.success = False
            response.message = f"Attach failed: {e}"
        return response

    def detach_bottle_cb(self, request, response):
        del request
        try:
            self.detach_bottle_from_gripper()
            response.success = True
            response.message = "Bottle detached from gripper planning scene."
        except Exception as e:
            response.success = False
            response.message = f"Detach failed: {e}"
        return response

    def clone_joint_state(self, js: JointState) -> JointState:
        out = JointState()
        out.header = js.header
        out.name = list(js.name)
        out.position = list(js.position)
        out.velocity = list(js.velocity)
        out.effort = list(js.effort)
        return out

    def make_robot_state_from_joint_state(self, js: JointState) -> RobotState:
        rs = RobotState()
        rs.joint_state = self.clone_joint_state(js)
        return rs

    def get_effective_joint_state(self, do_execute: bool) -> JointState | None:
        """
        execute=True  -> echter aktueller Zustand
        execute=False -> simulierter Zustand, falls vorhanden, sonst echter Zustand
        """
        if do_execute:
            return self._last_js

        if self._sim_joint_state is not None:
            return self.clone_joint_state(self._sim_joint_state)

        return self._last_js

    def update_sim_joint_state_from_trajectory(self, traj) -> bool:
        """
        Übernimmt den letzten Punkt einer geplanten Trajektorie in den internen Simulationszustand.
        """
        jt = traj.joint_trajectory
        if not jt.points:
            return False

        last = jt.points[-1]

        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.name = list(jt.joint_names)
        js.position = list(last.positions)

        if last.velocities:
            js.velocity = list(last.velocities)
        if last.effort:
            js.effort = list(last.effort)

        self._sim_joint_state = js
        return True

    def set_sim_pose(self, pose: Pose, link_name: str):
        self._sim_pose = deepcopy(pose)
        self._sim_pose_link = link_name
        self._sim_pose_valid = True

    def invalidate_sim_pose(self):
        self._sim_pose = None
        self._sim_pose_valid = False

    def get_current_pose_for_link(self, link_name: str, do_execute: bool) -> Pose | None:
        """
        execute=True  -> TF
        execute=False -> simulierte Pose, falls passend vorhanden; sonst TF-Fallback
        """
        if not do_execute and self._sim_pose_valid and self._sim_pose is not None:
            if self._sim_pose_link == link_name:
                return deepcopy(self._sim_pose)

        try:
            tf = self.tf_buffer.lookup_transform(
                self.base_frame,
                link_name,
                rclpy.time.Time()
            )
        except Exception as e:
            self.get_logger().error(
                f"TF lookup failed ({self.base_frame} -> {link_name}): {e}"
            )
            return None

        pose = Pose()
        pose.position.x = tf.transform.translation.x
        pose.position.y = tf.transform.translation.y
        pose.position.z = tf.transform.translation.z
        pose.orientation = tf.transform.rotation
        return pose

    def maybe_commit_simulation_after_plan(
        self,
        do_execute: bool,
        traj,
        pose: Pose | None = None,
        pose_link: str | None = None,
    ):
        """
        Wird nach erfolgreicher Planung benutzt.
        Nur bei execute=False wird der Simulationszustand fortgeschrieben.
        """
        if do_execute:
            return

        self.update_sim_joint_state_from_trajectory(traj)

        if pose is not None and pose_link is not None:
            self.set_sim_pose(pose, pose_link)

    def maybe_commit_simulation_after_execution(
        self,
        do_execute: bool,
        traj,
        pose: Pose | None = None,
        pose_link: str | None = None,
    ):
        """
        Optional auch nach echter Ausführung mitziehen.
        Schadet nicht, falls du später zwischen Moden wechselst.
        """
        self.update_sim_joint_state_from_trajectory(traj)

        if pose is not None and pose_link is not None:
            self.set_sim_pose(pose, pose_link)


    def execute_force_linear_relative_callback(self, goal_handle):
        result = ForceLinear.Result()

        delta_z = goal_handle.request.delta_z
        time_scale = goal_handle.request.time_scale
        force_z_threshold = goal_handle.request.force_z_threshold
        do_execute = goal_handle.request.execute

        effective_js = self.get_effective_joint_state(do_execute)

        self._force_monitor_active = False
        self._force_stop_triggered = False
        self._force_goal_handle = None
        self._active_force_threshold = force_z_threshold

        self._force_mode_relative = True
        self._force_baseline_z = 0.0
        self._force_delta_z = 0.0
        self._trigger_force_z = 0.0
        self._trigger_force_delta_z = 0.0

        if abs(delta_z) < 1e-9:
            delta_z = self.default_force_linear_delta_z
        if time_scale <= 0.0:
            time_scale = self.default_force_linear_time_scale
        if force_z_threshold <= 0.0:
            force_z_threshold = 2.0

        self._active_force_threshold = force_z_threshold

        self.get_logger().info("DEBUG(force_linear_relative): execute_callback entered")
        self.publish_force_linear_feedback(goal_handle, "waiting_for_state", 0.05)

        if effective_js is None:
            result.success = False
            result.message = "No joint state received yet"
            result.planned_fraction = 0.0
            result.measured_force_z = 0.0
            result.stop_triggered = False
            result.execution_status = -1
            goal_handle.abort()
            return result

        if not self.cart_client.wait_for_service(timeout_sec=2.0):
            result.success = False
            result.message = f"{self.cartesian_plan_service} not available"
            result.planned_fraction = 0.0
            result.measured_force_z = 0.0
            result.stop_triggered = False
            result.execution_status = -1
            goal_handle.abort()
            return result

        current = self.get_current_pose_for_link(self.force_linear_ee_link, do_execute)
        if current is None:
            result.success = False
            result.message = "Could not determine current relative force-linear start pose"
            result.planned_fraction = 0.0
            result.measured_force_z = 0.0
            result.stop_triggered = False
            result.execution_status = -1
            goal_handle.abort()
            return result

        target = Pose()
        target.position.x = current.position.x
        target.position.y = current.position.y
        target.position.z = current.position.z + delta_z
        target.orientation = current.orientation

        req = GetCartesianPath.Request()
        req.group_name = self.group
        req.header.frame_id = self.base_frame
        req.link_name = self.force_linear_ee_link

        start_state = self.make_robot_state_from_joint_state(effective_js)
        req.start_state = start_state

        req.waypoints = [current, target]
        req.max_step = 0.005
        req.jump_threshold = 2.0
        req.avoid_collisions = True

        self.publish_force_linear_feedback(goal_handle, "planning", 0.2)

        plan_future = self.cart_client.call_async(req)
        plan_result = self.wait_future(plan_future, timeout_sec=10.0)

        if plan_result is None:
            result.success = False
            result.message = "Planning service timed out or returned None"
            result.planned_fraction = 0.0
            result.measured_force_z = 0.0
            result.stop_triggered = False
            result.execution_status = -1
            goal_handle.abort()
            return result

        num_points = len(plan_result.solution.joint_trajectory.points)
        if num_points == 0:
            result.success = False
            result.message = (
                f"No trajectory points returned, fraction={plan_result.fraction:.3f}"
            )
            result.planned_fraction = plan_result.fraction
            result.measured_force_z = 0.0
            result.stop_triggered = False
            result.execution_status = -1
            goal_handle.abort()
            return result

        min_fraction = 0.99 if do_execute else 0.90
        if plan_result.fraction < min_fraction:
            result.success = False
            result.message = (
                f"Cartesian path fraction too low: {plan_result.fraction:.3f}"
            )
            result.planned_fraction = plan_result.fraction
            result.measured_force_z = 0.0
            result.stop_triggered = False
            result.execution_status = -1
            goal_handle.abort()
            return result

        traj = time_scale_trajectory(plan_result.solution, time_scale)

        disp = DisplayTrajectory()
        disp.trajectory = [traj]
        self.display_pub.publish(disp)

        result.planned_fraction = plan_result.fraction

        if not do_execute:
            result.success = True
            result.message = "Relative force-linear trajectory planned but not executed"
            result.measured_force_z = 0.0
            result.stop_triggered = False
            result.execution_status = 0
            self.publish_force_linear_feedback(goal_handle, "planned_only", 0.8)

            self.maybe_commit_simulation_after_plan(
                do_execute=do_execute,
                traj=traj,
                pose=target,
                pose_link=self.force_linear_ee_link,
            )

            goal_handle.succeed()
            return result

        if not self.exec_client.wait_for_server(timeout_sec=2.0):
            result.success = False
            result.message = f"{self.exec_action} not available"
            result.measured_force_z = 0.0
            result.stop_triggered = False
            result.execution_status = -1
            goal_handle.abort()
            return result

        self.publish_force_linear_feedback(goal_handle, "baseline_init", 0.85)

        self._force_baseline_z = self.measure_force_baseline(num_samples=20, sample_dt=0.02)
        self._force_delta_z = 0.0

        self.get_logger().info(
            f"Relative force mode active: baseline={self._force_baseline_z:.3f} N, "
            f"threshold={self._active_force_threshold:.3f} N"
        )

        self._force_monitor_active = True
        self._force_stop_triggered = False

        self.publish_force_linear_feedback(goal_handle, "executing", 0.9)

        exec_goal = ExecuteTrajectory.Goal()
        exec_goal.trajectory = traj

        send_goal_future = self.exec_client.send_goal_async(exec_goal)
        exec_goal_handle = self.wait_future(send_goal_future, timeout_sec=5.0)

        if exec_goal_handle is None:
            self._force_monitor_active = False
            result.success = False
            result.message = "Execution goal response timed out"
            result.measured_force_z = float(self._force_delta_z)
            result.stop_triggered = False
            result.execution_status = -1
            goal_handle.abort()
            return result

        if not exec_goal_handle.accepted:
            self._force_monitor_active = False
            result.success = False
            result.message = "Execution goal rejected"
            result.measured_force_z = float(self._force_delta_z)
            result.stop_triggered = False
            result.execution_status = -1
            goal_handle.abort()
            return result

        self._force_goal_handle = exec_goal_handle

        get_result_future = exec_goal_handle.get_result_async()
        exec_result = self.wait_future(get_result_future, timeout_sec=120.0)

        self._force_monitor_active = False

        if exec_result is None:
            result.success = False
            result.message = "Execution timed out"
            result.measured_force_z = float(self._force_delta_z)
            result.stop_triggered = self._force_stop_triggered
            result.execution_status = -1
            goal_handle.abort()
            return result

        self.maybe_commit_simulation_after_execution(
            do_execute=do_execute,
            traj=traj,
            pose=target,
            pose_link=self.force_linear_ee_link,
        )

        if self._force_stop_triggered:
            result.success = True
            result.message = (
                f"Relative contact detected as expected. "
                f"Trigger delta Fz={self._trigger_force_delta_z:.3f} N "
                f"(baseline={self._force_baseline_z:.3f} N, trigger current={self._trigger_force_z:.3f} N)"
            )
            result.measured_force_z = float(self._trigger_force_delta_z)
            result.stop_triggered = True
            result.execution_status = exec_result.status
            goal_handle.succeed()
            return result

        result.success = True
        result.message = "Relative force-linear planning and execution finished"
        result.measured_force_z = float(self._force_delta_z)
        result.stop_triggered = False
        result.execution_status = exec_result.status

        self.publish_force_linear_feedback(goal_handle, "done", 1.0)
        goal_handle.succeed()
        return result


    def execute_ik_pose_callback(self, goal_handle):
        result = IkPose.Result()

        target_x = float(goal_handle.request.x)
        target_y = float(goal_handle.request.y)
        target_z = float(goal_handle.request.z)
        allowed_planning_time = float(goal_handle.request.allowed_planning_time)
        num_planning_attempts = int(goal_handle.request.num_planning_attempts)
        time_scale = float(goal_handle.request.time_scale)
        ik_timeout = float(goal_handle.request.ik_timeout)
        joint_goal_tolerance = float(goal_handle.request.joint_goal_tolerance)
        avoid_collisions = bool(goal_handle.request.avoid_collisions)
        do_execute = bool(goal_handle.request.execute)

        effective_js = self.get_effective_joint_state(do_execute)

        if allowed_planning_time <= 0.0:
            allowed_planning_time = 20.0
        if num_planning_attempts <= 0:
            num_planning_attempts = 50
        if time_scale <= 0.0:
            time_scale = 3.0
        if ik_timeout <= 0.0:
            ik_timeout = 0.5
        if joint_goal_tolerance <= 0.0:
            joint_goal_tolerance = 0.001

        self.publish_ik_pose_feedback(
            goal_handle, "waiting_for_state", 0.05, target_x, target_y, target_z
        )

        if effective_js is None:
            result.success = False
            result.message = "No joint state received yet"
            result.ik_error_code = -1
            result.planning_error_code = -1
            result.execution_status = -1
            result.target_x = target_x
            result.target_y = target_y
            result.target_z = target_z
            goal_handle.abort()
            return result

        if not self.ik_client.wait_for_service(timeout_sec=2.0):
            result.success = False
            result.message = f"{self.ik_service} not available"
            result.ik_error_code = -1
            result.planning_error_code = -1
            result.execution_status = -1
            result.target_x = target_x
            result.target_y = target_y
            result.target_z = target_z
            goal_handle.abort()
            return result

        if not self.joint_plan_client.wait_for_service(timeout_sec=2.0):
            result.success = False
            result.message = f"{self.joint_plan_service} not available"
            result.ik_error_code = -1
            result.planning_error_code = -1
            result.execution_status = -1
            result.target_x = target_x
            result.target_y = target_y
            result.target_z = target_z
            goal_handle.abort()
            return result

        fixed_orientation = Quaternion()
        fixed_orientation.x = 0.4
        fixed_orientation.y = 0.917
        fixed_orientation.z = 0.0
        fixed_orientation.w = 0.0

        target_pose = Pose()
        target_pose.position.x = target_x
        target_pose.position.y = target_y
        target_pose.position.z = target_z
        target_pose.orientation = fixed_orientation

        start_joint_state = self.filtered_arm_joint_state(effective_js)

        if len(start_joint_state.name) != len(self.arm_joints) or len(start_joint_state.position) != len(self.arm_joints):
            result.success = False
            result.message = "Current joint state is incomplete for arm"
            result.ik_error_code = -1
            result.planning_error_code = -1
            result.execution_status = -1
            result.target_x = target_x
            result.target_y = target_y
            result.target_z = target_z
            goal_handle.abort()
            return result

        self.publish_ik_pose_feedback(
            goal_handle, "solving_ik_multi_seed", 0.2, target_x, target_y, target_z
        )

        def clone_arm_joint_state(js: JointState) -> JointState:
            out = JointState()
            out.header = js.header
            out.name = list(js.name)
            out.position = list(js.position)
            out.velocity = list(js.velocity) if js.velocity else []
            out.effort = list(js.effort) if js.effort else []
            return out

        def build_seeded_joint_state(base_js: JointState, offsets: dict) -> JointState:
            seeded = clone_arm_joint_state(base_js)
            name_to_idx = {name: i for i, name in enumerate(seeded.name)}
            for joint_name, delta in offsets.items():
                if joint_name in name_to_idx:
                    idx = name_to_idx[joint_name]
                    seeded.position[idx] = float(seeded.position[idx] + delta)
            return seeded

        def score_joint_distance(candidate_js: JointState, reference_js: JointState) -> float:
            ref_map = {n: p for n, p in zip(reference_js.name, reference_js.position)}
            cand_map = {n: p for n, p in zip(candidate_js.name, candidate_js.position)}

            total = 0.0
            for j in self.arm_joints:
                if j not in ref_map or j not in cand_map:
                    return float("inf")

                d = float(cand_map[j] - ref_map[j])

                if j in ("fr3_joint4", "fr3_joint5", "fr3_joint6", "fr3_joint7"):
                    w = 1.5
                else:
                    w = 1.0

                total += w * d * d

            return total

        def rounded_signature(js: JointState, digits: int = 4):
            m = {n: p for n, p in zip(js.name, js.position)}
            return tuple(round(float(m[j]), digits) for j in self.arm_joints if j in m)

        # Mehrere Seed-Konfigurationen erzeugen.
        seed_offset_list = [
            {},
            {"fr3_joint7": +0.8},
            {"fr3_joint7": -0.8},
            {"fr3_joint6": +0.8},
            {"fr3_joint6": -0.8},
            {"fr3_joint4": +0.6},
            {"fr3_joint4": -0.6},
            {"fr3_joint4": +0.6, "fr3_joint6": +0.8},
            {"fr3_joint4": -0.6, "fr3_joint6": -0.8},
            {"fr3_joint6": +0.8, "fr3_joint7": +0.8},
            {"fr3_joint6": -0.8, "fr3_joint7": -0.8},
            {"fr3_joint4": +0.6, "fr3_joint7": -0.8},
            {"fr3_joint4": -0.6, "fr3_joint7": +0.8},
        ]

        ik_candidates = []
        seen_signatures = set()
        last_ik_error_code = -1

        for idx, offsets in enumerate(seed_offset_list):
            seeded_js = build_seeded_joint_state(start_joint_state, offsets)

            seed_robot_state = RobotState()
            seed_robot_state.joint_state = seeded_js

            ik_req = PositionIKRequest()
            ik_req.group_name = self.group
            ik_req.robot_state = seed_robot_state
            ik_req.avoid_collisions = avoid_collisions
            ik_req.ik_link_name = self.ee_link
            ik_req.pose_stamped = PoseStamped()
            ik_req.pose_stamped.header.frame_id = self.base_frame
            ik_req.pose_stamped.pose = target_pose
            ik_req.timeout = sec_to_duration(ik_timeout)

            req_ik = GetPositionIK.Request()
            req_ik.ik_request = ik_req

            ik_future = self.ik_client.call_async(req_ik)
            ik_result = self.wait_future(ik_future, timeout_sec=max(5.0, ik_timeout + 1.0))

            if ik_result is None:
                self.get_logger().warn(
                    f"[ik_pose_goal] IK attempt {idx + 1}/{len(seed_offset_list)} returned None or timed out."
                )
                continue

            last_ik_error_code = int(ik_result.error_code.val)
            if last_ik_error_code != 1:
                self.get_logger().info(
                    f"[ik_pose_goal] IK attempt {idx + 1}/{len(seed_offset_list)} failed with error_code={last_ik_error_code}"
                )
                continue

            candidate_js = self.filtered_arm_joint_state(ik_result.solution.joint_state)
            if len(candidate_js.name) != len(self.arm_joints) or len(candidate_js.position) != len(self.arm_joints):
                self.get_logger().warn(
                    f"[ik_pose_goal] IK attempt {idx + 1}/{len(seed_offset_list)} returned incomplete arm joint state."
                )
                continue

            sig = rounded_signature(candidate_js)
            if sig in seen_signatures:
                self.get_logger().info(
                    f"[ik_pose_goal] IK attempt {idx + 1}/{len(seed_offset_list)} produced duplicate solution."
                )
                continue

            seen_signatures.add(sig)
            score = score_joint_distance(candidate_js, start_joint_state)
            ik_candidates.append((score, candidate_js, offsets))

        if not ik_candidates:
            result.success = False
            result.message = (
                f"No valid IK solution found from {len(seed_offset_list)} seeds "
                f"(last_ik_error_code={last_ik_error_code})"
            )
            result.ik_error_code = last_ik_error_code
            result.planning_error_code = -1
            result.execution_status = -1
            result.target_x = target_x
            result.target_y = target_y
            result.target_z = target_z
            goal_handle.abort()
            return result

        ik_candidates.sort(key=lambda item: item[0])
        best_score, best_ik_joint_state, best_offsets = ik_candidates[0]

        self.get_logger().info(
            f"[ik_pose_goal] Selected IK solution from {len(ik_candidates)} unique candidates, "
            f"best_score={best_score:.6f}, seed_offsets={best_offsets}"
        )

        goal_constraints = self.build_joint_goal_constraints(
            best_ik_joint_state,
            tol=joint_goal_tolerance,
        )

        motion_req = MotionPlanRequest()
        motion_req.group_name = self.group
        motion_req.allowed_planning_time = allowed_planning_time
        motion_req.num_planning_attempts = num_planning_attempts
        motion_req.start_state = RobotState()
        motion_req.start_state.joint_state = start_joint_state
        motion_req.goal_constraints = [goal_constraints]

        req_plan = GetMotionPlan.Request()
        req_plan.motion_plan_request = motion_req

        self.publish_ik_pose_feedback(
            goal_handle, "planning", 0.5, target_x, target_y, target_z
        )

        plan_future = self.joint_plan_client.call_async(req_plan)
        plan_result = self.wait_future(
            plan_future,
            timeout_sec=max(10.0, allowed_planning_time + 2.0),
        )

        if plan_result is None:
            result.success = False
            result.message = "Planning service timed out or returned None"
            result.ik_error_code = 1
            result.planning_error_code = -1
            result.execution_status = -1
            result.target_x = target_x
            result.target_y = target_y
            result.target_z = target_z
            goal_handle.abort()
            return result

        planning_error_code = int(plan_result.motion_plan_response.error_code.val)
        if planning_error_code != 1:
            result.success = False
            result.message = f"Planning failed with error_code={planning_error_code}"
            result.ik_error_code = 1
            result.planning_error_code = planning_error_code
            result.execution_status = -1
            result.target_x = target_x
            result.target_y = target_y
            result.target_z = target_z
            goal_handle.abort()
            return result

        traj = plan_result.motion_plan_response.trajectory
        if not traj.joint_trajectory.points:
            result.success = False
            result.message = "Planning returned empty trajectory"
            result.ik_error_code = 1
            result.planning_error_code = planning_error_code
            result.execution_status = -1
            result.target_x = target_x
            result.target_y = target_y
            result.target_z = target_z
            goal_handle.abort()
            return result

        traj = time_scale_trajectory(traj, time_scale)

        disp = DisplayTrajectory()
        disp.trajectory_start = motion_req.start_state
        disp.trajectory = [traj]
        self.display_pub.publish(disp)

        if not do_execute:
            self.publish_ik_pose_feedback(
                goal_handle, "planned_only", 0.8, target_x, target_y, target_z
            )
            result.success = True
            result.message = (
                f"IK-pose trajectory planned but not executed "
                f"(selected from {len(ik_candidates)} IK candidates)"
            )
            result.ik_error_code = 1
            result.planning_error_code = planning_error_code
            result.execution_status = 0
            result.target_x = target_x
            result.target_y = target_y
            result.target_z = target_z

            self.maybe_commit_simulation_after_plan(
                do_execute=do_execute,
                traj=traj,
                pose=target_pose,
                pose_link=self.ee_link,
            )

            goal_handle.succeed()
            return result

        if not self.exec_client.wait_for_server(timeout_sec=2.0):
            result.success = False
            result.message = f"{self.exec_action} not available"
            result.ik_error_code = 1
            result.planning_error_code = planning_error_code
            result.execution_status = -1
            result.target_x = target_x
            result.target_y = target_y
            result.target_z = target_z
            goal_handle.abort()
            return result

        self.publish_ik_pose_feedback(
            goal_handle, "executing", 0.9, target_x, target_y, target_z
        )

        exec_goal = ExecuteTrajectory.Goal()
        exec_goal.trajectory = traj

        send_goal_future = self.exec_client.send_goal_async(exec_goal)
        exec_goal_handle = self.wait_future(send_goal_future, timeout_sec=5.0)

        if exec_goal_handle is None:
            result.success = False
            result.message = "Execution goal response timed out"
            result.ik_error_code = 1
            result.planning_error_code = planning_error_code
            result.execution_status = -1
            result.target_x = target_x
            result.target_y = target_y
            result.target_z = target_z
            goal_handle.abort()
            return result

        if not exec_goal_handle.accepted:
            result.success = False
            result.message = "Execution goal rejected"
            result.ik_error_code = 1
            result.planning_error_code = planning_error_code
            result.execution_status = -1
            result.target_x = target_x
            result.target_y = target_y
            result.target_z = target_z
            goal_handle.abort()
            return result

        get_result_future = exec_goal_handle.get_result_async()
        exec_result = self.wait_future(get_result_future, timeout_sec=120.0)

        if exec_result is None:
            result.success = False
            result.message = "Execution timed out"
            result.ik_error_code = 1
            result.planning_error_code = planning_error_code
            result.execution_status = -1
            result.target_x = target_x
            result.target_y = target_y
            result.target_z = target_z
            goal_handle.abort()
            return result

        self.maybe_commit_simulation_after_execution(
            do_execute=do_execute,
            traj=traj,
            pose=target_pose,
            pose_link=self.ee_link,
        )

        result.success = True
        result.message = (
            f"IK-pose planning and execution finished "
            f"(selected from {len(ik_candidates)} IK candidates)"
        )
        result.ik_error_code = 1
        result.planning_error_code = planning_error_code
        result.execution_status = exec_result.status
        result.target_x = target_x
        result.target_y = target_y
        result.target_z = target_z

        self.publish_ik_pose_feedback(
            goal_handle, "done", 1.0, target_x, target_y, target_z
        )

        goal_handle.succeed()
        return result

    def execute_cartesian_callback(self, goal_handle):
        result = RelativeCartesianMove.Result()

        x = goal_handle.request.x_mm / 1000.0
        y = goal_handle.request.y_mm / 1000.0
        z = goal_handle.request.z_mm / 1000.0
        time_scale = goal_handle.request.time_scale
        do_execute = goal_handle.request.execute

        self.get_logger().info("DEBUG(cartesian): execute_callback entered")
        self.publish_cartesian_feedback(goal_handle, "waiting_for_state", 0.05)

        effective_js = self.get_effective_joint_state(do_execute)

        if effective_js is None:
            result.success = False
            result.message = "No joint state received yet"
            result.planned_fraction = 0.0
            result.execution_status = -1
            goal_handle.abort()
            return result

        if not self.cart_client.wait_for_service(timeout_sec=2.0):
            result.success = False
            result.message = f"{self.cartesian_plan_service} not available"
            result.planned_fraction = 0.0
            result.execution_status = -1
            goal_handle.abort()
            return result

        current = self.get_current_pose_for_link(self.ee_link, do_execute)
        if current is None:
            result.success = False
            result.message = "Could not determine current Cartesian start pose"
            result.planned_fraction = 0.0
            result.execution_status = -1
            goal_handle.abort()
            return result

        target = Pose()
        target.position.x = current.position.x + x
        target.position.y = current.position.y + y
        target.position.z = current.position.z + z
        target.orientation = current.orientation

        req = GetCartesianPath.Request()
        req.group_name = self.group
        req.header.frame_id = self.base_frame
        req.link_name = self.ee_link

        start_state = self.make_robot_state_from_joint_state(effective_js)
        req.start_state = start_state

        req.waypoints = [current, target]
        req.max_step = 0.005
        req.jump_threshold = 2.0
        req.avoid_collisions = True

        self.get_logger().info(
            f"DEBUG(cartesian): planning request "
            f"(dx={x:.3f}, dy={y:.3f}, dz={z:.3f}, execute={do_execute})"
        )

        self.publish_cartesian_feedback(goal_handle, "planning", 0.2)

        plan_future = self.cart_client.call_async(req)
        plan_result = self.wait_future(plan_future, timeout_sec=10.0)

        if plan_result is None:
            result.success = False
            result.message = "Planning service timed out or returned None"
            result.planned_fraction = 0.0
            result.execution_status = -1
            goal_handle.abort()
            return result

        num_points = len(plan_result.solution.joint_trajectory.points)
        self.get_logger().info(
            f"DEBUG(cartesian): fraction={plan_result.fraction:.3f}, "
            f"num_points={num_points}, execute={do_execute}"
        )

        if num_points == 0:
            result.success = False
            result.message = (
                f"No trajectory points returned, fraction={plan_result.fraction:.3f}"
            )
            result.planned_fraction = plan_result.fraction
            result.execution_status = -1
            goal_handle.abort()
            return result

        min_fraction = 0.99 if do_execute else 0.90
        if plan_result.fraction < min_fraction:
            result.success = False
            result.message = (
                f"Cartesian path fraction too low: {plan_result.fraction:.3f}"
            )
            result.planned_fraction = plan_result.fraction
            result.execution_status = -1
            goal_handle.abort()
            return result

        traj = time_scale_trajectory(plan_result.solution, time_scale)

        disp = DisplayTrajectory()
        disp.trajectory = [traj]
        self.display_pub.publish(disp)

        result.planned_fraction = plan_result.fraction

        if not do_execute:
            self.publish_cartesian_feedback(goal_handle, "planned_only", 0.8)
            result.success = True
            result.message = "Trajectory planned but not executed"
            result.execution_status = 0

            self.maybe_commit_simulation_after_plan(
                do_execute=do_execute,
                traj=traj,
                pose=target,
                pose_link=self.ee_link,
            )

            goal_handle.succeed()
            return result

        if not self.exec_client.wait_for_server(timeout_sec=2.0):
            result.success = False
            result.message = f"{self.exec_action} not available"
            result.execution_status = -1
            goal_handle.abort()
            return result

        self.publish_cartesian_feedback(goal_handle, "executing", 0.9)

        exec_goal = ExecuteTrajectory.Goal()
        exec_goal.trajectory = traj

        send_goal_future = self.exec_client.send_goal_async(exec_goal)
        exec_goal_handle = self.wait_future(send_goal_future, timeout_sec=5.0)

        if exec_goal_handle is None:
            result.success = False
            result.message = "Execution goal response timed out"
            result.execution_status = -1
            goal_handle.abort()
            return result

        if not exec_goal_handle.accepted:
            result.success = False
            result.message = "Execution goal rejected"
            result.execution_status = -1
            goal_handle.abort()
            return result

        get_result_future = exec_goal_handle.get_result_async()
        exec_result = self.wait_future(get_result_future, timeout_sec=120.0)

        if exec_result is None:
            result.success = False
            result.message = "Execution timed out"
            result.execution_status = -1
            goal_handle.abort()
            return result

        self.maybe_commit_simulation_after_execution(
            do_execute=do_execute,
            traj=traj,
            pose=target,
            pose_link=self.ee_link,
        )

        result.success = True
        result.message = "Planning and execution finished"
        result.execution_status = exec_result.status

        self.publish_cartesian_feedback(goal_handle, "done", 1.0)
        goal_handle.succeed()
        return result

    def execute_pose_topic_callback(self, goal_handle):
        result = GetBottle.Result()

        target_z = goal_handle.request.z
        pos_tolerance = goal_handle.request.pos_tolerance
        ori_tolerance = goal_handle.request.ori_tolerance
        time_scale = goal_handle.request.time_scale
        allowed_planning_time = goal_handle.request.allowed_planning_time
        num_planning_attempts = goal_handle.request.num_planning_attempts
        do_execute = goal_handle.request.execute

        effective_js = self.get_effective_joint_state(do_execute)

        if time_scale <= 0.0:
            time_scale = 3.0
        if pos_tolerance <= 0.0:
            pos_tolerance = 0.003
        if ori_tolerance <= 0.0:
            ori_tolerance = 0.02
        if allowed_planning_time <= 0.0:
            allowed_planning_time = 10.0
        if num_planning_attempts <= 0:
            num_planning_attempts = 15

        self.get_logger().info("DEBUG(pose_topic): execute_callback entered")
        self.publish_pose_topic_feedback(goal_handle, "waiting_for_inputs", 0.05)

        if effective_js is None:
            result.success = False
            result.message = "No joint state received yet"
            result.planning_error_code = -1
            result.execution_status = -1
            result.target_x = 0.0
            result.target_y = 0.0
            result.target_z = float(target_z)
            goal_handle.abort()
            return result

        fresh_target_point = self.get_fresh_target_point()
        if fresh_target_point is None:
            result.success = False
            result.message = f"No fresh target point received on {self.pose_topic_target_topic}"
            result.planning_error_code = -1
            result.execution_status = -1
            result.target_x = 0.0
            result.target_y = 0.0
            result.target_z = float(target_z)
            goal_handle.abort()
            return result

        if not self.joint_plan_client.wait_for_service(timeout_sec=2.0):
            result.success = False
            result.message = f"{self.joint_plan_service} not available"
            result.planning_error_code = -1
            result.execution_status = -1
            result.target_x = 0.0
            result.target_y = 0.0
            result.target_z = float(target_z)
            goal_handle.abort()
            return result

        fixed_orientation = Quaternion()
        fixed_orientation.x = 0.4
        fixed_orientation.y = 0.917
        fixed_orientation.z = 0.0
        fixed_orientation.w = 0.0

        target_x = float(fresh_target_point.point.x)
        target_y = float(fresh_target_point.point.y)
        self.mark_target_point_consumed(fresh_target_point)

        target_pose = Pose()
        target_pose.position.x = target_x
        target_pose.position.y = target_y
        target_pose.position.z = float(target_z)
        target_pose.orientation = fixed_orientation

        start_state = RobotState()
        start_state.joint_state = self.filtered_arm_joint_state(effective_js)

        goal_constraints = Constraints()
        goal_constraints.name = "target_pose_goal_from_topic"

        pc = PositionConstraint()
        pc.header.frame_id = self.pose_topic_base_frame
        pc.link_name = self.pose_topic_ee_link
        pc.weight = 1.0

        box = SolidPrimitive()
        box.type = SolidPrimitive.BOX
        box.dimensions = [
            float(pos_tolerance) * 2.0,
            float(pos_tolerance) * 2.0,
            float(pos_tolerance) * 2.0,
        ]

        region_pose = Pose()
        region_pose.position.x = target_x
        region_pose.position.y = target_y
        region_pose.position.z = float(target_z)
        region_pose.orientation.w = 1.0

        bv = BoundingVolume()
        bv.primitives = [box]
        bv.primitive_poses = [region_pose]
        pc.constraint_region = bv

        oc = OrientationConstraint()
        oc.header.frame_id = self.pose_topic_base_frame
        oc.link_name = self.pose_topic_ee_link
        oc.orientation = fixed_orientation
        oc.absolute_x_axis_tolerance = float(ori_tolerance)
        oc.absolute_y_axis_tolerance = float(ori_tolerance)
        oc.absolute_z_axis_tolerance = float(ori_tolerance)
        oc.weight = 1.0

        goal_constraints.position_constraints.append(pc)
        goal_constraints.orientation_constraints.append(oc)

        motion_req = MotionPlanRequest()
        motion_req.group_name = self.group
        motion_req.allowed_planning_time = float(allowed_planning_time)
        motion_req.num_planning_attempts = int(num_planning_attempts)
        motion_req.start_state = start_state
        motion_req.goal_constraints = [goal_constraints]

        req = GetMotionPlan.Request()
        req.motion_plan_request = motion_req

        self.publish_pose_topic_feedback(
            goal_handle, "planning", 0.2, target_x, target_y, target_z
        )

        self.get_logger().info(
            f"DEBUG(pose_topic): planning to x={target_x:.3f}, y={target_y:.3f}, z={target_z:.3f}"
        )

        plan_future = self.joint_plan_client.call_async(req)
        plan_result = self.wait_future(
            plan_future,
            timeout_sec=max(10.0, allowed_planning_time + 2.0)
        )

        if plan_result is None:
            result.success = False
            result.message = "Planning service timed out or returned None"
            result.planning_error_code = -1
            result.execution_status = -1
            result.target_x = target_x
            result.target_y = target_y
            result.target_z = float(target_z)
            goal_handle.abort()
            return result

        error_code = int(plan_result.motion_plan_response.error_code.val)
        if error_code != 1:
            result.success = False
            result.message = f"Planning failed with error_code={error_code}"
            result.planning_error_code = error_code
            result.execution_status = -1
            result.target_x = target_x
            result.target_y = target_y
            result.target_z = float(target_z)
            goal_handle.abort()
            return result

        traj = plan_result.motion_plan_response.trajectory
        num_points = len(traj.joint_trajectory.points)

        self.get_logger().info(
            f"DEBUG(pose_topic): planning result error_code={error_code}, "
            f"num_points={num_points}, execute={do_execute}"
        )

        if num_points == 0:
            result.success = False
            result.message = "Planning returned empty trajectory"
            result.planning_error_code = error_code
            result.execution_status = -1
            result.target_x = target_x
            result.target_y = target_y
            result.target_z = float(target_z)
            goal_handle.abort()
            return result

        traj = time_scale_trajectory(traj, time_scale)

        disp = DisplayTrajectory()
        disp.trajectory_start = start_state
        disp.trajectory = [traj]
        self.display_pub.publish(disp)

        if not do_execute:
            self.publish_pose_topic_feedback(
                goal_handle, "planned_only", 0.8, target_x, target_y, target_z
            )
            result.success = True
            result.message = "Pose-topic trajectory planned but not executed"
            result.planning_error_code = error_code
            result.execution_status = 0
            result.target_x = target_x
            result.target_y = target_y
            result.target_z = float(target_z)

            self.maybe_commit_simulation_after_plan(
                do_execute=do_execute,
                traj=traj,
                pose=target_pose,
                pose_link=self.pose_topic_ee_link,
            )

            goal_handle.succeed()
            return result

        if not self.exec_client.wait_for_server(timeout_sec=2.0):
            result.success = False
            result.message = f"{self.exec_action} not available"
            result.planning_error_code = error_code
            result.execution_status = -1
            result.target_x = target_x
            result.target_y = target_y
            result.target_z = float(target_z)
            goal_handle.abort()
            return result

        self.publish_pose_topic_feedback(
            goal_handle, "executing", 0.9, target_x, target_y, target_z
        )

        exec_goal = ExecuteTrajectory.Goal()
        exec_goal.trajectory = traj

        send_goal_future = self.exec_client.send_goal_async(exec_goal)
        exec_goal_handle = self.wait_future(send_goal_future, timeout_sec=5.0)

        if exec_goal_handle is None:
            result.success = False
            result.message = "Execution goal response timed out"
            result.planning_error_code = error_code
            result.execution_status = -1
            result.target_x = target_x
            result.target_y = target_y
            result.target_z = float(target_z)
            goal_handle.abort()
            return result

        if not exec_goal_handle.accepted:
            result.success = False
            result.message = "Execution goal rejected"
            result.planning_error_code = error_code
            result.execution_status = -1
            result.target_x = target_x
            result.target_y = target_y
            result.target_z = float(target_z)
            goal_handle.abort()
            return result

        get_result_future = exec_goal_handle.get_result_async()
        exec_result = self.wait_future(get_result_future, timeout_sec=120.0)

        if exec_result is None:
            result.success = False
            result.message = "Execution timed out"
            result.planning_error_code = error_code
            result.execution_status = -1
            result.target_x = target_x
            result.target_y = target_y
            result.target_z = float(target_z)
            goal_handle.abort()
            return result

        self.maybe_commit_simulation_after_execution(
            do_execute=do_execute,
            traj=traj,
            pose=target_pose,
            pose_link=self.pose_topic_ee_link,
        )

        result.success = True
        result.message = "Pose-topic planning and execution finished"
        result.planning_error_code = error_code
        result.execution_status = exec_result.status
        result.target_x = target_x
        result.target_y = target_y
        result.target_z = float(target_z)

        self.publish_pose_topic_feedback(
            goal_handle, "done", 1.0, target_x, target_y, target_z
        )
        goal_handle.succeed()
        return result

    def execute_force_linear_callback(self, goal_handle):
        result = ForceLinear.Result()

        delta_z = goal_handle.request.delta_z
        time_scale = goal_handle.request.time_scale
        force_z_threshold = goal_handle.request.force_z_threshold
        do_execute = goal_handle.request.execute

        effective_js = self.get_effective_joint_state(do_execute)

        self._force_monitor_active = False
        self._force_stop_triggered = False
        self._force_goal_handle = None
        self._active_force_threshold = force_z_threshold

        self._force_mode_relative = False
        self._force_baseline_z = 0.0
        self._force_delta_z = 0.0
        self._trigger_force_z = 0.0
        self._trigger_force_delta_z = 0.0

        if abs(delta_z) < 1e-9:
            delta_z = self.default_force_linear_delta_z
        if time_scale <= 0.0:
            time_scale = self.default_force_linear_time_scale
        if force_z_threshold <= 0.0:
            force_z_threshold = self.default_force_z_threshold

        self._active_force_threshold = force_z_threshold

        self.get_logger().info("DEBUG(force_linear): execute_callback entered")
        self.publish_force_linear_feedback(goal_handle, "waiting_for_state", 0.05)

        if effective_js is None:
            result.success = False
            result.message = "No joint state received yet"
            result.planned_fraction = 0.0
            result.measured_force_z = float(self._latest_force_z)
            result.stop_triggered = False
            result.execution_status = -1
            goal_handle.abort()
            return result

        if not self.cart_client.wait_for_service(timeout_sec=2.0):
            result.success = False
            result.message = f"{self.cartesian_plan_service} not available"
            result.planned_fraction = 0.0
            result.measured_force_z = float(self._latest_force_z)
            result.stop_triggered = False
            result.execution_status = -1
            goal_handle.abort()
            return result

        current = self.get_current_pose_for_link(self.force_linear_ee_link, do_execute)
        if current is None:
            result.success = False
            result.message = "Could not determine current force-linear start pose"
            result.planned_fraction = 0.0
            result.measured_force_z = float(self._latest_force_z)
            result.stop_triggered = False
            result.execution_status = -1
            goal_handle.abort()
            return result

        target = Pose()
        target.position.x = current.position.x
        target.position.y = current.position.y
        target.position.z = current.position.z + delta_z
        target.orientation = current.orientation

        req = GetCartesianPath.Request()
        req.group_name = self.group
        req.header.frame_id = self.base_frame
        req.link_name = self.force_linear_ee_link

        start_state = self.make_robot_state_from_joint_state(effective_js)
        req.start_state = start_state

        req.waypoints = [current, target]
        req.max_step = 0.005
        req.jump_threshold = 2.0
        req.avoid_collisions = True

        self.publish_force_linear_feedback(goal_handle, "planning", 0.2)

        plan_future = self.cart_client.call_async(req)
        plan_result = self.wait_future(plan_future, timeout_sec=10.0)

        if plan_result is None:
            result.success = False
            result.message = "Planning service timed out or returned None"
            result.planned_fraction = 0.0
            result.measured_force_z = float(self._latest_force_z)
            result.stop_triggered = False
            result.execution_status = -1
            goal_handle.abort()
            return result

        num_points = len(plan_result.solution.joint_trajectory.points)
        if num_points == 0:
            result.success = False
            result.message = (
                f"No trajectory points returned, fraction={plan_result.fraction:.3f}"
            )
            result.planned_fraction = plan_result.fraction
            result.measured_force_z = float(self._latest_force_z)
            result.stop_triggered = False
            result.execution_status = -1
            goal_handle.abort()
            return result

        min_fraction = 0.99 if do_execute else 0.90
        if plan_result.fraction < min_fraction:
            result.success = False
            result.message = (
                f"Cartesian path fraction too low: {plan_result.fraction:.3f}"
            )
            result.planned_fraction = plan_result.fraction
            result.measured_force_z = float(self._latest_force_z)
            result.stop_triggered = False
            result.execution_status = -1
            goal_handle.abort()
            return result

        traj = time_scale_trajectory(plan_result.solution, time_scale)

        disp = DisplayTrajectory()
        disp.trajectory = [traj]
        self.display_pub.publish(disp)

        result.planned_fraction = plan_result.fraction

        if not do_execute:
            self.publish_force_linear_feedback(goal_handle, "planned_only", 0.8)
            result.success = True
            result.message = "Force-linear trajectory planned but not executed"
            result.measured_force_z = float(self._latest_force_z)
            result.stop_triggered = False
            result.execution_status = 0

            self.maybe_commit_simulation_after_plan(
                do_execute=do_execute,
                traj=traj,
                pose=target,
                pose_link=self.force_linear_ee_link,
            )

            goal_handle.succeed()
            return result

        if not self.exec_client.wait_for_server(timeout_sec=2.0):
            result.success = False
            result.message = f"{self.exec_action} not available"
            result.measured_force_z = float(self._latest_force_z)
            result.stop_triggered = False
            result.execution_status = -1
            goal_handle.abort()
            return result

        self._force_monitor_active = True
        self._force_stop_triggered = False

        self.publish_force_linear_feedback(goal_handle, "executing", 0.9)

        exec_goal = ExecuteTrajectory.Goal()
        exec_goal.trajectory = traj

        send_goal_future = self.exec_client.send_goal_async(exec_goal)
        exec_goal_handle = self.wait_future(send_goal_future, timeout_sec=5.0)

        if exec_goal_handle is None:
            self._force_monitor_active = False
            result.success = False
            result.message = "Execution goal response timed out"
            result.measured_force_z = float(self._latest_force_z)
            result.stop_triggered = False
            result.execution_status = -1
            goal_handle.abort()
            return result

        if not exec_goal_handle.accepted:
            self._force_monitor_active = False
            result.success = False
            result.message = "Execution goal rejected"
            result.measured_force_z = float(self._latest_force_z)
            result.stop_triggered = False
            result.execution_status = -1
            goal_handle.abort()
            return result

        self._force_goal_handle = exec_goal_handle

        get_result_future = exec_goal_handle.get_result_async()
        exec_result = self.wait_future(get_result_future, timeout_sec=120.0)

        self._force_monitor_active = False

        if exec_result is None:
            result.success = False
            result.message = "Execution timed out"
            result.measured_force_z = float(self._latest_force_z)
            result.stop_triggered = self._force_stop_triggered
            result.execution_status = -1
            goal_handle.abort()
            return result

        self.maybe_commit_simulation_after_execution(
            do_execute=do_execute,
            traj=traj,
            pose=target,
            pose_link=self.force_linear_ee_link,
        )

        if self._force_stop_triggered:
            result.success = True
            result.message = (
                f"Contact detected as expected. "
                f"Trigger Fz={self._trigger_force_z:.3f} N"
            )
            result.measured_force_z = float(self._trigger_force_z)
            result.stop_triggered = True
            result.execution_status = exec_result.status
            goal_handle.succeed()
            return result

        result.success = True
        result.message = "Force-linear planning and execution finished"
        result.measured_force_z = float(self._latest_force_z)
        result.stop_triggered = False
        result.execution_status = exec_result.status

        self.publish_force_linear_feedback(goal_handle, "done", 1.0)
        goal_handle.succeed()
        return result

    def execute_home_callback(self, goal_handle):
        return self.execute_named_joint_target(
            goal_handle=goal_handle,
            target_positions=self.home_positions,
            target_name="home",
            success_message="Home planning and execution finished",
            planned_only_message="Home trajectory planned but not executed",
        )

    def execute_target_position_callback(self, goal_handle):
        return self.execute_named_joint_target(
            goal_handle=goal_handle,
            target_positions=self.target_positions,
            target_name="target_position",
            success_message="Target-position planning and execution finished",
            planned_only_message="Target-position trajectory planned but not executed",
        )

    def execute_target_position_opposite_callback(self, goal_handle):
        return self.execute_named_joint_target(
            goal_handle=goal_handle,
            target_positions=self.target_positions_opposite,
            target_name="target_position_opposite",
            success_message="Target-position-opposite planning and execution finished",
            planned_only_message="Target-position-opposite trajectory planned but not executed",
        )

    def execute_named_joint_target(
        self,
        goal_handle,
        target_positions,
        target_name: str,
        success_message: str,
        planned_only_message: str,
    ):
        result = Position.Result()

        do_execute = goal_handle.request.execute
        time_scale = goal_handle.request.time_scale
        effective_js = self.get_effective_joint_state(do_execute)

        if time_scale <= 0.0:
            time_scale = 1.0

        self.get_logger().info(f"DEBUG({target_name}): execute_callback entered")
        self.publish_position_feedback(goal_handle, "waiting_for_state", 0.05)

        if effective_js is None:
            result.success = False
            result.message = "No joint state received yet"
            result.planning_error_code = -1
            result.execution_status = -1
            goal_handle.abort()
            return result

        if not self.joint_plan_client.wait_for_service(timeout_sec=2.0):
            result.success = False
            result.message = f"{self.joint_plan_service} not available"
            result.planning_error_code = -1
            result.execution_status = -1
            goal_handle.abort()
            return result

        req = GetMotionPlan.Request()
        motion_req = MotionPlanRequest()
        motion_req.group_name = self.group
        motion_req.allowed_planning_time = float(self.allowed_planning_time)
        motion_req.num_planning_attempts = int(self.num_planning_attempts)

        start = self.make_robot_state_from_joint_state(effective_js)
        motion_req.start_state = start

        goal_constraints = Constraints()
        goal_constraints.name = target_name

        for joint_name in self.arm_joints:
            jc = JointConstraint()
            jc.joint_name = joint_name
            jc.position = float(target_positions[joint_name])
            jc.tolerance_above = float(self.joint_tolerance)
            jc.tolerance_below = float(self.joint_tolerance)
            jc.weight = 1.0
            goal_constraints.joint_constraints.append(jc)

        motion_req.goal_constraints.append(goal_constraints)
        req.motion_plan_request = motion_req

        self.publish_position_feedback(goal_handle, "planning", 0.2)
        self.get_logger().info(
            f"DEBUG({target_name}): sending joint-space planning request"
        )

        plan_future = self.joint_plan_client.call_async(req)
        plan_result = self.wait_future(plan_future, timeout_sec=10.0)

        if plan_result is None:
            result.success = False
            result.message = "Planning service timed out or returned None"
            result.planning_error_code = -1
            result.execution_status = -1
            goal_handle.abort()
            return result

        error_code = int(plan_result.motion_plan_response.error_code.val)
        if error_code != 1:
            result.success = False
            result.message = f"Planning failed with error_code={error_code}"
            result.planning_error_code = error_code
            result.execution_status = -1
            goal_handle.abort()
            return result

        traj = plan_result.motion_plan_response.trajectory
        num_points = len(traj.joint_trajectory.points)

        self.get_logger().info(
            f"DEBUG({target_name}): planning result error_code={error_code}, "
            f"num_points={num_points}, execute={do_execute}"
        )

        if num_points == 0:
            result.success = False
            result.message = "Planning returned empty trajectory"
            result.planning_error_code = error_code
            result.execution_status = -1
            goal_handle.abort()
            return result

        traj = time_scale_trajectory(traj, time_scale)

        disp = DisplayTrajectory()
        disp.trajectory_start = start
        disp.trajectory = [traj]
        self.display_pub.publish(disp)

        if not do_execute:
            self.publish_position_feedback(goal_handle, "planned_only", 0.8)
            result.success = True
            result.message = planned_only_message
            result.planning_error_code = error_code
            result.execution_status = 0

            self.maybe_commit_simulation_after_plan(
                do_execute=do_execute,
                traj=traj,
            )
            self.invalidate_sim_pose()

            goal_handle.succeed()
            return result

        if not self.exec_client.wait_for_server(timeout_sec=2.0):
            result.success = False
            result.message = f"{self.exec_action} not available"
            result.planning_error_code = error_code
            result.execution_status = -1
            goal_handle.abort()
            return result

        self.publish_position_feedback(goal_handle, "executing", 0.9)

        exec_goal = ExecuteTrajectory.Goal()
        exec_goal.trajectory = traj

        send_goal_future = self.exec_client.send_goal_async(exec_goal)
        exec_goal_handle = self.wait_future(send_goal_future, timeout_sec=5.0)

        if exec_goal_handle is None:
            result.success = False
            result.message = "Execution goal response timed out"
            result.planning_error_code = error_code
            result.execution_status = -1
            goal_handle.abort()
            return result

        if not exec_goal_handle.accepted:
            result.success = False
            result.message = "Execution goal rejected"
            result.planning_error_code = error_code
            result.execution_status = -1
            goal_handle.abort()
            return result

        get_result_future = exec_goal_handle.get_result_async()
        exec_result = self.wait_future(get_result_future, timeout_sec=120.0)

        if exec_result is None:
            result.success = False
            result.message = "Execution timed out"
            result.planning_error_code = error_code
            result.execution_status = -1
            goal_handle.abort()
            return result

        self.maybe_commit_simulation_after_execution(
            do_execute=do_execute,
            traj=traj,
        )
        self.invalidate_sim_pose()

        result.success = True
        result.message = success_message
        result.planning_error_code = error_code
        result.execution_status = exec_result.status

        self.publish_position_feedback(goal_handle, "done", 1.0)
        goal_handle.succeed()
        return result

    


def main():
    rclpy.init()
    node = FR3ActionServer()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)

    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        try:
            node.detach_bottle_from_gripper()
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()