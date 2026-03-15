#!/usr/bin/env python3
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any, Callable, Dict, List, Optional

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import ReentrantCallbackGroup

from std_srvs.srv import Trigger, SetBool

from noecker_interfaces.action import (
    Position,
    GetBottle,
    ForceLinear,
    RelativeCartesianMove,
    IkPose,
)
from franka_msgs.action import Move, Grasp

import tf2_ros
import threading


class FSMState(Enum):
    IDLE = auto()
    RUNNING = auto()
    ABORTING = auto()
    DONE = auto()
    FAILED = auto()


@dataclass
class ActionStep:
    name: str
    topic: str
    action_type: Any
    goal_factory: Callable[[], Any]
    result_checker: Optional[Callable[[int, Any], bool]] = None


class PickPlaceFSM(Node):
    def __init__(self):
        super().__init__("pick_place_fsm")

        self.cb_group = ReentrantCallbackGroup()

        self.state = FSMState.IDLE
        self.current_step_index = -1

        self.action_clients: Dict[str, ActionClient] = {}
        self.current_goal_handle = None
        self.current_result_future = None

        self.abort_requested = False
        self.started = False
        self.execution = True

        self.step_settle_time = 0.75

        self.loop_enabled = True
        self.cycle_index = 0
        self.max_cycles = 100

        self.step_retry_counter: Dict[str, int] = {}
        self.max_retries = {
            "force_linear_down": 2,
            "force_linear_relative_down": 2,
        }

        self.fsm_context = {
            "contact_z": None,
            "bottle_height": None,
            "bottle_type": None,
            "selected_slot": None,
        }

        self.bottle_bottom_z = 0.045

        self.bottle_heights = {
            "Langhals": 0.27,
            "NRW": 0.26,
            "Euro": 0.228,
        }

        self.base_frame = "fr3_link0"
        self.ee_link = "fr3_link8"

        self.slot_main = {
            "name": "slot_main1",
            "target_topic": "/fr3_target_position",
            #"ik_x": -0.37184068486851435,
            #"ik_y": -0.37471332832537874,
            "ik_x": -0.370,
            "ik_y": -0.377,
            "ik_z": 0.5,
        }

        self.slot_main2 = {
            "name": "slot_main2",
            "target_topic": "/fr3_target_position",
            "ik_x": -0.365,
            "ik_y": -0.446,
            "ik_z": 0.5,
        }

        self.slot_main3 = {
            "name": "slot_main3",
            "target_topic": "/fr3_target_position",
            "ik_x": -0.372,
            "ik_y": -0.512,
            "ik_z": 0.5,
        }

        self.slot_main4 = {
            "name": "slot_main4",
            "target_topic": "/fr3_target_position",
            "ik_x": -0.287,
            "ik_y": -0.373,
            "ik_z": 0.5,
        }

        self.slot_main5 = {
            "name": "slot_main5",
            "target_topic": "/fr3_target_position",
            "ik_x": -0.286,
            "ik_y": -0.446,
            "ik_z": 0.5,
        }

        self.slot_main6 = {
            "name": "slot_main6",
            "target_topic": "/fr3_target_position",
            "ik_x": -0.288,
            "ik_y": -0.513,
            "ik_z": 0.5,
        }

        self.slot_opposite = {
            "name": "slot_opposite1",
            "target_topic": "/fr3_target_position_opposite",
            "ik_x": -0.366,
            "ik_y": 0.273,
            "ik_z": 0.5,
        }

        self.slot_opposite2 = {
            "name": "slot_opposite2",
            "target_topic": "/fr3_target_position_opposite",
            "ik_x": -0.371,
            "ik_y": 0.344,
            "ik_z": 0.5,
        }

        self.slot_opposite3 = {
            "name": "slot_opposite3",
            "target_topic": "/fr3_target_position_opposite",
            "ik_x": -0.370,
            "ik_y": 0.417,
            "ik_z": 0.5,
        }

        self.slot_opposite4 = {
            "name": "slot_opposite4",
            "target_topic": "/fr3_target_position_opposite",
            "ik_x": -0.290,
            "ik_y": 0.275,
            "ik_z": 0.5,
        }

        self.slot_opposite5 = {
            "name": "slot_opposite5",
            "target_topic": "/fr3_target_position_opposite",
            "ik_x": -0.292,
            "ik_y": 0.341,
            "ik_z": 0.5,
        }

        self.slot_opposite6 = {
            "name": "slot_opposite6",
            "target_topic": "/fr3_target_position_opposite",
            "ik_x": -0.290,
            "ik_y": 0.416,
            "ik_z": 0.5,
        }

        self.slot_groups = {
            "NRW": [
                self.slot_main,
                self.slot_main2,
                self.slot_main3,
            ],
            "Euro": [
                self.slot_opposite,
                self.slot_opposite2,
                self.slot_opposite3,
            ],
            "Langhals": [
                self.slot_main4,
                self.slot_main5,
                self.slot_main6,
            ],
            "unknown": [
                self.slot_opposite4,
                self.slot_opposite5,
                self.slot_opposite6,
            ],
        }

        self.slot_occupied = {}
        for slots in self.slot_groups.values():
            for slot in slots:
                self.slot_occupied[slot["name"]] = False

        self.bottle_target_map = {
            "Langhals": "main",
            "NRW": "main",
            "Euro": "opposite",
            "unknown": "opposite"
        }

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.start_srv = self.create_service(
            SetBool,
            "~/start",
            self.start_cb,
            callback_group=self.cb_group,
        )

        self.abort_srv = self.create_service(
            Trigger,
            "~/abort",
            self.abort_cb,
            callback_group=self.cb_group,
        )

        self.attach_bottle_client = self.create_client(
            Trigger,
            "/fr3_action_server/attach_bottle",
            callback_group=self.cb_group,
        )

        self.detach_bottle_client = self.create_client(
            Trigger,
            "/fr3_action_server/detach_bottle",
            callback_group=self.cb_group,
        )

        self.steps: List[ActionStep] = self._build_steps()

        self.get_logger().info("PickPlaceFSM ready.")
        self.get_logger().info("Services:")
        self.get_logger().info("  /pick_place_fsm/start  (SetBool: true=execute, false=plan-only)")
        self.get_logger().info("  /pick_place_fsm/abort  (Trigger)")

    def reset_cycle_context(self):
        self.fsm_context["contact_z"] = None
        self.fsm_context["bottle_height"] = None
        self.fsm_context["bottle_type"] = None
        self.fsm_context["selected_slot"] = None


    def call_trigger_service_blocking(self, client, service_name: str, timeout_sec: float = 2.0) -> bool:
        if not client.wait_for_service(timeout_sec=timeout_sec):
            self.get_logger().error(f"Service not available: {service_name}")
            return False

        req = Trigger.Request()
        future = client.call_async(req)

        done_evt = threading.Event()

        def _done(_):
            done_evt.set()

        future.add_done_callback(_done)
        if not done_evt.wait(timeout=timeout_sec):
            self.get_logger().error(f"Service call timed out: {service_name}")
            return False

        try:
            resp = future.result()
        except Exception as e:
            self.get_logger().error(f"Service call failed ({service_name}): {e}")
            return False

        if not resp.success:
            self.get_logger().error(f"Service returned failure ({service_name}): {resp.message}")
            return False

        self.get_logger().info(f"{service_name}: {resp.message}")
        return True

    def _build_steps(self) -> List[ActionStep]:
        return [
            ActionStep(
                name="home_start",
                topic="/fr3_home",
                action_type=Position,
                goal_factory=lambda: Position.Goal(execute=self.execution, time_scale=2.0),
            ),
            ActionStep(
                name="gripper_close_begin",
                topic="/fr3_gripper/move",
                action_type=Move,
                goal_factory=lambda: Move.Goal(width=0.0, speed=0.1),
            ),
            ActionStep(
                name="pose_topic_get_bottle",
                topic="/fr3_pose_topic_goal",
                action_type=GetBottle,
                goal_factory=lambda: GetBottle.Goal(
                    z=0.4,
                    pos_tolerance=0.003,
                    ori_tolerance=0.002,
                    time_scale=3.0,
                    allowed_planning_time=30.0,
                    num_planning_attempts=50,
                    execute=self.execution,
                ),
            ),
            ActionStep(
                name="force_linear_down",
                topic="/fr3_force_linear",
                action_type=ForceLinear,
                goal_factory=lambda: ForceLinear.Goal(
                    delta_z=-0.15,
                    time_scale=6.0,
                    force_z_threshold=7.0,
                    execute=self.execution,
                ),
            ),
            ActionStep(
                name="cartesian_up_10mm",
                topic="/fr3_cartesian_relative",
                action_type=RelativeCartesianMove,
                goal_factory=lambda: RelativeCartesianMove.Goal(
                    x_mm=0.0,
                    y_mm=0.0,
                    z_mm=10.0,
                    time_scale=2.0,
                    execute=self.execution,
                ),
            ),
            ActionStep(
                name="gripper_open_pre",
                topic="/fr3_gripper/move",
                action_type=Move,
                goal_factory=lambda: Move.Goal(width=0.08, speed=0.1),
            ),
            ActionStep(
                name="cartesian_down_34_4mm",
                topic="/fr3_cartesian_relative",
                action_type=RelativeCartesianMove,
                goal_factory=lambda: RelativeCartesianMove.Goal(
                    x_mm=-2.0,
                    y_mm=0.0,
                    z_mm=-34.4,
                    time_scale=2.0,
                    execute=self.execution,
                ),
            ),
            ActionStep(
                name="gripper_grasp",
                topic="/fr3_gripper/grasp",
                action_type=Grasp,
                goal_factory=lambda: Grasp.Goal(
                    width=0.03,
                    speed=0.05,
                    force=15.0,
                    epsilon=Grasp.Goal().epsilon.__class__(inner=0.05, outer=0.05),
                ),
            ),
            ActionStep(
                name="cartesian_up_20mm",
                topic="/fr3_cartesian_relative",
                action_type=RelativeCartesianMove,
                goal_factory=lambda: RelativeCartesianMove.Goal(
                    x_mm=0.0,
                    y_mm=0.0,
                    z_mm=100.0,
                    time_scale=2.0,
                    execute=self.execution,
                ),
            ),
            ActionStep(
                name="home_mid",
                topic="/fr3_home",
                action_type=Position,
                goal_factory=lambda: Position.Goal(execute=self.execution, time_scale=5.0),
            ),
            ActionStep(
                name="target_position",
                topic="/fr3_target_position",
                action_type=Position,
                goal_factory=lambda: Position.Goal(execute=self.execution, time_scale=5.0),
            ),
            ActionStep(
                name="ik_pose_goal",
                topic="/fr3_ik_pose_goal",
                action_type=IkPose,
                goal_factory=lambda: IkPose.Goal(
                    x=-0.2169,
                    y=-0.4538,
                    z=0.5,
                    allowed_planning_time=30.0,
                    num_planning_attempts=30,
                    time_scale=6.0,
                    ik_timeout=5.0,
                    joint_goal_tolerance=0.003,
                    avoid_collisions=True,
                    execute=self.execution,
                ),
            ),
            ActionStep(
                name="force_linear_relative_down",
                topic="/fr3_force_linear_relative",
                action_type=ForceLinear,
                goal_factory=lambda: ForceLinear.Goal(
                    delta_z=-0.35,
                    time_scale=6.0,
                    force_z_threshold=7.0,
                    execute=self.execution,
                ),
            ),
            ActionStep(
                name="gripper_open_release",
                topic="/fr3_gripper/move",
                action_type=Move,
                goal_factory=lambda: Move.Goal(width=0.05, speed=0.1),
            ),
            ActionStep(
                name="cartesian_up_100mm",
                topic="/fr3_cartesian_relative",
                action_type=RelativeCartesianMove,
                goal_factory=lambda: RelativeCartesianMove.Goal(
                    x_mm=0.0,
                    y_mm=0.0,
                    z_mm=100.0,
                    time_scale=2.0,
                    execute=self.execution,
                ),
            ),
            ActionStep(
                name="home_end",
                topic="/fr3_home",
                action_type=Position,
                goal_factory=lambda: Position.Goal(execute=self.execution, time_scale=2.0),
            ),
        ]

    def schedule_next_step(self, delay: Optional[float] = None):
        if delay is None:
            delay = self.step_settle_time

        self.get_logger().info(f"Scheduling next step in {delay:.2f} s")

        def _timer_cb():
            timer.cancel()
            self.run_next_step()

        timer = self.create_timer(delay, _timer_cb, callback_group=self.cb_group)

    def allocate_slot_for_bottle(self, bottle_type: str):
        if bottle_type not in self.slot_groups:
            self.get_logger().error(
                f"No slot reservation configured for bottle type '{bottle_type}'"
            )
            return None

        for slot in self.slot_groups[bottle_type]:
            if not self.slot_occupied[slot["name"]]:
                self.get_logger().info(
                    f"Allocated slot '{slot['name']}' for bottle type '{bottle_type}'"
                )
                return slot

        self.get_logger().error(
            f"No free slot left for bottle type '{bottle_type}'"
        )
        return None

    def get_selected_slot(self):
        slot = self.fsm_context.get("selected_slot", None)
        if slot is not None:
            return slot

        bottle_type = self.fsm_context.get("bottle_type", None)
        if bottle_type is None:
            self.get_logger().error("No bottle_type available, cannot allocate slot.")
            return None

        slot = self.allocate_slot_for_bottle(bottle_type)
        if slot is None:
            return None

        self.fsm_context["selected_slot"] = slot
        return slot

    def resolve_step(self, step: ActionStep) -> ActionStep:
        if step.name == "target_position":
            slot = self.get_selected_slot()
            if slot is None:
                self.state = FSMState.DONE
                self.get_logger().warn("No free slot available. FSM finished.")
                return step

            return ActionStep(
                name=step.name,
                topic=slot["target_topic"],
                action_type=Position,
                goal_factory=lambda: Position.Goal(
                    execute=self.execution,
                    time_scale=5.0,
                ),
                result_checker=step.result_checker,
            )

        if step.name == "ik_pose_goal":
            slot = self.get_selected_slot()
            if slot is None:
                return step

            return ActionStep(
                name=step.name,
                topic="/fr3_ik_pose_goal",
                action_type=IkPose,
                goal_factory=lambda: IkPose.Goal(
                    x=slot["ik_x"],
                    y=slot["ik_y"],
                    z=slot["ik_z"],
                    allowed_planning_time=30.0,
                    num_planning_attempts=30,
                    time_scale=6.0,
                    ik_timeout=5.0,
                    joint_goal_tolerance=0.003,
                    avoid_collisions=True,
                    execute=self.execution,
                ),
                result_checker=step.result_checker,
            )

        return step

    def get_current_tcp_z(self) -> Optional[float]:
        try:
            tf = self.tf_buffer.lookup_transform(
                self.base_frame,
                self.ee_link,
                rclpy.time.Time(),
            )
            return float(tf.transform.translation.z)
        except Exception as e:
            self.get_logger().error(f"TF lookup failed while reading TCP z: {e}")
            return None

    def classify_bottle(self, height: float) -> str:
        best_name = None
        best_diff = float("inf")

        for name, nominal_height in self.bottle_heights.items():
            diff = abs(height - nominal_height)
            if diff < best_diff:
                best_diff = diff
                best_name = name

        if best_diff > 0.0049:
            self.get_logger().info(f"Measured bottle height {height:.4f} m does not match known classes closely.")
            return "unknown"

        return best_name

    def get_client(self, topic: str, action_type: Any) -> ActionClient:
        if topic not in self.action_clients:
            self.action_clients[topic] = ActionClient(
                self,
                action_type,
                topic,
                callback_group=self.cb_group,
            )
        return self.action_clients[topic]

    def start_cb(self, request, response):
        if self.state == FSMState.RUNNING:
            response.success = False
            response.message = "FSM is already running."
            return response

        self.execution = bool(request.data)

        self.abort_requested = False
        self.current_goal_handle = None
        self.current_result_future = None
        self.current_step_index = -1
        self.step_retry_counter.clear()

        self.cycle_index = 0
        self.reset_cycle_context()

        self.state = FSMState.RUNNING
        self.started = True

        mode = "EXECUTION" if self.execution else "PLAN-ONLY"
        self.get_logger().info(f"FSM start requested. Mode: {mode}")

        self.run_next_step()

        response.success = True
        response.message = f"FSM started in mode: {mode}"
        return response

    def abort_cb(self, request, response):
        del request
        self.get_logger().warn("Abort requested.")
        self.abort_requested = True

        if self.state == FSMState.IDLE:
            response.success = True
            response.message = "FSM is idle. Nothing to abort."
            return response

        if self.current_goal_handle is not None:
            try:
                self.state = FSMState.ABORTING
                self.current_goal_handle.cancel_goal_async()
                response.success = True
                response.message = "Abort requested. Cancel sent to current action."
                return response
            except Exception as e:
                response.success = False
                response.message = f"Failed to cancel current goal: {e}"
                return response

        self.state = FSMState.ABORTING
        response.success = True
        response.message = "Abort requested."
        return response

    def run_next_step(self):
        if self.abort_requested:
            self.state = FSMState.ABORTING
            self.get_logger().warn("FSM aborted before next step.")
            return

        self.current_step_index += 1

        if self.current_step_index >= len(self.steps):
            self.cycle_index += 1

            if not self.loop_enabled:
                self.state = FSMState.DONE
                self.get_logger().info("FSM finished successfully.")
                return

            if self.cycle_index >= self.max_cycles:
                self.state = FSMState.DONE
                self.get_logger().warn(
                    f"FSM stopped after reaching max_cycles={self.max_cycles}."
                )
                return

            self.get_logger().info(
                f"Cycle {self.cycle_index} finished. Starting next cycle..."
            )

            self.current_step_index = -1
            self.reset_cycle_context()
            self.schedule_next_step(delay=1.0)
            return

        step = self.resolve_step(self.steps[self.current_step_index])

        self.get_logger().info(
            f"[STEP {self.current_step_index + 1}/{len(self.steps)}] Starting: {step.name}"
        )

        client = self.get_client(step.topic, step.action_type)

        if not client.wait_for_server(timeout_sec=5.0):
            self.state = FSMState.FAILED
            self.get_logger().error(f"Action server not available: {step.topic}")
            return

        goal_msg = step.goal_factory()

        send_goal_future = client.send_goal_async(
            goal_msg,
            feedback_callback=self.make_feedback_callback(step),
        )
        send_goal_future.add_done_callback(self.make_goal_response_callback(step))

    def make_feedback_callback(self, step: ActionStep):
        def _feedback_cb(feedback_msg):
            feedback = feedback_msg.feedback
            self.get_logger().info(f"[{step.name}] Feedback: {feedback}")
        return _feedback_cb

    def make_goal_response_callback(self, step: ActionStep):
        def _goal_response_cb(future):
            try:
                goal_handle = future.result()
            except Exception as e:
                self.state = FSMState.FAILED
                self.get_logger().error(f"[{step.name}] Failed to send goal: {e}")
                return

            if not goal_handle.accepted:
                self.state = FSMState.FAILED
                self.get_logger().error(f"[{step.name}] Goal rejected.")
                return

            self.current_goal_handle = goal_handle
            self.get_logger().info(f"[{step.name}] Goal accepted.")

            self.current_result_future = goal_handle.get_result_async()
            self.current_result_future.add_done_callback(self.make_result_callback(step))
        return _goal_response_cb

    def has_free_slot_for_bottle(self, bottle_type: str) -> bool:
        if bottle_type not in self.slot_groups:
            return False

        for slot in self.slot_groups[bottle_type]:
            if not self.slot_occupied[slot["name"]]:
                return True
        return False

    def make_result_callback(self, step: ActionStep):
        def _result_cb(future):
            try:
                wrapped_result = future.result()
            except Exception as e:
                self.state = FSMState.FAILED
                self.get_logger().error(f"[{step.name}] Failed to get result: {e}")
                return

            status = wrapped_result.status
            result = wrapped_result.result

            self.current_goal_handle = None
            self.current_result_future = None

            self.get_logger().info(f"[{step.name}] Result status={status}")
            self.get_logger().info(f"[{step.name}] Result data={result}")

            if self.abort_requested:
                self.state = FSMState.ABORTING
                self.get_logger().warn(f"[{step.name}] FSM aborted by user.")
                return

            if step.name == "pose_topic_get_bottle":
                if hasattr(result, "message"):
                    msg = str(result.message)

                    if "No target point received" in msg or "No new target point received" in msg:
                        self.state = FSMState.DONE
                        self.get_logger().info(
                            "[pose_topic_get_bottle] No more bottles detected. FSM finished."
                        )
                        return

            if status != 4:
                retries = self.step_retry_counter.get(step.name, 0)
                max_retries = self.max_retries.get(step.name, 0)

                if retries < max_retries:
                    self.step_retry_counter[step.name] = retries + 1
                    self.get_logger().warn(
                        f"[{step.name}] Step failed with status={status}. Retry {retries + 1}/{max_retries}."
                    )
                    self.current_step_index -= 1
                    self.schedule_next_step(delay=1.0)
                    return

                self.state = FSMState.FAILED
                self.get_logger().error(
                    f"[{step.name}] Step failed with status={status} after {retries} retries."
                )
                return

            if hasattr(result, "success") and not result.success:
                self.state = FSMState.FAILED
                self.get_logger().error(f"[{step.name}] Result reported success=false")
                return

            self.get_logger().info(f"[{step.name}] Step completed successfully.")
            self.step_retry_counter[step.name] = 0

            if step.name == "force_linear_down":
                contact_z = self.get_current_tcp_z()

                if contact_z is None:
                    self.state = FSMState.FAILED
                    self.get_logger().error(
                        "[force_linear_down] Could not read TCP z for bottle height estimation."
                    )
                    return

                bottle_height = contact_z - self.bottle_bottom_z
                bottle_type = self.classify_bottle(bottle_height)

                self.fsm_context["contact_z"] = contact_z
                self.fsm_context["bottle_height"] = bottle_height
                self.fsm_context["bottle_type"] = bottle_type

                self.get_logger().info(
                    f"[force_linear_down] contact_z={contact_z:.4f} m, "
                    f"bottom_z={self.bottle_bottom_z:.4f} m, "
                    f"height={bottle_height:.4f} m, "
                    f"bottle_type={bottle_type}"
                )

            if step.name == "gripper_grasp":
                ok = self.call_trigger_service_blocking(
                    self.attach_bottle_client,
                    "/fr3_action_server/attach_bottle",
                )
                if not ok:
                    self.state = FSMState.FAILED
                    return

            if step.name == "gripper_open_release":
                ok = self.call_trigger_service_blocking(
                    self.detach_bottle_client,
                    "/fr3_action_server/detach_bottle",
                )
                if not ok:
                    self.state = FSMState.FAILED
                    return

                selected_slot = self.fsm_context.get("selected_slot", None)

                if selected_slot is None:
                    self.get_logger().error(
                        "[gripper_open_release] No selected_slot found in context."
                    )
                    self.state = FSMState.FAILED
                    return

                slot_name = selected_slot["name"]
                self.slot_occupied[slot_name] = True

                self.get_logger().info(
                    f"[gripper_open_release] Slot '{slot_name}' marked as occupied."
                )

            self.schedule_next_step()

        return _result_cb


def main():
    rclpy.init()
    node = PickPlaceFSM()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)

    try:
        executor.spin()
    except KeyboardInterrupt:
        node.get_logger().warn("KeyboardInterrupt received.")
        node.abort_requested = True
        if node.current_goal_handle is not None:
            try:
                node.current_goal_handle.cancel_goal_async()
            except Exception as e:
                node.get_logger().error(f"Cancel on shutdown failed: {e}")
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()