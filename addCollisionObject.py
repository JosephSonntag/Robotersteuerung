#!/usr/bin/env python3

import math
import time
import rclpy
from rclpy.node import Node

from moveit_msgs.msg import CollisionObject
from shape_msgs.msg import SolidPrimitive
from geometry_msgs.msg import Pose


def rpy_to_quaternion(roll, pitch, yaw):
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)

    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    qw = cr * cp * cy + sr * sp * sy

    return [float(qx), float(qy), float(qz), float(qw)]


class AddCollisionObjects(Node):
    def __init__(self):
        super().__init__("add_collision_objects")
        self.pub = self.create_publisher(CollisionObject, "/collision_object", 10)

    def create_box(self, object_id, size, position, orientation=[0.0, 0.0, 0.0, 1.0]):
        msg = CollisionObject()
        msg.header.frame_id = "base"
        msg.id = object_id

        primitive = SolidPrimitive()
        primitive.type = SolidPrimitive.BOX
        primitive.dimensions = [float(size[0]), float(size[1]), float(size[2])]

        pose = Pose()
        pose.position.x = float(position[0])
        pose.position.y = float(position[1])
        pose.position.z = float(position[2])
        pose.orientation.x = float(orientation[0])
        pose.orientation.y = float(orientation[1])
        pose.orientation.z = float(orientation[2])
        pose.orientation.w = float(orientation[3])

        msg.primitives.append(primitive)
        msg.primitive_poses.append(pose)
        msg.operation = CollisionObject.ADD
        return msg

    def build_objects(self):
        wall_t = 0.01

        # Außenkasten
        outer_center_x = -0.5
        outer_center_y = -0.05
        outer_size_x = 1.4
        outer_size_y = 1.1
        outer_height = 0.9

        rear_wall_x = outer_center_x + outer_size_x / 2.0 + wall_t / 2.0   # 0.205
        front_wall_x = outer_center_x - outer_size_x / 2.0 - wall_t / 2.0  # -1.205
        left_wall_y = outer_center_y + outer_size_y / 2.0 + wall_t / 2.0   # 0.505
        right_wall_y = -0.655 #outer_center_y - outer_size_y / 2.0 - wall_t / 2.0  # -0.605

        # Neue Main-Box aus den 6 Slots gemittelt
        main_box_center_x = -0.3318171268379346
        main_box_center_y = -0.4427755327837956
        main_box_center_z = 0.05

        main_box_size_x = 0.15
        main_box_size_y = 0.25
        main_box_size_z = 0.1

        # Right-Box bleibt unverändert
        right_box_center_x = -0.3
        right_box_center_y = 0.3
        right_box_center_z = 0.05

        right_box_size_x = 0.15
        right_box_size_y = 0.25
        right_box_size_z = 0.1

        return [
            # Außenkasten geschlossen
            self.create_box("rear_wall",  [wall_t, outer_size_y, outer_height], [rear_wall_x,  outer_center_y, 0.45]),
            self.create_box("front_wall", [wall_t, outer_size_y, outer_height], [front_wall_x, outer_center_y, 0.45]),
            self.create_box("left_wall",  [outer_size_x, wall_t, outer_height], [outer_center_x, left_wall_y,  0.45]),
            self.create_box("right_wall", [outer_size_x, wall_t, outer_height], [outer_center_x, right_wall_y, 0.45]),
            self.create_box("table",      [outer_size_x, outer_size_y, 0.04],   [outer_center_x, outer_center_y, -0.02]),
            self.create_box("top",        [outer_size_x, outer_size_y, 0.01],   [outer_center_x, outer_center_y, 0.9]),

            # Main-Box Wände (verschoben) 
            # x-Richtung links/rechts
            self.create_box(
                "BoxLeft_wall_x_plus",
                [wall_t, main_box_size_y, main_box_size_z],
                [main_box_center_x + main_box_size_x / 2.0, main_box_center_y, main_box_center_z]
            ),
            self.create_box(
                "BoxLeft_wall_x_minus",
                [wall_t, main_box_size_y, main_box_size_z],
                [main_box_center_x - main_box_size_x / 2.0, main_box_center_y, main_box_center_z]
            ),

            # y-Richtung vorne/hinten
            self.create_box(
                "BoxLeft_wall_y_plus",
                [main_box_size_x, wall_t, main_box_size_z],
                [main_box_center_x, main_box_center_y + main_box_size_y / 2.0, main_box_center_z]
            ),
            self.create_box(
                "BoxLeft_wall_y_minus",
                [main_box_size_x, wall_t, main_box_size_z],
                [main_box_center_x, main_box_center_y - main_box_size_y / 2.0, main_box_center_z]
            ),

            # BoxRight Wände (unverändert) 
            # x-Richtung links/rechts
            self.create_box(
                "BoxRight_wall_x_plus",
                [wall_t, right_box_size_y, right_box_size_z],
                [right_box_center_x + right_box_size_x / 2.0, right_box_center_y, right_box_center_z]
            ),
            self.create_box(
                "BoxRight_wall_x_minus",
                [wall_t, right_box_size_y, right_box_size_z],
                [right_box_center_x - right_box_size_x / 2.0, right_box_center_y, right_box_center_z]
            ),

            # y-Richtung vorne/hinten
            self.create_box(
                "BoxRight_wall_y_plus",
                [right_box_size_x, wall_t, right_box_size_z],
                [right_box_center_x, right_box_center_y + right_box_size_y / 2.0, right_box_center_z]
            ),
            self.create_box(
                "BoxRight_wall_y_minus",
                [right_box_size_x, wall_t, right_box_size_z],
                [right_box_center_x, right_box_center_y - right_box_size_y / 2.0, right_box_center_z]
            ),
        ]


def main():
    rclpy.init()
    node = AddCollisionObjects()

    try:
        objects = node.build_objects()

        time.sleep(0.5)

        for round_idx in range(3):
            for obj in objects:
                node.pub.publish(obj)
                node.get_logger().info(f"Published collision object: {obj.id}")

            node.get_logger().info(f"Publish round {round_idx + 1}/3")

            # Events einmal pumpen
            rclpy.spin_once(node, timeout_sec=0.1)

            time.sleep(0.5)

    finally:
        node.get_logger().info("Done. Exiting.")
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()