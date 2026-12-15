#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AFS Therapist node.

The central "therapist" node: triggered by the family members' conversation, it
requests and collects each member's subjective evaluation (FACES IV), receives the
result (through Evaluator/Optimizer), and generates the plot image, logs to CSV, and
appends the target to the history file.

Visualization and file-logging logic that doesn't depend on ROS2 is handled by
`faces_plotter.FacesReportGenerator`; this file only handles ROS2 publish/subscribe
(the communication layer) and managing how the session moves forward.

Beginner's guide — one evaluation cycle, step by step:
  1. A family member publishes `afs_trigger_evaluation`; `trigger_callback`
     asks every member for their own subjective rating (`afs_request_member_evaluation`).
  2. `member_evaluation_callback` collects each member's answer. Once everyone
     has answered, it hands the combined results to the Evaluator node.
  3. The Evaluator and Optimizer nodes (separate files) turn those ratings
     into scores and a next-session target, then publish the result back here.
  4. `evaluator_result_callback` receives that result, saves it (CSV + JSON
     trajectory file), draws the new plot, and publishes `afs_evaluation_complete`
     so the family members know they can resume the conversation.
"""

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import sys
import os
import json
import threading
import csv
import io
import datetime
import uuid
import time
import shutil
from afs_interfaces.srv import TTSService
from afs_family.dialogue_generation import PERSONALITY_PROFILES, get_family_profile_id
from rclpy.executors import MultiThreadedExecutor, SingleThreadedExecutor
from ament_index_python.packages import get_package_share_directory

from afs_therapist.faces_plotter import FacesReportGenerator
from afs_therapist.gradient_optimizer import sample_random_target

# Constants
HOME = os.path.expanduser("~")
DB_DIR = os.path.join(HOME, "afs/src/afs_database")

try:
    SHARE_DIR = get_package_share_directory('afs_config')
    SAVE_DIR = os.path.join(SHARE_DIR, 'config')
except Exception:
    SAVE_DIR = os.path.join(os.path.dirname(DB_DIR), "afs_config/config")

os.makedirs(DB_DIR, exist_ok=True)

HISTORY_FILE = os.path.join(DB_DIR, "conversation_history.txt")
CONFIG_FILE = os.path.join(SAVE_DIR, "config.json")


class TTSClient:
    """Thin client wrapper that calls the TTS service (`afs_speak_text`) without waiting for a reply."""

    def __init__(self, node_name):
        self.node = Node(f'afs_tts_client_{node_name}')
        self.cli = self.node.create_client(TTSService, 'afs_speak_text')
        while not self.cli.wait_for_service(timeout_sec=3.0):
            self.node.get_logger().info('Waiting for afs_speak_text service...')
        self.exec = SingleThreadedExecutor()
        self.exec.add_node(self.node)
        t = threading.Thread(target=self.exec.spin, daemon=True)
        t.start()

    def speak(self, text: str, delay: float = 0.0):
        req = TTSService.Request()
        req.text = text
        req.delay = delay
        self.cli.call_async(req)


class AFSTherapist(Node):
    """ROS2 node that issues evaluation requests as the conversation progresses and visualizes/logs the results."""

    def __init__(self):
        super().__init__('afs_therapist')
        self.role = "therapist"
        self.tts = TTSClient(node_name=self.role)
        self.archival_lock = threading.Lock()

        self.TRAJECTORY_FILE = os.path.join(DB_DIR, "evaluation_trajectory.json")
        self.OMEGA_1 = 0.1
        self.OMEGA_2 = 0.1
        self.OMEGA_3 = 0.05  # Suppress center pull
        self.LEARNING_RATE_SCALING = 0.005  # Increased for faster progression
        self.turns_per_step = 10
        self.target_selection_mode = "gradient_descent"
        self.random_target_min_step = 5.0
        self.random_target_max_step = 15.0
        self.family_config = []
        self.session_id = f"session_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"

        self.member_results = {}  # {step_id: {role: results}}
        self.processed_steps = set()
        self.active_evaluation_step_id = None
        self.evaluation_phase = None
        self.evaluation_deadline = 0.0
        self.member_evaluation_timeout_seconds = 150.0
        self.evaluation_result_timeout_seconds = 30.0

        # Item-number to subscale mapping (unused in this node currently, kept for compatibility with the original implementation)
        self.scales = {
            "Balanced Cohesion": [1, 7, 13, 19, 25, 31, 37],
            "Balanced Flexibility": [2, 8, 14, 20, 26, 32, 38],
            "Disengaged": [3, 9, 15, 21, 27, 33, 39],
            "Enmeshed": [4, 10, 16, 22, 28, 34, 40],
            "Rigid": [5, 11, 17, 23, 29, 35, 41],
            "Chaotic": [6, 12, 18, 24, 30, 36, 42],
            "Communication": list(range(43, 53)),
            "Satisfaction": list(range(53, 63)),
        }

        self._load_config()
        self.family_id = get_family_profile_id(self.family_config)

        # --- Logic layer (no rclpy dependency: plot generation, CSV logging, clinical tables) ---
        self.report = FacesReportGenerator(logger=self.get_logger(), db_dir=DB_DIR)
        self.report.export_family_profile_csv(
            os.path.join(DB_DIR, "family_profiles.csv"), self.family_id,
            self.family_config,
            {role: PERSONALITY_PROFILES.get(role, "") for role in self.family_config},
        )

        # --- ROS2 communication setup ---
        self.create_subscription(String, 'afs_family_actions', self.family_actions_callback, 10)
        self.create_subscription(String, 'afs_user_intervention', self.user_intervention_callback, 10)
        self.create_subscription(String, 'afs_trigger_evaluation', self.trigger_callback, 10)
        self.create_subscription(String, 'afs_member_evaluation_results', self.member_evaluation_callback, 10)
        self.create_subscription(String, 'afs_evaluator_results', self.evaluator_result_callback, 10)

        self.family_publisher = self.create_publisher(String, 'afs_family_actions', 10)
        self.request_eval_pub = self.create_publisher(String, 'afs_request_member_evaluation', 10)
        self.evaluator_req_pub = self.create_publisher(String, 'afs_evaluator_request', 10)
        self.complete_pub = self.create_publisher(String, 'afs_evaluation_complete', 10)
        self.plot_pub = self.create_publisher(String, 'afs_faces_plot_updated', 10)
        self.create_timer(5.0, self._evaluation_watchdog)

        self.init_plot()
        self.get_logger().info("AFS Therapist Node Started.")

    def destroy_node(self):
        super().destroy_node()

    def _load_trajectory(self) -> list:
        """Load the saved trajectory list from `TRAJECTORY_FILE`, or return an empty list if it doesn't exist yet."""
        traj = []
        if os.path.exists(self.TRAJECTORY_FILE):
            try:
                with open(self.TRAJECTORY_FILE, 'r') as f:
                    traj = json.load(f)
            except Exception:
                pass
        return traj

    def _empty_member_scores(self) -> dict:
        """Return an empty score dict for every configured family member.

        Used at session start so member panels are visible immediately.
        """
        return {
            role.lower(): {"x": None, "y": None}
            for role in self.family_config
        }

    def init_plot(self):
        """On startup, show the existing trajectory if one exists, otherwise plot the initial coordinates."""
        # Notify viewer to clear state first
        reset_msg = String()
        reset_msg.data = "RESET"
        self.plot_pub.publish(reset_msg)

        traj = self._load_trajectory()
        if traj:
            last = traj[-1]
            if (self.target_selection_mode == "random"
                    and last.get("target_selection_mode") != "random"):
                current_x = last.get("result_x", last.get("x", self.initial_coords.get("x", 8.0)))
                current_y = last.get("result_y", last.get("y", self.initial_coords.get("y", 8.0)))
                last["target_x"], last["target_y"] = sample_random_target(
                    current_x, current_y, self.random_target_min_step, self.random_target_max_step
                )
                last["target_selection_mode"] = "random"
                with open(self.TRAJECTORY_FILE, "w", encoding="utf-8") as f:
                    json.dump(traj, f, ensure_ascii=False, indent=2)
            x = last.get("result_x", last.get("x", 8.0))
            y = last.get("result_y", last.get("y", 8.0))
            tx = last.get("target_x")
            ty = last.get("target_y")
            member_scores = last.get("member_scores") or self._empty_member_scores()
            self._generate_and_publish_plot(
                x, y, 1.0, 1.0, 1.0, traj, tx=tx, ty=ty, member_scores=member_scores
            )
        else:
            # Choose and persist the initial segment's goal for a fresh run.
            s0_x = self.initial_coords.get("x", 8.0)
            s0_y = self.initial_coords.get("y", 8.0)
            if self.target_selection_mode == "random":
                tx, ty = sample_random_target(
                    s0_x, s0_y, self.random_target_min_step, self.random_target_max_step
                )
            else:
                tx, ty = s0_x, s0_y
            traj = [{
                "step": "S0", "result_x": s0_x, "result_y": s0_y,
                "target_x": tx, "target_y": ty,
                "target_selection_mode": self.target_selection_mode,
            }]
            with open(self.TRAJECTORY_FILE, "w", encoding="utf-8") as f:
                json.dump(traj, f, ensure_ascii=False, indent=2)
            self._generate_and_publish_plot(
                s0_x, s0_y, 1.0, 1.0, 1.0,
                traj, tx=tx, ty=ty,
                member_scores=self._empty_member_scores()
            )

    def _generate_and_publish_plot(self, x, y, coh_ratio, flex_ratio, tot_ratio, trajectory=None, tx=None, ty=None, member_scores=None):
        """Generate the plot image using the logic layer, and publish its path to the viewer only on success."""
        save_path = self.report.generate_plot(
            x, y, coh_ratio, flex_ratio, tot_ratio, trajectory, tx=tx, ty=ty, member_scores=member_scores
        )
        if save_path:
            self.plot_pub.publish(String(data=save_path))

    def _load_config(self):
        try:
            if os.path.exists(CONFIG_FILE):
                with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
                    config = json.load(f)
                    self.family_config = config.get("family_config", [])
                    self.initial_coords = config.get("initial_coords", {"x": 8.0, "y": 8.0})
                    self.turns_per_step = int(config.get("turns_per_step", 10))
                    self.target_selection_mode = config.get("target_selection_mode", "gradient_descent")
                    self.random_target_min_step = float(config.get("random_target_min_step", 5.0))
                    self.random_target_max_step = float(config.get("random_target_max_step", 15.0))
                    self.member_evaluation_timeout_seconds = float(
                        config.get("member_evaluation_timeout_seconds", self.member_evaluation_timeout_seconds)
                    )
                    self.evaluation_result_timeout_seconds = float(
                        config.get("evaluation_result_timeout_seconds", self.evaluation_result_timeout_seconds)
                    )
        except Exception:
            pass

    def trigger_callback(self, msg: String):
        """Start collecting member evaluations when a conversation step boundary (afs_trigger_evaluation) is reached."""
        step_id = msg.data
        if step_id in self.processed_steps:
            return
        if self.active_evaluation_step_id == step_id:
            return
        if self.active_evaluation_step_id is not None:
            self.get_logger().warning(
                f"Ignoring evaluation trigger for {step_id}; {self.active_evaluation_step_id} is still active."
            )
            return

        self.active_evaluation_step_id = step_id
        self.evaluation_phase = "collecting_members"
        self.evaluation_deadline = time.monotonic() + self.member_evaluation_timeout_seconds
        self.member_results[step_id] = {}
        self.request_eval_pub.publish(String(data=step_id))

    def member_evaluation_callback(self, msg: String):
        """Gather each member's evaluation, and once everyone has answered, hand the results to the Evaluator node."""
        try:
            data = json.loads(msg.data)
            step_id, role, results = data.get("step_id"), data.get("role"), data.get("results")
            if (
                step_id != self.active_evaluation_step_id
                or self.evaluation_phase != "collecting_members"
                or str(role).lower() not in [str(member).lower() for member in self.family_config]
            ):
                return
            if step_id and role:
                if not isinstance(results, dict):
                    results = {}
                self.member_results[step_id][role.lower()] = results

                received = len(self.member_results[step_id])
                total = len(self.family_config)

                if received >= total:
                    self._submit_evaluation_to_calculator(step_id)
        except Exception as e:
            self.get_logger().error(f"Error in evaluation aggregation: {e}")

    def _submit_evaluation_to_calculator(self, step_id: str):
        """Submit complete or timeout-filled member ratings and bound the final result wait."""
        if step_id != self.active_evaluation_step_id:
            return
        for role in self.family_config:
            raw = self.member_results[step_id].get(role.lower(), {})
            normalized = {}
            for item in range(1, 63):
                value = raw.get(str(item), 3.0) if isinstance(raw, dict) else 3.0
                if isinstance(value, dict):
                    value = value.get("rating", 3.0)
                try:
                    value = float(value)
                    if not 1.0 <= value <= 5.0:
                        value = 3.0
                except (TypeError, ValueError):
                    value = 3.0
                normalized[str(item)] = value
            self.member_results[step_id][role.lower()] = normalized
        self.evaluation_phase = "calculating"
        self.evaluation_deadline = time.monotonic() + self.evaluation_result_timeout_seconds
        req = {"step_id": step_id, "results": self.member_results[step_id]}
        self.evaluator_req_pub.publish(String(data=json.dumps(req)))

    def _evaluation_watchdog(self):
        """Fill missing member ratings or release the family if local evaluation stalls."""
        step_id = self.active_evaluation_step_id
        if not step_id or time.monotonic() < self.evaluation_deadline:
            return

        if self.evaluation_phase == "collecting_members":
            missing = [
                role for role in self.family_config
                if role.lower() not in self.member_results.get(step_id, {})
            ]
            self.get_logger().warning(
                f"Evaluation {step_id} timed out waiting for {missing}; using neutral ratings for missing members."
            )
            self._submit_evaluation_to_calculator(step_id)
        elif self.evaluation_phase == "calculating":
            self.get_logger().error(
                f"Evaluation {step_id} produced no final result before timeout; resuming with the previous target."
            )
            self._finish_evaluation(step_id)

    def _finish_evaluation(self, step_id: str):
        """Mark a step complete and always release the family-member wait state."""
        if step_id != self.active_evaluation_step_id:
            return
        self.processed_steps.add(step_id)
        try:
            self.complete_pub.publish(String(data=step_id))
        finally:
            self.active_evaluation_step_id = None
            self.evaluation_phase = None
            self.evaluation_deadline = 0.0

    def evaluator_result_callback(self, msg: String):
        """Receive the final result computed by Evaluator/Optimizer and log, visualize, and announce session completion."""
        try:
            data = json.loads(msg.data)
            step_id = data.get("step_id")
            if (
                not step_id
                or step_id in self.processed_steps
                or step_id != self.active_evaluation_step_id
                or self.evaluation_phase != "calculating"
            ):
                return
            x, y = data.get("x"), data.get("y")
            tx, ty = data.get("tx"), data.get("ty")
            pcts = data.get("pcts")
            coh_ratio = data.get("coh_ratio")
            flex_ratio = data.get("flex_ratio")
            tot_ratio = data.get("tot_ratio")
            mean_ratings = data.get("mean_ratings")
            target_scores = data.get("target_scores")
            next_target_mode = data.get("target_selection_mode", self.target_selection_mode)
            member_scores = data.get("member_scores", {})

            # Clinical Labeling Logic
            def get_label(val, labels):
                if val <= 15:
                    return labels[0]
                if val <= 35:
                    return labels[1]
                if val <= 65:
                    return labels[2]
                if val <= 85:
                    return labels[3]
                return labels[4]

            coh_label = get_label(x, ["Disengaged", "Somewhat Connected", "Connected", "Very Connected", "Enmeshed"])
            flex_label = get_label(y, ["Rigid", "Somewhat Flexible", "Flexible", "Very Flexible", "Chaotic"])
            family_type = f"{coh_label}-{flex_label}"

            self.get_logger().info(f"[{self.role}] Current Family Type: {family_type} at ({x:.1f}, {y:.1f})")
            details = self.report.get_detailed_behavior(x, y)
            if details:
                self.get_logger().info(f"[{self.role}] Clinical Behavioral Descriptions:\n{details}")

            # Log individual member coordinates for debugging/research
            for role, score in member_scores.items():
                member_x = score.get("x")
                member_y = score.get("y")
                if member_x is not None and member_y is not None:
                    self.get_logger().info(
                        f"[{role}] Individual FACES IV: ({float(member_x):.1f}, {float(member_y):.1f})"
                    )

            # Trajectory update
            traj = self._load_trajectory()

            if not traj:
                traj.append({"step": "S0", "target_x": self.initial_coords.get("x", 8.0), "target_y": self.initial_coords.get("y", 8.0)})

            previous = traj[-1]
            state_before_x = previous.get("result_x", previous.get("target_x", self.initial_coords.get("x", 8.0)))
            state_before_y = previous.get("result_y", previous.get("target_y", self.initial_coords.get("y", 8.0)))
            segment_target_x = previous.get("target_x", self.initial_coords.get("x", 8.0))
            segment_target_y = previous.get("target_y", self.initial_coords.get("y", 8.0))
            segment_target_mode = previous.get("target_selection_mode", self.target_selection_mode)
            try:
                completed_step = int(str(step_id).lstrip("S")) - 1
            except (TypeError, ValueError):
                completed_step = 0
            turn_start = completed_step * self.turns_per_step + 1
            turn_end = (completed_step + 1) * self.turns_per_step
            conversation_step = f"S{completed_step}"
            self.report.update_history_with_targets(
                HISTORY_FILE, target_scores, tx, ty,
                step_id=step_id, result_x=x, result_y=y,
                state_before_x=state_before_x, state_before_y=state_before_y,
                segment_target_x=segment_target_x, segment_target_y=segment_target_y,
                target_selection_mode=segment_target_mode,
                next_target_selection_mode=next_target_mode,
                conversation_turns=f"{conversation_step}_T{turn_start}..{conversation_step}_T{turn_end}",
            )
            self.report.export_training_csv(
                HISTORY_FILE, os.path.join(DB_DIR, "training_data.csv"),
                self.family_id, self.session_id, self.initial_coords,
            )

            traj.append({
                "step": step_id,
                "result_x": x,
                "result_y": y,
                "target_x": tx,
                "target_y": ty,
                "target_selection_mode": next_target_mode,
                "member_scores": member_scores
            })
            with open(self.TRAJECTORY_FILE, 'w') as f:
                json.dump(traj, f)

            # Logging
            self.report.log_evaluation_to_csv(
                step_id, self.member_results[step_id], mean_ratings, pcts,
                x, y, tx, ty, coh_ratio, flex_ratio, tot_ratio, target_scores,
                target_selection_mode=next_target_mode,
            )

            self.get_logger().info(f"FACES IV Succeeded: Result({x:.1f}, {y:.1f}), Target({tx:.1f}, {ty:.1f})")
            self._generate_and_publish_plot(x, y, coh_ratio, flex_ratio, tot_ratio, traj, tx=tx, ty=ty, member_scores=member_scores)

            # Finalize step
            self._finish_evaluation(step_id)

        except Exception as e:
            import traceback
            self.get_logger().error(f"Error processing evaluator results: {e}\n{traceback.format_exc()}")
            step_id = locals().get("step_id")
            if step_id:
                self._finish_evaluation(step_id)

    def family_actions_callback(self, msg: String):
        pass

    def user_intervention_callback(self, msg: String):
        pass


def main():
    rclpy.init()
    node = AFSTherapist()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        print("KeyboardInterrupt received, initiating shutdown...")
    except Exception as e:
        print(f"Unexpected error in spin: {e}")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
