#!/usr/bin/env python3
"""One plan / one FollowPath per episode, with a latched velocity gate.

State/action callbacks run on a single-threaded executor. The execute coroutine yields
on an rclpy Future so monitoring/cancel callbacks continue without blocking.
An independent reader timestamps odometry and lease delivery without changing task state.
Wall time supervises action waits and sensor delivery, even if /clock freezes.
"""

from copy import deepcopy
import hashlib
import json
from math import cos, hypot, isfinite, sin
from pathlib import Path as FilePath
from time import monotonic
from threading import Lock, Thread

import rclpy
from action_msgs.msg import GoalStatus
from action_msgs.srv import CancelGoal
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import ComputePathToPose, FollowPath, NavigateToPose
from nav_msgs.msg import Odometry, Path
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.serialization import serialize_message
from rclpy.task import Future
from rclpy.time import Time
from std_msgs.msg import Float64, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener

from path_deviation import cross_track_error
from odom_warmup import OdomWarmup

INFRASTRUCTURE_ERROR = 65001


class SimulationLease:
    """Clock wall trừ các khoảng Gazebo pause được chủ môi trường xác nhận.

    Chỉ bật cho simulation có handshake. Heartbeat vẫn dùng monotonic thật:
    không biến clock bị treo hoặc process RL chết thành pause hợp lệ.
    """
    timeout = 0.75

    def __init__(self):
        self.intervals = []
        self.pause_begin = None
        self.anchor = None
        self.received = None
        self.sequence = -1
        self.phase = None
        self.revoked = False

    def update(self, message, wall, sim, *, received_at=None):
        if self.revoked:
            raise ValueError('Simulation lease revoked after infrastructure fault')
        received_at = wall if received_at is None else received_at
        if wall-received_at > self.timeout:
            return False  # A message queued in the main executor cannot renew the lease.
        seq, phase, anchor = message['sequence'], message['phase'], message['sim_s']
        if (not isinstance(seq, int) or isinstance(seq, bool) or seq < self.sequence
                or phase not in ('paused', 'stepping') or not isfinite(anchor)):
            raise ValueError('Invalid/stale simulation lease')
        if seq == self.sequence and phase != self.phase:
            raise ValueError('Simulation phase changed without a new sequence')
        if phase == 'paused':
            if sim < anchor-1e-6:
                return False  # /clock chưa đến; chờ heartbeat tiếp theo, không giả clock.
            if abs(sim-anchor) > 1e-6:
                raise ValueError('Simulation advanced during a paused lease')
            if self.pause_begin is None:
                self.pause_begin = wall
            elif anchor != self.anchor:
                raise ValueError('Paused simulation anchor changed')
            self.anchor = anchor
        elif self.pause_begin is not None:
            self.intervals.append((self.pause_begin, wall))
            self.pause_begin = self.anchor = None
        self.sequence, self.received, self.phase = seq, received_at, phase
        return True

    def active_time(self, wall):
        credit = sum(max(0., min(wall, end)-begin) for begin, end in self.intervals)
        if self.pause_begin is not None:
            credit += max(0., wall-self.pause_begin)
        return wall-credit

    def check(self, wall, sim):
        if self.pause_begin is not None:
            if self.received is None or wall-self.received > self.timeout:
                age = 'unknown' if self.received is None else f'{wall-self.received:.3f}s'
                raise ValueError(f'Paused simulation lease heartbeat expired: age={age}, limit={self.timeout}s')
            if abs(sim-self.anchor) > 1e-6:
                raise ValueError('Simulation advanced without stepping handshake')

    def revoke(self, wall):
        if self.pause_begin is not None:
            self.intervals.append((self.pause_begin, wall))
            self.pause_begin = self.anchor = None
        self.revoked = True


class PoseUnavailableError(ValueError):
    pass


class EpisodeManager(Node):
    # Bound a stalled synchronous advance even if ROS simulation time freezes.
    synchronous_odom_wall_timeout = 3.0

    def __init__(self):
        super().__init__('episode_manager')
        defaults = dict(max_path_deviation=0.20, monitor_rate=20.0, pose_timeout=0.5,
                        odom_warmup_duration=1.0,
                        candidate_timeout=0.5, planning_timeout=15.0, episode_timeout=180.0,
                        stop_timeout=5.0, stop_linear_tolerance=0.02,
                        stop_angular_tolerance=0.05, global_frame='map', base_frame='base_footprint',
                        reference_path_file='', synchronous_simulation=False)
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self.cfg = {name: self.get_parameter(name).value for name in defaults}
        self.saved_reference = None
        if self.cfg['reference_path_file']:
            raw = json.loads(FilePath(self.cfg['reference_path_file']).read_text())
            if raw.get('frame_id') != self.cfg['global_frame'] or len(raw.get('poses', [])) < 2:
                raise ValueError('Saved reference needs >=2 poses in the global frame')
            path = Path()
            path.header.frame_id = raw['frame_id']
            for row in raw['poses']:
                if any(isinstance(row[k], bool) or not isfinite(row[k]) for k in ('x', 'y', 'yaw')):
                    raise ValueError('Non-finite reference pose')
                pose = PoseStamped()
                pose.header.frame_id = raw['frame_id']
                pose.pose.position.x, pose.pose.position.y = float(row['x']), float(row['y'])
                pose.pose.orientation.z = sin(row['yaw']/2)
                pose.pose.orientation.w = cos(row['yaw']/2)
                path.poses.append(pose)
            points = [(p.pose.position.x, p.pose.position.y) for p in path.poses]
            cross_track_error(*points[0], points)
            self.saved_reference = path
        for name, value in self.cfg.items():
            if not isinstance(value, bool) and isinstance(value, (int, float)) and (not isfinite(value) or value <= 0):
                raise ValueError(f'{name} must be finite and positive')
        self.simulation_lease = None
        if self.cfg['synchronous_simulation']:
            if not self.get_parameter('use_sim_time').value:
                raise ValueError('Synchronous lease requires use_sim_time=true')
            self.simulation_lease = SimulationLease()
            self.simulation_ack = self.create_publisher(String, '/episode/simulation_lease_ack', 1)
        self.group = ReentrantCallbackGroup()
        self.odom_warmup = OdomWarmup(self.cfg['odom_warmup_duration'], self.cfg['pose_timeout']/2)
        self.failure_code = 1
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.output = self.create_publisher(Twist, '/cmd_vel', 1)
        self.state_pub = self.create_publisher(String, '/episode/state', latched)
        self.reference_pub = self.create_publisher(Path, '/episode/reference_path', latched)
        self.error_pub = self.create_publisher(Float64, '/episode/path_deviation', 1)
        self.create_subscription(Twist, '/episode/cmd_vel_candidate', self.on_candidate, 1)
        self.create_subscription(PoseStamped, '/goal_pose', self.on_rviz_goal, 1)
        self.create_service(Trigger, '/episode/reset', self.reset)
        self.create_service(Trigger, '/episode/ready', self.ready)
        self.create_service(Trigger, '/episode/cancel', self.cancel_service)
        self.planner = ActionClient(self, ComputePathToPose, '/compute_path_to_pose', callback_group=self.group)
        self.follower = ActionClient(self, FollowPath, '/follow_path', callback_group=self.group)
        self.navigator = ActionServer(
            self, NavigateToPose, '/navigate_to_pose', self.execute,
            goal_callback=self.accept, cancel_callback=self.cancel, callback_group=self.group)
        self.rviz_client = ActionClient(self, NavigateToPose, '/navigate_to_pose', callback_group=self.group)
        self.cancel_client = self.create_client(CancelGoal, '/navigate_to_pose/_action/cancel_goal')
        self.state = 'IDLE'
        self.reason = ''
        self.episode_id = 0
        self.planning_requests = 0
        self.reference = None
        self.points = ()
        self.path_hash = ''
        self.busy = False
        self.child = None
        self.child_pending = False
        self.cancel_sent = False
        self.outer = None
        self.done = None
        self.odom = None
        self.odom_received = self.candidate_received = 0.0
        self._odom_lock = Lock()
        self._latest_odom = None
        self._consumed_odom = None
        self._lease_lock = Lock()
        self._latest_lease = self._consumed_lease = None
        # The reader only caches messages. Lease validation, ACKs, and state
        # changes still run on the main executor.
        self._odom_reader = Node(self.get_name()+'_odom_reader', context=self.context,
                                 use_global_arguments=False)
        self._odom_reader.create_subscription(Odometry, '/odom', self._cache_odometry, 1)
        if self.simulation_lease is not None:
            self._lease_ready = self.create_guard_condition(self._sync_simulation_lease)
            self._odom_reader.create_subscription(String, '/episode/simulation_lease',
                                                  self._cache_simulation_lease, 1)
        self._odom_executor = SingleThreadedExecutor(context=self.context)
        self._odom_executor.add_node(self._odom_reader)
        self._odom_thread = Thread(target=self._spin_odometry, daemon=True)
        self._odom_thread.start()
        self.candidate = Twist()
        self.still_since = None
        self.set_state('IDLE')
        self.timer = self.create_timer(1.0/self.cfg['monitor_rate'], self.tick,
                                       clock=Clock(clock_type=ClockType.STEADY_TIME))

    def set_state(self, state, reason=''):
        self.state, self.reason = state, reason
        message = dict(episode_id=self.episode_id, state=state, reason=reason,
                       planning_requests=self.planning_requests, path_sha256=self.path_hash)
        self.state_pub.publish(String(data=json.dumps(message)))
        self.get_logger().info(json.dumps(message))

    def on_candidate(self, message):
        if all(isfinite(v) for v in (message.linear.x, message.linear.y, message.angular.z)):
            self.candidate, self.candidate_received = message, self.active_time()

    def active_time(self, wall=None):
        wall = monotonic() if wall is None else wall
        lease = getattr(self, 'simulation_lease', None)
        return lease.active_time(wall) if lease is not None else wall

    def _cache_simulation_lease(self, message):
        with self._lease_lock:
            self._latest_lease = (message, monotonic())
        self._lease_ready.trigger()

    def _sync_simulation_lease(self):
        with self._lease_lock:
            latest = self._latest_lease
        if latest is None or latest is self._consumed_lease or self.simulation_lease.revoked:
            return
        self._consumed_lease = latest
        message, received_at = latest
        try:
            raw = json.loads(message.data)
            if raw['episode_id'] != self.episode_id:
                raise ValueError('Simulation lease belongs to another episode')
            if self._odom_reader.count_publishers('/episode/simulation_lease') != 1:
                raise ValueError('Simulation lease must have one owner')
            self._sync_odometry()
            if self.simulation_lease.update(raw, monotonic(), self.get_clock().now().nanoseconds*1e-9,
                                            received_at=received_at):
                self.simulation_ack.publish(String(data=json.dumps(raw)))
        except (KeyError, TypeError, ValueError) as exc:
            self.simulation_lease.revoke(monotonic())
            self.stop('FAILED', str(exc), INFRASTRUCTURE_ERROR)

    def _cache_odometry(self, message):
        with self._odom_lock:
            self._latest_odom = (message, monotonic())

    def _spin_odometry(self):
        try:
            self._odom_executor.spin()
        except ExternalShutdownException:
            pass

    def _sync_odometry(self):
        with self._odom_lock:
            latest = self._latest_odom
        if latest is not None and latest is not self._consumed_odom:
            self._consumed_odom = latest
            self.on_odom(*latest)

    def on_odom(self, message, received_at=None):
        v = message.twist.twist
        if not all(isfinite(x) for x in (v.linear.x, v.linear.y, v.angular.z)):
            self.stop('FAILED', 'Non-finite odometry velocity', INFRASTRUCTURE_ERROR)
            return
        now = self.active_time(received_at)
        stamp = message.header.stamp.sec*1000000000+message.header.stamp.nanosec
        if self.odom_warmup.stamp is not None and stamp < self.odom_warmup.stamp:
            self.stop('FAILED', 'Odometry clock moved backwards', INFRASTRUCTURE_ERROR)
        if self.odom_warmup.observe(now, stamp):
            self.odom, self.odom_received = message, now

    def odometry_timeout_reason(self, now):
        if self.odom is None:
            return 'Odometry delivery timeout: no valid sample'
        limit = self.cfg['pose_timeout']
        delivery_age = now-self.odom_received
        lease = self.simulation_lease
        if lease is None or lease.phase is None or lease.revoked:
            if delivery_age > limit:
                return f'Odometry delivery timeout: active wall age={delivery_age:.3f}s > {limit}s'
            return None

        # /odom is produced by physics time. A slow, bounded Gazebo step
        # can take longer in wall time than the simulated odometry limit.
        stamp = Time.from_msg(self.odom.header.stamp).nanoseconds
        source_age = (self.get_clock().now().nanoseconds-stamp)*1e-9
        if source_age > limit or source_age < -0.1:
            return f'Odometry delivery timeout: invalid simulation source age={source_age:.3f}s'
        if delivery_age > self.synchronous_odom_wall_timeout:
            return f'Odometry delivery timeout: synchronous active wall age={delivery_age:.3f}s'
        return None

    def stopped(self):
        self._sync_odometry()
        if self.odometry_timeout_reason(self.active_time()) is not None:
            return False
        v = self.odom.twist.twist
        return (hypot(v.linear.x, v.linear.y) <= self.cfg['stop_linear_tolerance']
                and abs(v.angular.z) <= self.cfg['stop_angular_tolerance'])

    def position(self):
        transform = self.tf.lookup_transform(self.cfg['global_frame'], self.cfg['base_frame'], Time())
        stamp = Time.from_msg(transform.header.stamp).nanoseconds
        age = (self.get_clock().now().nanoseconds-stamp)*1e-9
        if age < -0.1 or age > self.cfg['pose_timeout']:
            raise PoseUnavailableError(f'Stale or future robot TF: age={age:.3f}s')
        p = transform.transform.translation
        if not all(isfinite(v) for v in (p.x, p.y)):
            raise PoseUnavailableError('Non-finite robot TF')
        return transform

    def accept(self, request):
        if self.busy or self.state != 'IDLE' or request.behavior_tree:
            return GoalResponse.REJECT
        pose = request.pose
        q = pose.pose.orientation
        if (pose.header.frame_id != self.cfg['global_frame']
                or not all(isfinite(v) for v in (pose.pose.position.x, pose.pose.position.y, q.x, q.y, q.z, q.w))
                or abs(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w-1.0) > 0.01):
            return GoalResponse.REJECT
        reason = self.readiness_reason()
        if reason:
            self.get_logger().warning(f'Goal rejected: {reason}')
            return GoalResponse.REJECT
        self.busy = True  # Reserve before the execute callback can yield.
        return GoalResponse.ACCEPT

    def readiness_reason(self):
        if self.busy or self.state != 'IDLE':
            return 'Episode is not IDLE'
        if not self.planner.server_is_ready() or not self.follower.server_is_ready():
            return 'Planner/controller action servers not ready'
        if not self.stopped():
            return 'Odometry not fresh or robot not stopped'
        if not self.odom_warmup.ready(self.active_time()):
            return 'Waiting for continuous advancing odometry stream'
        if self.count_publishers('/cmd_vel') != 1:
            return 'Another /cmd_vel publisher exists'
        try:
            self.position()
        except (TransformException, ValueError) as exc:
            return str(exc)
        return ''

    def ready(self, request, response):
        reason = self.readiness_reason()
        response.success = not reason
        response.message = reason or 'Ready: fresh pose/odometry, stopped, action servers available'
        return response

    async def execute(self, handle):
        self.outer, self.done = handle, Future()
        self.episode_id += 1
        self.planning_requests = 0 if self.saved_reference is not None else 1
        self.failure_code = 1
        self.reference, self.points, self.path_hash = None, (), ''
        self.candidate_received = 0.0
        self.started = self.active_time()
        self.set_state('PLANNING')
        goal = ComputePathToPose.Goal()
        goal.goal, goal.planner_id = handle.request.pose, 'GridBased'
        goal.use_start = False
        if self.saved_reference is None:
            self.send_child(self.planner, goal, 'PLANNING')
        else:
            try:
                first, last = self.saved_reference.poses[0].pose, self.saved_reference.poses[-1].pose
                position = self.position().transform.translation
                if hypot(position.x-first.position.x, position.y-first.position.y) > self.cfg['max_path_deviation']:
                    raise ValueError('Robot is too far from saved reference start')
                target = handle.request.pose.pose
                if (hypot(target.position.x-last.position.x, target.position.y-last.position.y) > 0.001
                        or abs(sum(getattr(target.orientation, k)*getattr(last.orientation, k)
                                   for k in ('x', 'y', 'z', 'w'))) < 0.9999):
                    raise ValueError('Requested goal differs from saved reference endpoint')
                self.follow_reference(deepcopy(self.saved_reference))
            except (TransformException, PoseUnavailableError) as exc:
                self.stop('FAILED', str(exc), INFRASTRUCTURE_ERROR)
            except Exception as exc:
                self.stop('FAILED', str(exc))
        outcome, reason = await self.done
        result = NavigateToPose.Result()
        result.error_code = 0 if outcome == 'SUCCEEDED' else self.failure_code
        result.error_msg = reason
        if outcome == 'SUCCEEDED':
            handle.succeed()
        elif outcome == 'CANCELED' and handle.is_cancel_requested:
            handle.canceled()
        else:
            handle.abort()
        self.outer = None
        return result

    def send_child(self, client, goal, phase):
        self.child_pending, self.cancel_sent = True, False
        future = client.send_goal_async(goal)
        future.add_done_callback(lambda f: self.child_accepted(f, phase))

    def child_accepted(self, future, phase):
        try:
            self.child = future.result()
            if not self.child.accepted:
                self.child_pending = False
                self.stop('FAILED', f'{phase} action rejected')
                return
            self.child.get_result_async().add_done_callback(lambda f: self.child_result(f, phase))
            if self.state != phase:
                self.cancel_child()  # Includes late acceptance after cancellation/timeout.
        except Exception as exc:
            self.child_pending = False
            self.stop('FAILED', f'{phase} action error: {exc}')

    def child_result(self, future, phase):
        self.child_pending, self.child = False, None
        try:
            wrapped = future.result()
            if self.state != phase:
                return
            if wrapped.status != GoalStatus.STATUS_SUCCEEDED or wrapped.result.error_code != 0:
                self.stop('FAILED', f'{phase}: {wrapped.result.error_msg or wrapped.status}')
                return
            if phase == 'PLANNING':
                path = deepcopy(wrapped.result.path)
                if path.header.frame_id != self.cfg['global_frame'] or not path.poses:
                    raise ValueError('Planner returned empty path or wrong frame')
                if any(p.header.frame_id not in ('', path.header.frame_id) for p in path.poses):
                    raise ValueError('Mixed frames in reference path')
                self.follow_reference(path)
            else:
                self.check_deviation()  # Deviation failure takes priority over success.
                self.stop('SUCCEEDED', 'Original path completed')
        except (TransformException, PoseUnavailableError) as exc:
            self.stop('FAILED', str(exc), INFRASTRUCTURE_ERROR)
        except Exception as exc:
            self.stop('FAILED', str(exc))

    def follow_reference(self, path):
        self.points = tuple((p.pose.position.x, p.pose.position.y) for p in path.poses)
        cross_track_error(*self.points[0], self.points)
        self.reference = path
        self.path_hash = hashlib.sha256(serialize_message(path)).hexdigest()
        self.reference_pub.publish(path)
        goal = FollowPath.Goal()
        goal.path = deepcopy(path)
        goal.controller_id, goal.goal_checker_id = 'FollowPath', 'general_goal_checker'
        goal.progress_checker_id = 'progress_checker'
        self.check_deviation()
        self.set_state('FOLLOWING')
        self.send_child(self.follower, goal, 'FOLLOWING')

    def check_deviation(self):
        transform = self.position()
        p = transform.transform.translation
        error = cross_track_error(p.x, p.y, self.points)
        self.error_pub.publish(Float64(data=error))
        if error > self.cfg['max_path_deviation']:
            raise ValueError(f'Path deviation {error:.3f} m > {self.cfg["max_path_deviation"]:.3f} m')
        return transform

    def cancel_child(self):
        if self.child and self.child.accepted and not self.cancel_sent:
            self.cancel_sent = True
            self.child.cancel_goal_async()

    def stop(self, outcome, reason, error_code=1):
        if self.state not in ('PLANNING', 'FOLLOWING'):
            return
        self.outcome = outcome
        self.failure_code = error_code
        self.stop_started, self.still_since = self.active_time(), None
        self.set_state('STOPPING', reason)
        self.output.publish(Twist())
        self.cancel_child()

    def cancel(self, handle):
        # A cancel request can arrive before execute() initializes the child.
        self.stop('CANCELED', 'Canceled by user')
        return CancelResponse.ACCEPT

    def cancel_service(self, request, response):
        response.success = self.state in ('PLANNING', 'FOLLOWING')
        if response.success:
            self.stop('CANCELED', 'Canceled via /episode/cancel')
            cancel = CancelGoal.Request()
            cancel.goal_info.goal_id = self.outer.goal_id
            self.cancel_client.call_async(cancel)
        response.message = self.state
        return response

    def reset(self, request, response):
        response.success = (self.state in ('SUCCEEDED', 'FAILED', 'CANCELED')
                            and not self.child_pending and self.outer is None and self.stopped())
        if response.success:
            self.busy = False
            self.set_state('IDLE', 'Reset; robot pose and map unchanged')
        response.message = self.state if response.success else 'Reset refused: action or robot not stopped'
        return response

    def on_rviz_goal(self, pose):
        goal = NavigateToPose.Goal()
        goal.pose = pose
        if self.rviz_client.server_is_ready():
            self.rviz_client.send_goal_async(goal).add_done_callback(self.rviz_accepted)

    def rviz_accepted(self, future):
        if not future.result().accepted:
            self.get_logger().warning('RViz goal rejected; check readiness and /episode/reset')

    def tick(self):
        self._sync_odometry()
        output = Twist()
        if self.simulation_lease is not None:
            self._sync_simulation_lease()
            try:
                self.simulation_lease.check(monotonic(), self.get_clock().now().nanoseconds*1e-9)
            except ValueError as exc:
                self.simulation_lease.revoke(monotonic())
                self.stop('FAILED', str(exc), INFRASTRUCTURE_ERROR)
        now = self.active_time()
        if self.state in ('PLANNING', 'FOLLOWING'):
            if self.outer and self.outer.is_cancel_requested:
                self.stop('CANCELED', 'Canceled by user')
            elif now-self.started > self.cfg['episode_timeout']:
                self.stop('FAILED', 'Episode timeout')
            elif self.state == 'PLANNING' and now-self.started > self.cfg['planning_timeout']:
                self.stop('FAILED', 'Planning timeout; no retry')
            elif odom_error := self.odometry_timeout_reason(now):
                self.stop('FAILED', odom_error, INFRASTRUCTURE_ERROR)
        if self.state == 'FOLLOWING':
            try:
                transform = self.check_deviation()
                if now-self.candidate_received <= self.cfg['candidate_timeout']:
                    output = self.candidate
                feedback = NavigateToPose.Feedback()
                feedback.current_pose.header = transform.header
                feedback.current_pose.pose.position.x = transform.transform.translation.x
                feedback.current_pose.pose.position.y = transform.transform.translation.y
                feedback.current_pose.pose.orientation = transform.transform.rotation
                feedback.distance_remaining = hypot(
                    self.points[-1][0]-transform.transform.translation.x,
                    self.points[-1][1]-transform.transform.translation.y)
                self.outer.publish_feedback(feedback)
            except (TransformException, PoseUnavailableError) as exc:
                self.stop('FAILED', str(exc), INFRASTRUCTURE_ERROR)
                output = Twist()
            except ValueError as exc:
                self.stop('FAILED', str(exc))
                output = Twist()
        self.output.publish(output)
        if self.state == 'STOPPING':
            if self.stopped():
                self.still_since = self.still_since or now
            else:
                self.still_since = None
            settled = self.still_since is not None and now-self.still_since >= 0.2
            if settled and not self.child_pending:
                self.finish(self.outcome, self.reason)
            elif now-self.stop_started > self.cfg['stop_timeout']:
                self.finish('FAILED', self.reason + '; stop/action completion not confirmed')

    def finish(self, outcome, reason):
        self.set_state(outcome, reason)
        if self.done is not None and not self.done.done():
            self.done.set_result((outcome, reason))

    def destroy_node(self):
        self._odom_executor.shutdown(timeout_sec=2.0)
        self._odom_thread.join(timeout=2.0)
        self._odom_reader.destroy_node()
        return super().destroy_node()


def main():
    rclpy.init()
    node = EpisodeManager()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.output.publish(Twist())
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
