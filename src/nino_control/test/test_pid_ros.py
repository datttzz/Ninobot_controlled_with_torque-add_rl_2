"""Vận tốc đo tạo D có dấu hãm; Kd=0 giữ phép tính PI hiện tại."""
from math import isclose
import rclpy
from geometry_msgs.msg import Twist
from sensor_msgs.msg import JointState
from nino_control.effort_drive import EffortDrive


def test_pid_uses_measurement_derivative_and_preserves_limits():
    rclpy.init(args=['--ros-args', '-p', 'velocity_kd:=0.01',
                    '-p', 'derivative_filter_seconds:=0.05'], domain_id=85)
    node = EffortDrive()
    try:
        origin = node.get_clock().now().nanoseconds-20000000
        def joint(v, ns):
            message = JointState(name=[node.left_joint, node.right_joint], velocity=[v, v])
            stamp = origin + ns
            message.header.stamp.sec, message.header.stamp.nanosec = divmod(stamp, 1000000000)
            node._joint_state_callback(message)
        joint(0.0, 0)
        joint(0.1, 10000000)
        assert isclose(node.derivatives[0].value, 10/6, rel_tol=1e-6)
        command = Twist()
        command.linear.x = 0.1
        node._cmd_vel_callback(command)
        old = node.derivatives[0].value
        command.linear.x = 0.2
        node._cmd_vel_callback(command)
        assert node.derivatives[0].value == old  # Không derivative kick khi đổi setpoint.
        node.last_control_ns = node.get_clock().now().nanoseconds-10000000
        node._control_update()
        assert all(abs(v) <= node.max_velocity_torque for v in node.applied_effort)
        assert all(abs(v) <= 0.12 for v in node.applied_effort)  # Giữ slew limiter 10 Nm/s.
        node._cmd_vel_callback(Twist())
        assert all(d.previous is None and d.value == 0 for d in node.derivatives)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_default_pi_arithmetic_is_unchanged():
    rclpy.init(domain_id=85)
    node = EffortDrive()
    try:
        assert node.kd == 0
        message=JointState(name=[node.left_joint,node.right_joint],velocity=[0.,0.])
        message.header.stamp=node.get_clock().now().to_msg()
        node._joint_state_callback(message)
        node.max_effort_rate = 1e6  # Cô lập công thức PI trong kiểm thử này.
        command = Twist()
        command.linear.x = 0.1
        node._cmd_vel_callback(command)
        node._control_update()
        for target, integral, output in zip(node.target_velocity, node.error_integral, node.applied_effort):
            assert output == node.kp*target + node.ki*integral
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_pid_resets_integral_and_filter_for_invalid_or_old_measurement():
    rclpy.init(args=['--ros-args','-p','velocity_kd:=0.001'],domain_id=85)
    node=EffortDrive()
    try:
        def message(v,offset):
            m=JointState(name=[node.left_joint,node.right_joint],velocity=[v,v])
            ns=node.get_clock().now().nanoseconds+int(offset*1e9)
            m.header.stamp.sec,m.header.stamp.nanosec=divmod(ns,1000000000)
            return m
        node._joint_state_callback(message(1.,-.02))
        node.error_integral=[1.,1.]
        node._joint_state_callback(message(float('nan'),-.01))
        assert node.error_integral==[0.,0.]
        assert all(d.previous is None and d.value==0 for d in node.derivatives)
        assert not node.have_wheel_state
        node.error_integral=[1.,1.]
        node._joint_state_callback(message(1.,-1.))
        assert node.error_integral==[0.,0.] and not node.have_wheel_state
        node._joint_state_callback(message(1.,-.02))
        node.error_integral=[1.,1.]
        node._joint_state_callback(message(1.,-.1)) # Backwards stamp, though wall age < 0.25s.
        assert node.error_integral==[0.,0.] and not node.have_wheel_state
    finally:
        node.destroy_node();rclpy.shutdown()


def test_conditional_anti_windup_halts_integral_under_saturation_and_unwinds():
    from time import monotonic
    rclpy.init(args=['--ros-args', '-p', 'enable_residual:=true'], domain_id=85)
    node = EffortDrive()
    try:
        message = JointState(name=[node.left_joint, node.right_joint], velocity=[0.0, 0.0])
        message.header.stamp = node.get_clock().now().to_msg()
        node._joint_state_callback(message)
        node.max_effort_rate = 1e6
        node.residual.set_following(True)
        node.residual.update([0.3, 0.3], monotonic())
        cmd = Twist()
        cmd.linear.x = 0.75
        node._cmd_vel_callback(cmd)
        # Drive target_velocity high enough that kp*error + residual > max_velocity_torque (2.0).
        node.target_velocity = [6.5, 6.5]
        node.error_integral = [1.0, 1.0]
        node.last_control_ns = node.get_clock().now().nanoseconds - 10000000
        node._control_update()
        # Saturated positively with positive error -> integral must NOT wind up beyond 1.0.
        assert node.error_integral == [1.0, 1.0]
        # Now reverse error (wheel faster than target) -> integral must unwind immediately.
        message.velocity = [10.0, 10.0]
        message.header.stamp = node.get_clock().now().to_msg()
        node._joint_state_callback(message)
        node.last_control_ns = node.get_clock().now().nanoseconds - 10000000
        node._control_update()
        assert all(v < 1.0 for v in node.error_integral)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_adrc_mode_estimates_disturbance_and_publishes_status():
    import json
    from types import SimpleNamespace
    rclpy.init(args=['--ros-args', '-p', 'adrc_enabled:=true', '-p', 'adrc_b0:=99.0',
                     '-p', 'adrc_omega_c:=30.0', '-p', 'adrc_omega_o:=25.0'], domain_id=85)
    node = EffortDrive()
    try:
        assert node.adrc_enabled is True
        statuses = []
        node.diagnostics_publisher = SimpleNamespace(publish=lambda msg: statuses.append(json.loads(msg.data)))
        node.max_effort_rate = 1e6
        cmd = Twist()
        cmd.linear.x = 0.5
        node._cmd_vel_callback(cmd)
        # Hold measured velocity at 0 while target ramps up -> ESO must estimate negative load disturbance
        # and boost torque above pure proportional control.
        for _ in range(25):
            msg = JointState(name=[node.left_joint, node.right_joint], velocity=[0.0, 0.0])
            msg.header.stamp = node.get_clock().now().to_msg()
            node._joint_state_callback(msg)
            node.last_control_ns = node.get_clock().now().nanoseconds - 10000000
            node.last_torque_status_publish_ns = 0
            node._control_update()
        assert all(obs.disturbance_torque < -0.1 for obs in node.adrc)
        assert statuses and statuses[-1]['adrc_enabled'] is True
        assert all(v < -0.1 for v in statuses[-1]['adrc_disturbance_torque'])
        # Stop command must cleanly reset the observers.
        node._cmd_vel_callback(Twist())
        assert all(not obs.initialized and obs.z2 == 0.0 for obs in node.adrc)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_smc_and_lqr_modes_produce_valid_torques_and_enforce_exclusivity():
    import json
    from types import SimpleNamespace
    import pytest
    for mode_param, flag_key in (('smc_enabled:=true', 'smc_enabled'), ('lqr_enabled:=true', 'lqr_enabled')):
        rclpy.init(args=['--ros-args', '-p', mode_param], domain_id=85)
        node = EffortDrive()
        try:
            statuses = []
            node.diagnostics_publisher = SimpleNamespace(publish=lambda msg: statuses.append(json.loads(msg.data)))
            node.max_effort_rate = 1e6
            cmd = Twist()
            cmd.linear.x = 0.5
            node._cmd_vel_callback(cmd)
            for _ in range(10):
                msg = JointState(name=[node.left_joint, node.right_joint], velocity=[0.0, 0.0])
                msg.header.stamp = node.get_clock().now().to_msg()
                node._joint_state_callback(msg)
                node.last_control_ns = node.get_clock().now().nanoseconds - 10000000
                node.last_torque_status_publish_ns = 0
                node._control_update()
            assert statuses and statuses[-1][flag_key] is True
            assert all(t > 0.05 for t in node.applied_effort)
            node._cmd_vel_callback(Twist())
        finally:
            node.destroy_node()
            rclpy.shutdown()

    rclpy.init(args=['--ros-args', '-p', 'smc_enabled:=true', '-p', 'lqr_enabled:=true'], domain_id=85)
    try:
        with pytest.raises(ValueError, match='At most one'):
            EffortDrive()
    finally:
        rclpy.shutdown()
