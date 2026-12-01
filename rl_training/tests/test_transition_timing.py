"""Đồng hồ xác định, publisher giả; không init ROS, Gazebo hoặc học mạng."""
import io
import json
import math
from pathlib import Path
import sys
from threading import Lock
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import ros_env
from features import calculate_reward, SensorWindowError, TimedSamples
from train import SACTimingCallback
from summarize_transition_timing import analyze, distribution
from ros_env import TRANSITION_TIMING_FIELDS as NUMERIC_FIELDS


class Clock:
    sim = 100.5
    wall = 5001.

    def now(self):
        return NS(nanoseconds=round(self.sim*1e9))


class Recording(io.StringIO):
    def __init__(self, clock):
        super().__init__();self.clock=clock

    def write(self, text):
        self.clock.wall+=.3
        return super().write(text)

    def flush(self):
        self.clock.wall+=.2


def fake_step_env(monkeypatch):
    clock=Clock();monkeypatch.setattr(ros_env,'monotonic',lambda:clock.wall)
    env=object.__new__(ros_env.NinoResidualEnv)
    env.finished=False;env.episode_index=2;env.start_sim=100.;env.previous_progress=0.
    env._reset_transition_timing(100.,5000.)
    env.cfg=dict(residual_limit=.3,step_seconds=.1,max_episode_seconds=90.)
    env.residual_enabled=True;env.last_action=np.zeros(2,dtype=np.float32)
    env.weights=dict(progress=20.,cross_track=8.,heading=.5,vibration=.02,
                    effort=.01,smoothness=.01,time=.05,success=30.,failure=-30.)
    commands=[]
    def command(values):
        commands.append(np.asarray(values).copy());clock.sim+=.002;clock.wall+=.01
    env.bridge=NS(get_clock=lambda:clock,command=command)
    env.result_future=NS(done=lambda:False)
    def wait(predicate,timeout,residual):
        assert timeout==5.;np.testing.assert_array_equal(residual,commands[-1])
        clock.sim+=.098;clock.wall+=.10
    env._wait=wait
    progress=[0.]
    observation=np.arange(23,dtype=np.float32)
    def observe(residual=None):
        clock.sim+=.02;clock.wall+=.04;progress[0]+=.1
        return observation,dict(progress=progress[0],cross_track=.03,heading_error=.02,
                                acceleration=[1.,2.,3.])
    env._fresh_observation=observe
    env.records=Recording(clock);env.telemetry=None;env._cleanup=Mock()
    return env,clock,commands,observation


def test_first_step_old_dt_reward_action_observation_and_clock_domains(monkeypatch):
    env,clock,commands,observation=fake_step_env(monkeypatch)
    original=calculate_reward;spy=Mock(wraps=original);monkeypatch.setattr(ros_env,'calculate_reward',spy)
    obs,reward,terminated,truncated,info=env.step([3.,-2.])
    assert obs is observation and not terminated and not truncated
    assert info['transition_start_sim_s']==100.
    assert info['step_entry_sim_s']==100.5
    assert info['reward_start_sim_s']==100.5
    assert info['action_request_sim_s']==100.5
    assert info['action_publish_return_sim_s']==pytest.approx(100.502)
    assert info['transition_end_sim_s']==pytest.approx(100.620)
    assert info['decision_gap_sim_s']==pytest.approx(.5)
    assert info['transition_elapsed_sim_s']==pytest.approx(.62)
    assert info['reward_dt_s']==info['step_duration']==spy.call_args.args[7]
    assert info['reward_dt_s']==pytest.approx(.12)
    assert info['unaccounted_reward_sim_s']==pytest.approx(.5)
    assert info['outside_step_wall_s']==1.
    assert info['step_wall_s']==pytest.approx(.15)
    assert info['outside_step_wall_origin']=='episode_start_during_reset'
    assert info['timing_episode_index']==2 and info['timing_episode_step']==1
    assert info['transition_timing_valid']
    assert all(math.isfinite(info[k]) for k in NUMERIC_FIELDS)
    assert len(commands)==1
    clipped=np.array([1.,-1.],dtype=np.float32)
    np.testing.assert_array_equal(commands[0],clipped*.3)
    expected,terms=original(0.,.1,.03,.02,np.array([1.,2.,3.]),clipped,np.zeros(2),info['reward_dt_s'],None,env.weights)
    assert reward==expected and info['reward_terms']==terms
    logged=json.loads(env.records.getvalue())
    assert all(logged[k]==info[k] for k in NUMERIC_FIELDS)
    env._cleanup.assert_not_called()


def test_next_transition_joins_previous_now_but_outside_wall_excludes_previous_logging(monkeypatch):
    env,clock,_,_=fake_step_env(monkeypatch)
    first=env.step([.2,-.1])[-1]
    # Recording.write/flush đã tốn 0.5 wall s; không tính vào ngoài step sau.
    clock.wall+=.7;clock.sim+=.3
    second=env.step([.2,-.1])[-1]
    assert second['transition_start_sim_s']==first['transition_end_sim_s']
    assert second['decision_gap_sim_s']==pytest.approx(.3)
    assert second['transition_elapsed_sim_s']==pytest.approx(.42)
    assert second['reward_dt_s']==pytest.approx(.12)
    assert second['outside_step_wall_s']==pytest.approx(.7)
    assert second['outside_step_wall_origin']=='previous_step_return'
    assert second['timing_episode_step']==2


@pytest.mark.parametrize('rewind',['before_entry','during_step'])
def test_clock_rewind_keeps_signed_values_and_old_reward_dt(monkeypatch,rewind):
    env,clock,commands,_=fake_step_env(monkeypatch)
    if rewind=='before_entry':
        env._transition_start_sim=101.
    else:
        observe=env._fresh_observation
        def backwards(residual=None):
            result=observe(residual);clock.sim-=.4;return result
        env._fresh_observation=backwards
    info=env.step([.2,-.1])[-1]
    assert not info['transition_timing_valid']
    assert 'sim_clock_moved_backwards' in info['transition_timing_status']
    assert all(math.isfinite(info[k]) for k in NUMERIC_FIELDS)
    if rewind=='before_entry':
        assert info['decision_gap_sim_s']<0 and info['unaccounted_reward_sim_s']<0
    else:
        assert info['reward_dt_s']==1e-6  # Clamp cũ của reward, không sửa.
    assert len(commands)==1
    env._cleanup.assert_not_called()


@pytest.mark.parametrize('world', [None, 'long_hall_ramp_7cm.sdf'])
def test_successful_reset_after_startup_retry_discards_previous_episode_timing(monkeypatch,tmp_path,world):
    from startup import retry_startup
    clock=Clock();clock.sim=1000.;clock.wall=900000.
    monkeypatch.setattr(ros_env,'monotonic',lambda:clock.wall)
    env=object.__new__(ros_env.NinoResidualEnv)
    env.closed=False;env.episode_index=7;env.run_dir=tmp_path;env.context=None
    env.cfg=dict(headless=True,max_path_deviation=.2,startup_timeout=60.,startup_progress_timeout=15.,goal_x=11.,goal_y=0.,residual_limit=.3)
    if world is not None:
        env.cfg['world']=world
    env.residual_enabled=True;env.map_path=Path('/test/map.yaml')
    env._reset_transition_timing(-500.,-800.);env._timing_episode_step=99
    env._cleanup=Mock();env._renew_ros_context=Mock();env._start=Mock()
    env.executor=NS(add_node=lambda _:None)
    env._wait=lambda *a,**kw:None;env._service_ready=lambda _:None;env._result=lambda future,**kw:future
    observation=np.zeros(23);env._fresh_observation=lambda:(observation,dict(progress=0.))
    attempts=[]
    def active(names):
        if names==('map_server','amcl'):
            attempts.append(None)
            assert env._transition_start_sim is None and env._timing_episode_step==0
            if len(attempts)==1:raise ros_env.RosWaitTimeout('injected pre-goal timeout')
    env._wait_active=active
    handle=NS(accepted=True,get_result_async=lambda:NS(done=lambda:False))
    def client(kind,name):
        if name=='/effort_drive/get_parameters':
            def parameters(request):
                assert request.names==['enable_residual','max_residual_torque','residual_timeout']
                return NS(values=[NS(bool_value=True),NS(double_value=.3),NS(double_value=.2)])
            return NS(call_async=parameters)
        return NS(call_async=lambda _:NS(success=True,message='ready'))
    bridge=NS(get_clock=lambda:clock,navigator=NS(send_goal_async=lambda _:handle),
        pose_pub=NS(publish=lambda _:None),create_client=client)
    monkeypatch.setattr(ros_env,'Bridge',lambda *a:bridge)
    monkeypatch.setattr(ros_env,'Thread',lambda **kw:NS(start=lambda:None))
    reports=[]
    try:
        obs,_=retry_startup(env._reset_once,3,lambda *a:reports.append(a))
        assert obs is observation and len(reports)==1 and env.episode_index==9
        assert env.start_sim==env._transition_start_sim
        assert env.start_sim==pytest.approx(1000.)
        assert env._previous_step_return_wall==900000. and env._timing_episode_step==0
        launches=[call.args[1] for call in env._start.call_args_list if call.args[0]=='simulation']
        assert len(launches)==2
        for command in launches:
            assert [arg for arg in command if arg.startswith('world:=')]==(
                [] if world is None else ['world:='+world])
    finally:
        if getattr(env,'records',None):env.records.close()


def test_reward_reset_rejects_stale_or_future_pose_without_consuming_imu():
    bridge = NS(data_lock=Lock(), reward_imu=TimedSamples(.03), reward_pose=TimedSamples(.06))
    bridge.reward_imu.append(.99, [1.])
    bridge.reward_pose.append(.90, [2.])
    with pytest.raises(SensorWindowError, match='AMCL TF: Stale reset sample'):
        ros_env.Bridge.prepare_reward_reset(bridge, 1., commit=True)
    assert bridge.reward_imu.seed is None
    assert bridge.reward_imu.queue[0][0] == .99
    assert bridge.reward_pose.queue[0][0] == .90

    bridge.reward_pose = TimedSamples(.06)
    bridge.reward_pose.append(1.01, [3.])
    with pytest.raises(SensorWindowError, match='AMCL TF: No sample at or before reset'):
        ros_env.Bridge.prepare_reward_reset(bridge, 1., commit=False)
    bridge.reward_imu.append(1.01, [4.])
    ros_env.Bridge.prepare_reward_reset(bridge, 1.02, commit=True)
    assert bridge.reward_imu.seed[0] == bridge.reward_pose.seed[0] == 1.01
    assert bridge.reward_imu.end == bridge.reward_pose.end == 1.02


def test_reward_reset_can_use_new_paused_boundary_after_one_sensor_interval():
    env = object.__new__(ros_env.NinoResidualEnv)
    env._wait_reward_reset = Mock(side_effect=[1., SensorWindowError('stale TF'), 1.1])
    env.sync_boundary = {'sim_s': 1.}
    sequence = Mock()
    env._sync_start = sequence.pause
    env._sync_set_phase = sequence.set_phase
    env._sync_advance = sequence.advance
    env._sync_advance.return_value = {'sim_s': 1.1}
    sequence.attach_mock(env._wait_reward_reset, 'wait_reward_reset')
    assert env._start_synchronous_episode(use_reward_samples=True) == 1.1
    from unittest.mock import call
    assert sequence.mock_calls == [
        call.wait_reward_reset(commit=False),
        call.pause(),
        call.wait_reward_reset(1., commit=True),
        call.set_phase('stepping', 1.),
        call.advance(),
        call.wait_reward_reset(1.1, commit=True),
    ]


def test_callback_observes_counter_without_training_and_uses_info_not_reset_env(tmp_path):
    path=tmp_path/'sac_step_timing.jsonl';callback=SACTimingCallback(path)
    model=NS(num_timesteps=1001,_n_updates=0,predict=Mock(),get_env=Mock())
    callback.init_callback(model);callback.on_training_start({}, {})
    callback.update_locals({'infos':[dict(timing_episode_index=17,timing_episode_step=400,reward_dt_s=.1)]})
    assert callback.on_step() is True
    # SAC có thể update sau callback rồi env auto-reset; row cũ vẫn thuộc ep17.
    model._n_updates=1;model.num_timesteps=1002
    callback.update_locals({'infos':[dict(timing_episode_index=18,timing_episode_step=1,reward_dt_s=.1)]})
    assert callback.on_step() is True
    callback.on_training_end();callback.close()
    rows=[json.loads(l) for l in path.read_text().splitlines()]
    assert [r['num_timesteps'] for r in rows]==[1001,1002]
    assert [r['gradient_updates_completed_observed'] for r in rows]==[0,1]
    assert [r['timing_episode_index'] for r in rows]==[17,18]
    assert rows[0]['callback_may_precede_next_update']
    assert model._n_updates==1
    model.predict.assert_not_called();model.get_env.assert_not_called()


def test_callback_never_overwrites_existing_file(tmp_path):
    path=tmp_path/'sac_step_timing.jsonl';path.write_text('existing data')
    cb=SACTimingCallback(path);cb.model=NS(_n_updates=0)
    with pytest.raises(FileExistsError):cb._on_training_start()
    assert path.read_text()=='existing data'


def test_summary_exact_totals_ratios_and_observed_update_join(monkeypatch,tmp_path):
    env,clock,_,_=fake_step_env(monkeypatch)
    first=env.step([.1,.2])[-1];clock.sim+=.3;clock.wall+=.7
    second=env.step([.1,.2])[-1]
    folder=tmp_path/'episode_00002';folder.mkdir()
    (folder/'steps.jsonl').write_text('\n'.join(json.dumps(r) for r in [first,second]))
    callback=[dict(env_index=0,timing_episode_index=2,timing_episode_step=i+1,num_timesteps=1001+i,
        gradient_updates_completed_observed=i,gradient_updates_at_training_start=0) for i in range(2)]
    (tmp_path/'sac_step_timing.jsonl').write_text('\n'.join(json.dumps(r) for r in callback))
    result=analyze(tmp_path)
    assert result['all_finite_steps']['sum_transition_elapsed_sim_s']==pytest.approx(1.04)
    assert result['all_finite_steps']['sum_reward_dt_s']==pytest.approx(.24)
    assert result['all_finite_steps']['reward_dt_over_transition']==pytest.approx(.24/1.04)
    assert result['first_observed_new_update_num_timesteps']==1002
    assert result['before_first_observed_new_update']['steps']==1
    assert result['after_first_observed_new_update']['steps']==1
    assert distribution([.2,.4])['p95']==pytest.approx(.39)
    (tmp_path/'sac_step_timing.jsonl').unlink()
    approx=analyze(tmp_path,split_step=1)
    assert 'XẤP XỈ' in approx['split_basis'] and approx['first_logged_steps']['steps']==1


def test_summary_retains_negative_invalid_rows_and_counts_legacy(monkeypatch,tmp_path):
    env,_,_,_=fake_step_env(monkeypatch);env._transition_start_sim=101.
    invalid=env.step([.1,.2])[-1]
    folder=tmp_path/'episode_00002';folder.mkdir()
    (folder/'steps.jsonl').write_text(json.dumps(invalid)+'\n'+json.dumps({'old_schema':True}))
    result=analyze(tmp_path)
    assert result['invalid_clock_steps']==1 and result['missing_or_nonfinite_steps']==1
    assert result['all_finite_steps']['sum_transition_elapsed_sim_s']<0
    assert result['valid_clock_steps_only']['steps']==0


def simulation_lease_class():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'src/nino_navigation/scripts'))
    from episode_manager import SimulationLease
    return SimulationLease


def test_explicit_pause_freezes_active_time_but_not_residual_watchdog():
    from nino_control.residual import ResidualGate
    lease=simulation_lease_class()()
    gate=ResidualGate(enabled=True);gate.set_following(True)
    assert gate.update([.1,-.1],10.)
    paused=dict(sequence=1,phase='paused',sim_s=100.)
    assert lease.update(paused,10.1,100.)
    for wall in [10.2,10.3,10.4,10.5,10.6,10.7,10.8]:
        assert lease.update(paused,wall,100.)
        lease.check(wall,100.)
        assert lease.active_time(wall)==pytest.approx(10.1)
    # Giá trị cũ hết hạn như trước. Phải nhận action mới trước khi step tiếp.
    assert gate.combine([0.,0.],10.8,True,2.)[1]==[0.,0.]
    assert lease.update(dict(sequence=2,phase='stepping',sim_s=100.),10.8,100.)
    assert gate.update([-.2,.2],10.81)
    assert gate.combine([0.,0.],10.85,True,2.)[1]==pytest.approx([-.2,.2])
    assert lease.active_time(10.9)==pytest.approx(10.2)
    # Timestamp odom nằm trước pause giữ đúng tuổi; không tạo mẫu mới.
    assert lease.active_time(10.05)==pytest.approx(10.05)


def test_lease_does_not_hide_frozen_clock_owner_loss_or_unexpected_motion():
    cls=simulation_lease_class()
    lease=cls();p=dict(sequence=1,phase='paused',sim_s=100.)
    assert not lease.update(p,10.,99.9)  # /clock chưa được nhận.
    assert lease.pause_begin is None
    assert lease.update(p,10.,100.)
    with pytest.raises(ValueError,match='heartbeat expired'):
        lease.check(10.+lease.timeout+.01,100.)
    with pytest.raises(ValueError,match='advanced'):
        lease.check(10.1,100.001)
    with pytest.raises(ValueError,match='sequence'):
        lease.update(dict(sequence=1,phase='stepping',sim_s=100.),10.1,100.)
    with pytest.raises(ValueError,match='stale'):
        lease.update(dict(sequence=0,phase='paused',sim_s=100.),10.1,100.)
    lease.revoke(10.21)
    assert lease.active_time(10.4)>lease.active_time(10.3)
    with pytest.raises(ValueError,match='revoked'):
        lease.update(dict(sequence=2,phase='stepping',sim_s=100.),10.4,100.)


def test_lease_renewal_uses_reader_timestamp_and_cannot_ack_stale_input():
    lease = simulation_lease_class()()
    pause = dict(sequence=1, phase='paused', sim_s=100.)
    assert lease.update(pause, 10., 100.)
    # The main executor can be busy while the reader still gets heartbeats.
    assert lease.update(pause, 11., 100., received_at=10.99)
    assert lease.received == 10.99
    lease.check(11., 100.)
    # An ACK requires a current delivery, not merely processing an old packet.
    step = dict(sequence=2, phase='stepping', sim_s=100.)
    assert not lease.update(step, 12., 100., received_at=11.01)
    assert lease.sequence == 1 and lease.phase == 'paused'
    with pytest.raises(ValueError, match='heartbeat expired'):
        lease.check(12., 100.)


def test_synchronous_step_retains_reward_and_has_no_physical_gap_during_learner_delay(monkeypatch):
    env,clock,commands,observation=fake_step_env(monkeypatch)
    clock.sim=100.;env.cfg['synchronous_steps']=True;env.sync_iterations=100
    env._sync_prepare_action=lambda physical:clock.wall
    def advance():
        clock.sim+=.1;clock.wall+=.1
        return dict(iterations=100)
    env._sync_advance=advance
    env._fresh_observation=lambda residual=None:(observation,dict(
        progress=.02,cross_track=.03,heading_error=.02,acceleration=[1.,2.,3.]))
    env.bridge.snapshot=lambda:(dict(residual_receipt=NS(data=json.dumps(
        dict(accepted=True,received_wall_s=clock.wall,values=[.06,-.03])))),)
    env.bridge.take_control_timing=lambda start,end:([],0)
    first=env.step([.2,-.1])[-1]
    clock.wall+=.9
    second=env.step([.2,-.1])[-1]
    assert first['synchronous_transition'] and second['synchronous_transition']
    assert first['reward_dt_s']==pytest.approx(.1)
    assert second['reward_dt_s']==pytest.approx(.1)
    assert second['transition_start_sim_s']==first['transition_end_sim_s']
    assert second['decision_gap_sim_s']==0.
    assert second['unaccounted_reward_sim_s']==0.
    assert second['outside_step_wall_s']==pytest.approx(.9)


def test_synchronous_prepare_rejects_unrequested_physics_advance(monkeypatch):
    from episode_outcome import InfrastructureFault
    env,clock,_,_=fake_step_env(monkeypatch)
    env.sync_boundary=dict(iterations=100,sim_s=100.5)
    env._sync_physics_snapshot=lambda:dict(paused=True,iterations=101)
    with pytest.raises(InfrastructureFault,match='outside env.step'):
        env._sync_prepare_action([.1,.1])


def test_diagnostic_window_is_bounded_consumed_once_and_reports_loss():
    from collections import deque
    from threading import Lock
    bridge=object.__new__(ros_env.Bridge)
    bridge.data={};bridge.received={};bridge.data_lock=Lock()
    bridge.control_timing_enabled=True;bridge.control_timing=deque(maxlen=3)
    bridge.control_timing_dropped=0
    for t in [1.,2.,3.,4.]:
        bridge.receive('control_status',NS(data=json.dumps(dict(stamp_s=t))))
    rows,dropped=bridge.take_control_timing(1.,3.)
    assert [r['stamp_s'] for r in rows]==[2.,3.] and dropped==1
    assert bridge.take_control_timing(1.,3.)==([],0)
    assert bridge.take_control_timing(3.,4.)==([dict(stamp_s=4.)],0)


def test_missing_new_action_ack_aborts_without_running_physics(monkeypatch):
    from episode_outcome import InfrastructureFault
    env,_,_,_=fake_step_env(monkeypatch);env.cfg['synchronous_steps']=True
    env._sync_prepare_action=Mock(side_effect=ros_env.RosWaitTimeout('missing ACK'))
    env._sync_advance=Mock()
    with pytest.raises(InfrastructureFault,match='acknowledgement timeout'):
        env.step([.1,.1])
    env._sync_advance.assert_not_called();env._cleanup.assert_called_once()


def test_heartbeat_and_main_thread_cannot_publish_old_phase_after_new_phase():
    from threading import Event, Lock, Thread
    env=object.__new__(ros_env.NinoResidualEnv)
    env.sync_command_lock=Lock();env.sync_physical=None;env.sync_sequence=1
    env.sync_lease=dict(phase='paused',sim_s=100.,sequence=1,episode_id=1)
    entered=Event();release=Event();finished=Event();messages=[];ack=[None]
    def publish(message):
        row=json.loads(message.data);messages.append(row)
        if row['sequence']==1:
            entered.set();assert release.wait(2.)
        ack[0]=message
    env.bridge=NS(state=dict(episode_id=1),lease_pub=NS(publish=publish),
        snapshot=lambda:(dict(simulation_lease_ack=ack[0]),))
    env._wait=lambda predicate,timeout:predicate() or pytest.fail('No phase ACK')
    heartbeat=Thread(target=env._sync_heartbeat);heartbeat.start()
    assert entered.wait(2.)
    def set_phase():
        env._sync_set_phase('stepping',100.);finished.set()
    main=Thread(target=set_phase);main.start()
    assert not finished.wait(.02)
    release.set();heartbeat.join(2.);main.join(2.)
    assert finished.is_set() and [m['sequence'] for m in messages]==[1,2]


def test_world_control_failure_does_not_prevent_owned_process_cleanup(tmp_path):
    from threading import Lock
    env=object.__new__(ros_env.NinoResidualEnv)
    unsubscribe=Mock()
    env.sync_transport=NS(unsubscribe=unsubscribe)
    env.sync_command_lock=Lock();env.sync_lease=None;env.sync_physical=None
    env.bridge=None;env.run_dir=tmp_path;env.session_dir=tmp_path/'episode_1'
    env._sync_world_control=Mock(side_effect=RuntimeError('transport unavailable'))
    env._cancel=Mock();env.children=[];env.log_handles=[];env.records=None
    env.telemetry=None;env.telemetry_lock=Lock()
    env._cleanup()
    env._cancel.assert_called_once()
    unsubscribe.assert_called_once_with('/world/long_hall/stats')
    assert env.sync_transport is None
    assert 'transport unavailable' in (tmp_path/'sync_cleanup_errors.jsonl').read_text()


@pytest.mark.parametrize('x,yaw,maximum,passed',[(1.,0.,.05,True),(1.251,0.,.05,False),
                                             (1.,.251,.05,False),(1.,0.,.201,False)])
def test_integrated_terminal_keeps_nav_outcome_separate_from_amcl_task(monkeypatch,x,yaw,maximum,passed):
    env,clock,_,_=fake_step_env(monkeypatch)
    env.cfg.update(goal_x=1.,goal_y=0.,sensor_timeout=.75)
    env.sensor_processing=dict(pose_max_gap_s=.06)
    env.weights.update(version='integrated_tracking_vibration_v2',tracking=1.,
        cross_track_ref_m=.05,heading_ref_rad=.25,ay_ref_m_s2=2.,az_ref_m_s2=3.,vibration=1.)
    env.bridge.mission_max_cross_track=maximum
    env.bridge.reward_samples_ready=lambda end:True
    env.bridge.take_reward_samples=lambda start,end:(dict(covered_s=end-start,
        pose_squared_s=[0.,0.],imu_squared_s=[0.,0.,0.]),dict(pose=dict(left_sample={},samples=[])))
    wait=env._wait
    def waiting(predicate,timeout,residual=None):
        if timeout==5.:wait(predicate,timeout,residual)
        else:assert predicate()
    env._wait=waiting
    observe=env._fresh_observation
    def terminal(residual=None):
        observation,info=observe(residual)
        info.update(amcl_x=x,amcl_y=0.,amcl_yaw=yaw,amcl_stamp_s=clock.sim)
        return observation,info
    env._fresh_observation=terminal
    env.result_future=NS(done=lambda:True,result=lambda:NS(status=4,result=NS(error_code=0,error_msg='done')))
    _,_,done,truncated,info=env.step([.1,.1])
    assert done and not truncated and info['nav2_succeeded']
    assert info['outcome']=='SUCCEEDED' and info['mission_pass'] is passed
    assert info['reward_terms']['terminal']==(30. if passed else -30.)


def test_bridge_keeps_imu_quaternion_and_acceleration_from_same_source_message():
    from collections import deque
    from threading import Lock
    from features import TimedSamples
    from sensor_msgs.msg import Imu
    bridge=object.__new__(ros_env.Bridge)
    bridge.data={};bridge.received={};bridge.data_lock=Lock()
    bridge.control_timing_enabled=False;bridge.reward_imu=TimedSamples(.03)
    for i,angle in enumerate([0.,.2,.4]):
        msg=Imu();msg.header.stamp.nanosec=i*20000000
        msg.orientation.y=np.sin(angle/2);msg.orientation.w=np.cos(angle/2)
        msg.linear_acceleration.x=1.-9.80665*np.sin(angle)
        msg.linear_acceleration.y=2.;msg.linear_acceleration.z=3.+9.80665*np.cos(angle)
        bridge.receive('imu',msg)
        if i==0:bridge.reward_imu.reset(0.)
    measured=bridge.reward_imu.consume(0.,.04)
    assert measured['squared_integral']==pytest.approx([.04,.16,.36])
    assert measured['samples'][0]['quaternion']!=measured['samples'][1]['quaternion']


@pytest.mark.parametrize('case',['valid','extra_world','extra_root','wrong_owner','wrong_type','missing'])
def test_fast_stats_requires_unique_matching_world_publisher(case):
    world=NS(ctrl='tcp://127.0.0.1:123',msg_type_name='gz.msgs.WorldStatistics')
    root=NS(ctrl=world.ctrl,msg_type_name=world.msg_type_name)
    pubs=[root];topics=['/stats','/world/long_hall/stats']
    if case=='extra_world':topics+=['/world/other/stats']
    elif case=='extra_root':pubs.append(root)
    elif case=='wrong_owner':root.ctrl='tcp://127.0.0.1:456'
    elif case=='wrong_type':root.msg_type_name='gz.msgs.Clock'
    elif case=='missing':pubs=[]
    assert ros_env.same_world_statistics_publishers(pubs,[world],topics) is (case=='valid')


def test_fast_stats_owner_change_stops_before_action_or_physics(monkeypatch):
    from episode_outcome import InfrastructureFault
    env,_,commands,_=fake_step_env(monkeypatch)
    env.sync_stats_topic='/stats';env._sync_root_stats_owned=lambda:False
    with pytest.raises(InfrastructureFault,match='ownership changed'):
        env._sync_prepare_action([.1,.1])
    assert not commands


@pytest.mark.parametrize('action',[[1.,-1.],[-1.,1.],[1.,1.],[-1.,-1.],[.5,-.3]])
def test_ack_matches_controller_clamp_at_float32_action_boundaries(action):
    from nino_control.residual import ResidualGate
    physical=np.asarray(action,dtype=np.float32)*.3
    gate=ResidualGate(enabled=True,limit=.3,timeout=.2);gate.set_following(True)
    assert gate.update(physical.tolist(),10.01)
    receipt=dict(accepted=True,received_wall_s=10.01,values=list(gate.command))
    if any(abs(x)==1 for x in action):
        # Lỗi cũ: chênh 1.19209e-8 > atol 1e-8, dù controller nhận đúng lệnh.
        assert not np.allclose(receipt['values'],physical,atol=1e-8,rtol=0)
    assert ros_env.residual_receipt_matches(receipt,physical,.3,10.)
    assert gate.combine([0.,0.],10.22,True,2.)[1]==[0.,0.]  # Watchdog không đổi.


@pytest.mark.parametrize('receipt',[
    dict(accepted=True,received_wall_s=9.99,values=[.3,-.3]),
    dict(accepted=False,received_wall_s=10.01,values=[.3,-.3]),
    dict(accepted=True,received_wall_s=10.01,values=[.29,-.3]),
    dict(accepted=True,received_wall_s=10.01,values=[.3]),
    dict(accepted=True,received_wall_s=10.01,values=[float('nan'),-.3]),
    {},
])
def test_ack_still_rejects_stale_wrong_or_invalid_receipts(receipt):
    assert not ros_env.residual_receipt_matches(receipt,np.array([1.,-1.],dtype=np.float32)*.3,.3,10.)


def test_ack_uses_controller_limit_not_assumed_actor_scale():
    physical=np.array([1.,-1.],dtype=np.float32)*.3
    receipt=dict(accepted=True,received_wall_s=10.01,values=physical.tolist())
    assert ros_env.residual_receipt_matches(receipt,physical,.4,10.)
    assert not ros_env.residual_receipt_matches(receipt,physical,.3,10.)


def test_boundary_ack_handshake_and_timeout_evidence(monkeypatch,tmp_path):
    from threading import Lock
    from nino_control.residual import ResidualGate
    env,clock,_,_=fake_step_env(monkeypatch)
    env.sync_command_lock=Lock();env._sync_set_phase=Mock();env.session_dir=tmp_path
    env.cfg['sensor_timeout']=.75;env.controller_residual_timeout=.2
    env.sync_boundary=dict(iterations=100,sim_s=clock.sim)
    env._sync_physics_snapshot=lambda:dict(paused=True,iterations=100,sim_s=clock.sim)
    gate=ResidualGate(enabled=True);gate.set_following(True);data={}
    state=dict(state='FOLLOWING')
    def command(values):
        gate.update(values,clock.wall)
        data['residual_receipt']=NS(data=json.dumps(dict(accepted=True,
            received_wall_s=clock.wall,values=list(gate.command))))
    env.bridge=NS(command=command,state=state,get_clock=lambda:clock,
        snapshot=lambda:(data,{},None,None,state))
    def wait(predicate,timeout):
        assert timeout==.75
        if not predicate():raise ros_env.RosWaitTimeout('injected invalid ACK')
    env._wait=wait
    physical=np.array([1.,-1.],dtype=np.float32)*.3
    env._sync_prepare_action(physical)
    # Fault vẫn phải dừng, kèm dữ liệu trước khi cleanup xóa bridge.
    def wrong(values):
        data['residual_receipt']=NS(data=json.dumps(dict(accepted=True,
            received_wall_s=clock.wall,values=[.1,.1])))
    env.bridge.command=wrong
    with pytest.raises(ros_env.RosWaitTimeout):env._sync_prepare_action(physical)
    evidence=json.loads((tmp_path/'residual_ack_timeout.json').read_text())
    assert evidence['requested_residual']==physical.tolist()
    assert evidence['expected_receipt']==[.3,-.3]
    assert evidence['residual_receipt']['values']==[.1,.1]


def fake_ack_env(monkeypatch,tmp_path,delivery_delay=.31,delivery='fresh'):
    """Chỉ mô phỏng hàng đợi ACK/heartbeat; clock Gazebo không chạy."""
    from threading import Lock
    from nino_control.residual import ResidualGate
    env,clock,_,_=fake_step_env(monkeypatch)
    env.cfg['sensor_timeout']=.75;env.controller_residual_timeout=.2
    env.session_dir=tmp_path;env.children=[];env.executor_thread=object()
    env._wait=ros_env.NinoResidualEnv._wait.__get__(env)
    env.sync_command_lock=Lock();env.sync_physical=None;env.sync_sequence=1
    env.sync_lease=dict(phase='paused',sim_s=clock.sim,sequence=1,episode_id=1)
    env.sync_boundary=dict(iterations=100,sim_s=clock.sim)
    stats=dict(paused=True,iterations=100,sim_s=clock.sim)
    env._sync_physics_snapshot=lambda:stats.copy()
    state=dict(state='FOLLOWING',episode_id=1);data={};phases=[];commands=[]
    gate=ResidualGate(enabled=True,timeout=.2);gate.set_following(True)
    start=clock.wall;last_heartbeat=[start]
    def command(values):
        commands.append((clock.wall,list(values)))
        if clock.wall-start < delivery_delay or delivery=='missing':return
        assert gate.update(values,clock.wall)
        stamp=clock.wall
        if delivery=='stale':stamp=start-.01
        if delivery=='expired':stamp=clock.wall-.21
        if delivery=='future':stamp=start+10.
        data['residual_receipt']=NS(data=json.dumps(dict(accepted=True,
            received_wall_s=stamp,values=list(gate.command))))
    def publish(message):
        phases.append((clock.wall,json.loads(message.data)['phase']))
        data['simulation_lease_ack']=message
    env.bridge=NS(state=state,command=command,get_clock=lambda:clock,
        lease_pub=NS(publish=publish),snapshot=lambda:(data,{},None,None,state))
    def sleep(seconds):
        clock.wall+=seconds
        if clock.wall-last_heartbeat[0]>=.02-1e-9:
            env._sync_heartbeat();last_heartbeat[0]=clock.wall
    monkeypatch.setattr(ros_env,'sleep',sleep)
    return env,clock,gate,phases,commands,start


@pytest.mark.parametrize('delay',[.211,.310])
def test_delayed_ack_waits_paused_then_steps_with_fresh_receipt(monkeypatch,tmp_path,delay):
    env,clock,gate,phases,commands,start=fake_ack_env(monkeypatch,tmp_path,delay)
    request=env._sync_prepare_action([.12,-.15])
    assert request==start and delay<=clock.wall-start<.4
    assert clock.sim==env.sync_boundary['sim_s']
    assert all(phase=='paused' for wall,phase in phases if wall-start<delay)
    assert phases[-1][1]=='stepping'
    assert env.sync_physical.tolist()==[.12,-.15]
    assert len(commands)<25  # Keepalive 50 Hz, không publish 500 Hz.
    assert gate.combine([0,0],clock.wall,True,2.)[1]==pytest.approx([.12,-.15])
    assert gate.timeout==.2
    assert gate.combine([0,0],clock.wall+.201,True,2.)[1]==[0.,0.]


@pytest.mark.parametrize('delivery',['missing','stale','expired','future'])
def test_missing_or_nonfresh_ack_stops_bounded_without_stepping(monkeypatch,tmp_path,delivery):
    env,clock,_,phases,_,start=fake_ack_env(monkeypatch,tmp_path,0.,delivery)
    with pytest.raises(ros_env.RosWaitTimeout):env._sync_prepare_action([.12,-.15])
    assert .75<=clock.wall-start<.76
    assert all(phase=='paused' for _,phase in phases)
    assert clock.sim==env.sync_boundary['sim_s']
    evidence=json.loads((tmp_path/'residual_ack_timeout.json').read_text())
    assert evidence['wait_budget_wall_s']==.75
    assert evidence['residual_freshness_wall_s']==.2
    assert evidence['lease']['phase']=='paused'


def test_ack_expiring_during_lease_handshake_requires_new_ack(monkeypatch,tmp_path):
    env,clock,_,phases,_,start=fake_ack_env(monkeypatch,tmp_path,0.)
    original=env._sync_set_phase;calls=[0]
    def phase(name,sim_s,timeout=.5):
        original(name,sim_s,timeout=timeout)
        calls[0]+=1
        if calls[0]==1:clock.wall+=.21
    env._sync_set_phase=phase
    env._sync_prepare_action([.12,-.15])
    assert [p for _,p in phases if p=='stepping']==['stepping','stepping']
    assert clock.wall-start<.75
    assert env.sync_lease['phase']=='stepping'
    receipt=json.loads(env.bridge.snapshot()[0]['residual_receipt'].data)
    assert 0<=clock.wall-receipt['received_wall_s']<=.2
    assert clock.sim==env.sync_boundary['sim_s']


def test_wait_rechecks_callback_arriving_between_predicate_and_deadline(monkeypatch,tmp_path):
    env,clock,_,_=fake_step_env(monkeypatch)
    env.session_dir=tmp_path;env.children=[];checks=[]
    def predicate():
        checks.append(clock.wall)
        if len(checks)==1:
            clock.wall+=.3
            return False
        return True
    env._wait=ros_env.NinoResidualEnv._wait.__get__(env)
    env._wait(predicate,timeout=.2)
    assert len(checks)==2
