from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from long_run import model_pair
from train import remaining_steps


def test_absolute_milestone_uses_model_count_and_keeps_paired_evidence(tmp_path):
    import json
    from types import SimpleNamespace as NS
    from train import AbsoluteMilestoneCallback
    for name in ('config.yaml','metadata.json'):(tmp_path/name).write_text('{}')
    def save_model(name):Path(name+'.zip').write_bytes(b'model at 50000')
    model=NS(num_timesteps=50000,_n_updates=49000,
             replay_buffer=NS(pos=50000,full=False),save=save_model,
             save_replay_buffer=lambda name:Path(name).write_bytes(b'paired replay'))
    callback=AbsoluteMilestoneCallback(tmp_path);callback.n_calls=7
    callback.save_completed(model)
    folder=tmp_path/'checkpoints/step_50000'
    record=json.loads((folder/'checkpoint.json').read_text())
    assert record['num_timesteps']==50000 and record['gradient_updates']==49000
    assert (folder/'replay_buffer.pkl').read_bytes()==b'paired replay'
    with pytest.raises(FileExistsError):callback.save_completed(model)
    model.num_timesteps=70001;callback.save_completed(model)
    assert not (tmp_path/'checkpoints/step_70000').exists()
    for step in (125000, 150000):
        model.num_timesteps=step
        callback.save_completed(model)
        assert (tmp_path/f'checkpoints/step_{step}/checkpoint.json').exists()


def test_resume_uses_total_target_instead_of_adding_another_50m():
    assert remaining_steps(50000000, 10000) == 49990000
    assert remaining_steps(32, 32) == 0
    with pytest.raises(ValueError):
        remaining_steps(31, 32)


def test_only_matching_model_and_replay_checkpoint_are_selected(tmp_path):
    folder = tmp_path/'checkpoints'
    folder.mkdir()
    for name in ('sac_100_steps.zip', 'sac_replay_buffer_100_steps.pkl', 'sac_200_steps.zip'):
        (folder/name).touch()
    model, replay = model_pair(tmp_path)
    assert model.name == 'sac_100_steps.zip'
    assert replay.name == 'sac_replay_buffer_100_steps.pkl'


@pytest.mark.parametrize('prefix', ['infrastructure_fault', 'exception'])
def test_infrastructure_snapshot_is_usable_and_old_results_are_kept(tmp_path, prefix):
    for name in (prefix+'_model.zip', prefix+'_replay.pkl'):
        (tmp_path/name).touch()
    model, replay = model_pair(tmp_path)
    assert model.exists() and replay.exists()


def test_unexpected_reset_error_saves_model_and_replay(monkeypatch, tmp_path):
    import gymnasium as gym
    import numpy as np
    import yaml
    import train
    from stable_baselines3 import SAC

    class BrokenReset(gym.Env):
        def __init__(self, *args, **kwargs):
            self.observation_space = gym.spaces.Box(-10, 10, (23,), dtype=np.float32)
            self.action_space = gym.spaces.Box(-1, 1, (2,), dtype=np.float32)

        def reset(self, **kwargs):
            raise RuntimeError('unexpected reset failure')

    config = tmp_path/'config.yaml'
    config.write_text(yaml.safe_dump(dict(environment={'residual_limit': 0.3},
        sac=dict(net_arch=[8, 8], buffer_size=8, batch_size=2, learning_starts=1))))
    monkeypatch.setattr(train, '__file__', str(tmp_path/'train.py'))
    monkeypatch.setattr(train, 'NinoResidualEnv', BrokenReset)
    monkeypatch.setattr(sys, 'argv', ['train.py', '--mode', 'train', '--map', str(tmp_path/'map.yaml'),
        '--config', str(config), '--device', 'cpu', '--steps', '1'])
    with pytest.raises(RuntimeError, match='unexpected reset failure'):
        train.main()
    runs = list((tmp_path/'runs').iterdir())
    assert len(runs) == 1
    model, replay = model_pair(runs[0])
    loaded = SAC.load(model, device='cpu')
    loaded.load_replay_buffer(replay)
    assert loaded.num_timesteps == 0
    assert (runs[0]/'exception.json').exists()


def test_milestone_orchestration_is_sequential_and_keeps_failures(monkeypatch,tmp_path):
    """Giả tiến trình CLI; không Gazebo, không Torch learn, không model thực."""
    import io,json,zipfile,yaml
    from types import SimpleNamespace as NS
    import long_run,experiment_guard,benchmark_pi_pid_sac
    source=tmp_path/'pilot';source.mkdir()
    config=dict(reward=dict(version='integrated_tracking_vibration_v2'),environment={})
    (source/'config.yaml').write_text(yaml.safe_dump(config))
    def pair(folder,steps):
        folder.mkdir(exist_ok=True)
        with zipfile.ZipFile(folder/'model.zip','w') as z:z.writestr('data',json.dumps(dict(num_timesteps=steps)))
        (folder/'replay_buffer.pkl').write_bytes(b'paired replay')
        (folder/'config.yaml').write_text(yaml.safe_dump(config))
    pair(source,1500)
    monkeypatch.setattr(experiment_guard,'active_jobs',lambda:[])
    monkeypatch.setattr(experiment_guard,'ResourceGuard',lambda *a:NS(check=lambda **k:None))
    calls=[];active=[0]
    def popen(command,**kwargs):
        assert active[0]==0;active[0]+=1;calls.append(command)
        if Path(command[2]).name=='train.py':
            target=int(command[command.index('--steps')+1]);folder=tmp_path/f'train_{target}'
            pair(folder,target);text='Run: '+str(folder)+'\n'
        else:
            assert command[command.index('--modes')+1]=='SAC';text='evaluation done\n'
        def wait(**kwargs):active[0]-=1;return 0
        return NS(pid=123,stdout=io.StringIO(text),wait=wait,poll=lambda:0)
    monkeypatch.setattr(long_run.subprocess,'Popen',popen)
    def group(*args):
        return dict(checkpoint_proof=dict(verified=True),audit=[dict(kind='old_infrastructure_attempt')],
            episodes=[dict(episode=str(i),outcome='SUCCEEDED' if i<2 else 'FAILED',
                task_status=dict(mission_pass=i<2),metrics=dict(amcl_rmse_m=float(i+1))) for i in range(3)])
    monkeypatch.setattr(benchmark_pi_pid_sac,'load_group',group)
    output=tmp_path/'stages'
    long_run.run_milestones(NS(resume_train_run=str(source),output=str(output),steps=100000,
        episodes=3,map='hall_01.yaml',device='cpu'))
    state=json.loads((output/'status.json').read_text())
    assert state['state']=='COMPLETE' and len(calls)==6 and active[0]==0
    assert [int(c[c.index('--steps')+1]) for c in calls if '--steps' in c]==[50000,70000,100000]
    assert len(state['evaluations']['50000']['episodes'])==3
    assert state['evaluations']['50000']['metrics']['amcl_rmse_m']['mean']==2.
    assert state['evaluations']['50000']['infrastructure_audit']
