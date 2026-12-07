import io
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_all_models as tam


def make_zip(path: Path, timesteps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('data', json.dumps({'num_timesteps': timesteps}))


def test_all_eight_models_validate_against_repo():
    assert len(tam.MODELS) == 8
    assert len(tam.SUITES['all']) == 8
    assert len(tam.SUITES['multi']) == 5
    assert len(tam.SUITES['single']) == 3
    jobs = tam.build_jobs(list(tam.MODELS), seeds=[1], steps=100000, mode='train')
    assert len(jobs) == 8
    assert {j['model_key'] for j in jobs} == {
        'multi_ladrc_decoupled_sac_v3',
        'multi_ladrc_opt_sac',
        'multi_ladrc_sac',
        'multi_pi_sac_gated',
        'multi_pi_sac_direct',
        'single_hall_sac',
        'single_ramp_1ms_sac',
        'single_pothole_1ms_sac',
    }


def test_dry_run_and_list_models_without_ros(capsys):
    assert tam.main(['--list-models']) == 0
    out = capsys.readouterr().out
    assert 'multi_ladrc_decoupled_sac_v3' in out
    assert 'multi_ladrc_opt_sac' in out
    assert 'multi_ladrc_sac' in out
    assert 'single_pothole_1ms_sac' in out
    assert 'LADRC / ESO' in out

    assert tam.main(['--dry-run', '--steps', '100000', '--seeds', '1', '--max-parallel', '3']) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan['dry_run'] is True
    assert plan['total_jobs'] == 8
    assert [j['slot_domain_id_example'] for j in plan['jobs']] == [78, 79, 80, 78, 79, 80, 78, 79]


def test_find_latest_model_pair_prefers_highest_paired_steps(tmp_path):
    make_zip(tmp_path / 'interrupted_model.zip', 12000)
    (tmp_path / 'interrupted_replay.pkl').write_bytes(b'r12')

    make_zip(tmp_path / 'checkpoints/step_50000/model.zip', 50000)
    (tmp_path / 'checkpoints/step_50000/replay_buffer.pkl').write_bytes(b'r50')

    # Unpaired higher checkpoint must be ignored.
    make_zip(tmp_path / 'checkpoints/sac_70000_steps.zip', 70000)

    pair = tam.find_latest_model_pair(tmp_path)
    assert pair is not None
    model, replay, steps = pair
    assert steps == 50000
    assert model.parent.name == 'step_50000'
    assert replay.parent.name == 'step_50000'


def test_parallel_execution_isolates_domain_and_partition(monkeypatch, tmp_path):
    specs = tam.select_models('multi', None)
    jobs = tam.build_jobs(specs, seeds=[1], steps=1000, mode='train')
    args = tam.parse_args([
        '--suite', 'multi',
        '--steps', '1000',
        '--seeds', '1',
        '--max-parallel', '3',
        '--base-domain-id', '80',
        '--output-dir', str(tmp_path / 'suite_out'),
        '--no-resource-guard',
    ])
    output_dir, manifest, status = tam.init_suite_state(args, jobs, sys.executable)

    active_domains: set[str] = set()
    seen_domains: list[str] = []
    seen_partitions: list[str] = []
    guard_lock = threading.Lock()
    counter = [0]

    def fake_popen(cmd, cwd=None, env=None, stdout=None, stderr=None, text=None, start_new_session=None):
        domain = env['ROS_DOMAIN_ID']
        partition = env['GZ_PARTITION']
        with guard_lock:
            assert domain not in active_domains, f'Concurrent ROS_DOMAIN_ID collision: {domain}'
            active_domains.add(domain)
            seen_domains.append(domain)
            seen_partitions.append(partition)
            idx = counter[0]
            counter[0] += 1
        run_dir = tmp_path / f'fake_run_{idx}'
        run_dir.mkdir()
        (run_dir / 'config.yaml').write_text('environment: {}\n', encoding='utf-8')
        make_zip(run_dir / 'model.zip', 1000)
        (run_dir / 'replay_buffer.pkl').write_bytes(b'replay')

        def wait_fn():
            time.sleep(0.05)
            with guard_lock:
                active_domains.remove(domain)
            return 0

        return SimpleNamespace(
            pid=1000 + idx,
            stdout=io.StringIO(f'Run: {run_dir}\n'),
            wait=wait_fn,
            poll=lambda: 0,
        )

    monkeypatch.setattr(tam.subprocess, 'Popen', fake_popen)
    orchestrator = tam.SuiteOrchestrator(
        output_dir,
        manifest,
        status,
        python_exe=sys.executable,
        device='cpu',
        checkpoint_every=500,
        max_parallel=3,
        base_domain_id=80,
        auto_resume_retries=0,
        continue_on_error=True,
        use_resource_guard=False,
    )
    code = orchestrator.run(jobs)
    assert code == 0
    assert set(seen_domains) == {'80', '81', '82'}
    assert len(set(seen_partitions)) == len(jobs)
    final_status = json.loads((output_dir / 'status.json').read_text(encoding='utf-8'))
    assert final_status['state'] == 'COMPLETE'
    assert all(e['state'] == 'COMPLETE' and e['completed_steps'] == 1000 for e in final_status['jobs'].values())
    assert (output_dir / 'summary.csv').is_file()


def test_auto_resume_retry_and_resume_dir(monkeypatch, tmp_path):
    specs = tam.select_models('all', ['multi_ladrc_sac'])
    jobs = tam.build_jobs(specs, seeds=[1], steps=2000, mode='train')
    out_dir = tmp_path / 'resume_suite'
    args = tam.parse_args([
        '--models', 'multi_ladrc_sac',
        '--steps', '2000',
        '--seeds', '1',
        '--auto-resume-retries', '1',
        '--output-dir', str(out_dir),
        '--no-resource-guard',
    ])
    output_dir, manifest, status = tam.init_suite_state(args, jobs, sys.executable)

    calls: list[list[str]] = []

    def fake_popen(cmd, **kwargs):
        calls.append(cmd)
        attempt = len(calls)
        run_dir = tmp_path / f'attempt_run_{attempt}'
        run_dir.mkdir()
        (run_dir / 'config.yaml').write_text('environment: {}\n', encoding='utf-8')
        if attempt == 1:
            make_zip(run_dir / 'infrastructure_fault_model.zip', 750)
            (run_dir / 'infrastructure_fault_replay.pkl').write_bytes(b'r750')
            (run_dir / 'infrastructure_fault.json').write_text('{"reason": "timeout"}', encoding='utf-8')
            exit_code = 1
        else:
            assert '--resume' in cmd
            assert '--replay-buffer' in cmd
            make_zip(run_dir / 'model.zip', 2000)
            (run_dir / 'replay_buffer.pkl').write_bytes(b'r2000')
            exit_code = 0
        return SimpleNamespace(
            pid=2000 + attempt,
            stdout=io.StringIO(f'Run: {run_dir}\n'),
            wait=lambda: exit_code,
            poll=lambda: exit_code,
        )

    monkeypatch.setattr(tam.subprocess, 'Popen', fake_popen)
    orchestrator = tam.SuiteOrchestrator(
        output_dir,
        manifest,
        status,
        python_exe=sys.executable,
        device='cpu',
        checkpoint_every=1000,
        max_parallel=1,
        base_domain_id=78,
        auto_resume_retries=1,
        continue_on_error=True,
        use_resource_guard=False,
    )
    assert orchestrator.run(jobs) == 0
    assert len(calls) == 2

    # Running again with --resume-dir should skip the completed job without spawning train.py.
    resume_args = tam.parse_args([
        '--models', 'multi_ladrc_sac',
        '--steps', '2000',
        '--seeds', '1',
        '--resume-dir', str(out_dir),
        '--no-resource-guard',
    ])
    r_dir, r_manifest, r_status = tam.init_suite_state(resume_args, jobs, sys.executable)
    orchestrator2 = tam.SuiteOrchestrator(
        r_dir,
        r_manifest,
        r_status,
        python_exe=sys.executable,
        device='cpu',
        checkpoint_every=1000,
        max_parallel=1,
        base_domain_id=78,
        auto_resume_retries=0,
        continue_on_error=True,
        use_resource_guard=False,
    )
    assert orchestrator2.run(jobs) == 0
    assert len(calls) == 2
