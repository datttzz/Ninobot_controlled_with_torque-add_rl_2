#!/usr/bin/env python3
"""Theo dõi một job resume SAC; đánh giá ba controller bằng run_ablation_suite.py riêng."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import zipfile
import csv
import yaml


def run_milestones(args):
    """Dùng train/evaluation runner hiện có, đóng session trước khi đổi chặng."""
    from experiment_guard import active_jobs, ResourceGuard
    if args.steps not in (50000,70000,100000):
        raise ValueError('--evaluate-milestones target must be 50000,70000 or 100000')
    root=Path(__file__).resolve().parents[1]
    source=Path(args.resume_train_run).resolve()
    config=yaml.safe_load((source/'config.yaml').read_text())
    if config.get('reward',{}).get('version') not in (
            'integrated_tracking_vibration_v2', 'integrated_tracking_vibration_v3'):
        raise ValueError('Milestone run requires the verified NEW-reward model/replay pair')
    if active_jobs():raise RuntimeError(f'Other jobs active: {active_jobs()}')
    output=Path(args.output).resolve();output.mkdir(parents=True,exist_ok=False)
    guard=ResourceGuard(output);guard.check(force=True)
    status=dict(pid=os.getpid(),state='STARTING',source_run=str(source),target_steps=args.steps,
                episodes_per_evaluation=args.episodes,phases={},commands=[],evaluations={})
    child=None
    def save():
        status['updated_utc']=datetime.now(timezone.utc).isoformat()
        temp=output/'status.tmp';temp.write_text(json.dumps(status,indent=2));temp.replace(output/'status.json')
    def execute(command,phase):
        nonlocal child
        guard.check(force=True);status['state']=phase;status['commands'].append(command);save()
        detected=None
        with (output/(phase+'.log')).open('x') as log:
            child=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                   text=True,start_new_session=True,cwd=root)
            status['child_pid']=child.pid;save()
            for line in child.stdout:
                log.write(line);log.flush()
                if line.startswith('Run: '):
                    detected=line.split(': ',1)[1].strip();status['phases'][phase]=detected;save()
            code=child.wait();child.stdout.close()
        if code:raise RuntimeError(f'{phase} exited {code}; saved snapshots/logs are preserved')
        return Path(detected) if detected else None
    try:
        save()
        model,replay=model_pair(source)
        with zipfile.ZipFile(model) as z:completed=json.loads(z.read('data'))['num_timesteps']
        if args.steps<completed:raise ValueError('Target below restored steps')
        for target in (50000,70000,100000):
            if not completed<=target<=args.steps:continue
            if target>completed:
                command=[sys.executable,'-u',str(root/'rl_training/train.py'),'--mode','train',
                    '--map',args.map,'--config',str(source/'config.yaml'),'--resume',str(model),
                    '--replay-buffer',str(replay),'--steps',str(target),'--device',args.device]
                source=execute(command,f'train_{target}')
                if source is None:raise RuntimeError('Training did not print its Run path')
                model,replay=model_pair(source)
                with zipfile.ZipFile(model) as z:completed=json.loads(z.read('data'))['num_timesteps']
                if completed!=target:raise RuntimeError(f'Expected checkpoint {target}, got {completed}')
            evaluation=output/f'evaluate_{target}'
            reference=config['environment'].get('reference_path_file')
            command=[sys.executable,'-u',str(root/'run_ablation_suite.py'),
                '--modes','SAC','--sac-checkpoint',str(model),'--config',str(source/'config.yaml'),
                '--map',args.map,'--episodes',str(args.episodes),'--seed','1',
                '--device',args.device,'--output-root',str(evaluation)]
            if reference:command+=['--reference-path',str(root/reference) if not Path(reference).is_absolute() else reference]
            execute(command,f'evaluate_{target}')
            sys.path.insert(0,str(root))
            from benchmark_pi_pid_sac import load_group,stats
            group=load_group(evaluation/'PI_SAC','PI_SAC',(),.5)
            status['evaluations'][str(target)]=dict(model=str(model),checkpoint=group['checkpoint_proof'],
                episodes=[dict(episode=e['episode'],outcome=e['outcome'],task=e['task_status'],
                               metrics=e['metrics']) for e in group['episodes']],
                infrastructure_audit=group['audit'],
                metrics={key:stats([e['metrics'].get(key) for e in group['episodes']])
                         for key in group['episodes'][0]['metrics']} if group['episodes'] else {})
            (output/'screening_summary.json').write_text(json.dumps(status['evaluations'],indent=2))
            flat=[dict(timesteps=n,metric=k,**v) for n,g in status['evaluations'].items()
                  for k,v in g.get('metrics',{}).items()]
            if flat:
                with (output/'screening_summary.csv').open('w',newline='') as stream:
                    writer=csv.DictWriter(stream,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
            save()
        if completed!=args.steps:raise RuntimeError('Final trained counter differs from requested target')
        status['state']='COMPLETE'
    except KeyboardInterrupt:
        if child and child.poll() is None:child.send_signal(signal.SIGINT);child.wait(timeout=120)
        status['state']='INTERRUPTED'
    except Exception as exc:
        if child and child.poll() is None:child.send_signal(signal.SIGINT);child.wait(timeout=120)
        status.update(state='FAILED',reason=str(exc));raise
    finally:save()


def model_pair(run):
    run = Path(run).resolve()
    for model, replay in (('model.zip', 'replay_buffer.pkl'),
                          ('infrastructure_fault_model.zip', 'infrastructure_fault_replay.pkl'),
                          ('exception_model.zip', 'exception_replay.pkl'),
                          ('interrupted_model.zip', 'interrupted_replay.pkl')):
        if (run/model).is_file() and (run/replay).is_file():
            return run/model, run/replay
    for model in sorted((run/'checkpoints').glob('sac_*_steps.zip'),
                        key=lambda p: int(p.stem.split('_')[1]), reverse=True):
        replay = model.with_name(model.name.replace('sac_', 'sac_replay_buffer_').replace('.zip', '.pkl'))
        if replay.is_file():
            return model, replay
    raise ValueError(f'No paired model/replay in {run}')


def main():
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume-train-run',required=True)
    parser.add_argument('--map',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--steps',type=int,default=50000000)
    parser.add_argument('--checkpoint-every',type=int,default=100000)
    parser.add_argument('--device',choices=['cpu','cuda','auto'],default='cuda')
    parser.add_argument('--evaluate-milestones',action='store_true',
                        help='New reward only: train/evaluate sequentially at 50k,70k,100k')
    parser.add_argument('--episodes',type=int,default=3)
    args=parser.parse_args()
    if min(args.steps,args.checkpoint_every)<=0:parser.error('steps/checkpoint-every must be positive')
    if args.episodes<=0:parser.error('episodes must be positive')
    if args.evaluate_milestones:
        return run_milestones(args)
    source=Path(args.resume_train_run).resolve();model,replay=model_pair(source)
    with zipfile.ZipFile(model) as archive:completed=json.loads(archive.read('data'))['num_timesteps']
    if args.steps<completed:parser.error('Target below restored timestep count')
    output=Path(args.output).resolve();output.mkdir(parents=True,exist_ok=False)
    status=dict(pid=os.getpid(),state='TRAIN',target_steps=args.steps,phases={},train_log='train.log',
                restored_steps=completed,source_run=str(source))
    def save():
        status['updated_utc']=datetime.now(timezone.utc).isoformat()
        temp=output/'status.tmp';temp.write_text(json.dumps(status,indent=2));temp.replace(output/'status.json')
    save();child=None
    try:
        command=[sys.executable,'-u',str(Path(__file__).parent/'train.py'),'--mode','train',
                 '--map',args.map,'--config',str(source/'config.yaml'),'--resume',str(model),
                 '--replay-buffer',str(replay),'--steps',str(args.steps),
                 '--checkpoint-every',str(args.checkpoint_every),'--device',args.device]
        with (output/'train.log').open('w') as log:
            child=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,start_new_session=True)
            status['child_pid']=child.pid;save()
            for line in child.stdout:
                log.write(line);log.flush()
                if line.startswith('Run: '):status['phases']['train']=line.split(': ',1)[1].strip();save()
            code=child.wait();child.stdout.close()
            if code:raise RuntimeError(f'Train exited {code}; see {output/"train.log"}')
        status['state']='COMPLETE'
    except KeyboardInterrupt:
        if child and child.poll() is None:child.send_signal(signal.SIGINT);child.wait(timeout=120)
        status['state']='INTERRUPTED'
    except Exception as exc:
        status.update(state='FAILED',reason=str(exc));raise
    finally:save()


if __name__=='__main__':main()
