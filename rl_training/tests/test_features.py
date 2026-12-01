from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features import calculate_reward, imu_features, path_features, TimedSamples, SensorWindowError


def test_signed_error_progress_and_heading():
    e, heading, progress, remaining = path_features(0.5, -0.1, 0, [(0, 0), (1, 0)])
    assert (e, heading, progress, remaining) == pytest.approx((-0.1, 0, 0.5, 0.5))


def test_gravity_removed_at_rest_and_when_tilted():
    acceleration, roll, pitch = imu_features([0, 0, 9.80665], [0, 0, 0, 1])
    assert acceleration == pytest.approx([0, 0, 0])
    angle = 0.2
    q = [0, np.sin(angle/2), 0, np.cos(angle/2)]
    gravity = [-9.80665*np.sin(angle), 0, 9.80665*np.cos(angle)]
    acceleration, roll, pitch = imu_features(gravity, q)
    assert acceleration == pytest.approx([0, 0, 0], abs=1e-9)
    assert pitch == pytest.approx(angle)


def test_failure_dominates_stationary_reward():
    weights = dict(progress=20, cross_track=8, heading=0.5, vibration=0.02,
                   effort=0.01, smoothness=0.01, time=0.05, success=30, failure=-30)
    reward, terms = calculate_reward(0, 0, 0, 0, np.zeros(3), np.zeros(2),
                                     np.zeros(2), 0.1, None, weights)
    assert reward < 0  # Standing still must not collect positive reward.
    failed, _ = calculate_reward(0, 0.02, 0.21, 0, np.zeros(3), np.zeros(2),
                                np.zeros(2), 0.1, 'FAILED', weights)
    assert failed < -29


def test_source_window_integrates_squares_not_squared_average_and_consumes_once():
    window=TimedSamples(.03)
    window.append(0.,[2.]);window.reset(0.)
    window.append(.02,[-2.]);window.append(.04,[2.])
    result=window.consume(0.,.04)
    assert result['squared_integral']==pytest.approx([.16])
    assert len(result['samples'])==2
    window.append(.06,[-2.])
    assert window.consume(.04,.06)['squared_integral']==pytest.approx([.08])
    with pytest.raises(SensorWindowError,match='noncontiguous'):
        window.consume(.04,.06)


def test_source_filter_uses_source_dt_and_reset_discards_old_filter():
    window=TimedSamples(.03,cutoff_hz=5.)
    window.append(0.,[0.]);window.reset(0.)
    window.append(.02,[1.]);window.append(.04,[1.])
    result=window.consume(0.,.04)
    alpha=window.tau/(window.tau+.02)
    assert result['squared_integral']==pytest.approx([.02*(1-alpha)**2])
    window.append(1.,[3.]);window.reset(1.)
    window.append(1.02,[3.])
    assert window.consume(1.,1.02)['squared_integral']==pytest.approx([9*.02])


@pytest.mark.parametrize('fault',['gap','rewind','conflict','overflow','missing'])
def test_bad_sensor_windows_do_not_become_zero_reward(fault):
    window=TimedSamples(.03,capacity=2)
    window.append(0.,[1.]);window.reset(0.)
    if fault=='gap':window.append(.05,[1.])
    elif fault=='rewind':window.append(-.01,[1.])
    elif fault=='conflict':window.append(0.,[2.])
    elif fault=='overflow':
        for t in [.01,.02,.03]:window.append(t,[1.])
    with pytest.raises(SensorWindowError):window.consume(0.,.05)


def test_identical_duplicate_is_counted_but_not_integrated_twice():
    window=TimedSamples(.03);window.append(0.,[2.]);window.reset(0.)
    window.append(.02,[2.]);window.append(.02,[2.])
    r=window.consume(0.,.02)
    assert r['duplicates']==1 and len(r['samples'])==1
    assert r['squared_integral']==pytest.approx([.08])


def test_integrated_reward_has_known_units_no_second_dt_and_sum_matches():
    weights=dict(version='integrated_tracking_vibration_v2',progress=20.,tracking=1.,
        vibration=1.,cross_track_ref_m=.05,heading_ref_rad=.25,ay_ref_m_s2=2.,az_ref_m_s2=3.,
        effort=.01,smoothness=.01,time=.05,success=30.,failure=-30.)
    integrals=dict(covered_s=.1,pose_squared_s=[.05**2*.1,.25**2*.1],
                   imu_squared_s=[999.,2**2*.1,3**2*.1])
    reward,terms=calculate_reward(0.,.02,999.,999.,np.ones(3)*999.,
        np.zeros(2),np.zeros(2),.1,None,weights,integrals=integrals)
    assert terms['cross_track']==pytest.approx(-.05)
    assert terms['heading']==pytest.approx(-.05)
    assert terms['vibration']==pytest.approx(-.1)
    assert reward==pytest.approx(.4-.05-.05-.1-.005)
    assert reward==sum(terms.values())
    with pytest.raises(SensorWindowError):
        calculate_reward(0,0,0,0,np.zeros(3),np.zeros(2),np.zeros(2),.1,None,weights)
