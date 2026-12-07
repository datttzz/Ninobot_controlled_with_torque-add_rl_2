#!/usr/bin/env python3
"""Evaluate PI, PI+SAC 50K, PI+SAC 70K, and PI+SAC 100K (Method A) across all 3 maps.

Runs 5 deterministic episodes (seeds 1-5) per (map, controller) = 60 episodes total,
saves full manifest/CSVs/JSON, and exports a standalone HTML report with SVG charts.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from html import escape
from io import StringIO
import json
import math
import os
from pathlib import Path
import shutil
from statistics import mean, median, stdev
import subprocess
import sys
import threading
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
PYTHON = str(ROOT / 'rl_training/.venv/bin/python')
_LEGACY_CONFIG = ROOT / 'rl_training/runs/train_20261129_153233_968901/config.yaml'
CONFIG = _LEGACY_CONFIG if _LEGACY_CONFIG.exists() else (ROOT / 'rl_training/config/multi_terrain_075ms/sac.yaml')

MAPS = [
    ('long_hall', 'Dây cáp chéo (long_hall)', 'maps/hall_01.yaml', 'long_hall.sdf'),
    ('ramp_7cm', 'Dốc 7 cm + Gờ vòm (ramp_7cm)', 'maps/hall_ramp_7cm.yaml', 'long_hall_ramp_7cm.sdf'),
    ('pothole_2cm', 'Ổ gà tròn & Rãnh 2 cm (pothole_2cm)', 'maps/hall_pothole_2cm.yaml', 'long_hall_pothole_2cm.sdf'),
]

SUITES = {
    '50k_100k': {
        'controllers': [
            ('PI', 'PI (0%)', 'baseline', None),
            ('SAC_50K', 'PI + SAC 50K', 'evaluate', 'rl_training/runs/train_20261129_024337_722174/checkpoints/step_50000/model.zip'),
            ('SAC_70K', 'PI + SAC 70K', 'evaluate', 'rl_training/runs/train_20261129_130413_649672/checkpoints/step_70000/model.zip'),
            ('SAC_100K', 'PI + SAC 100K', 'evaluate', 'rl_training/runs/train_20261129_153233_968901/checkpoints/step_100000/model.zip'),
        ],
        'out_dir': ROOT / 'rl_training/runs/eval_ours_075ms_3maps',
        'title_short': '50K · 70K · 100K',
        'report_name': 'bao_cao_PI_vs_Ours_50K_70K_100K_3_map.html',
    },
    '100k_150k': {
        'controllers': [
            ('PI', 'PI (0%)', 'baseline', None),
            ('SAC_100K', 'PI + SAC 100K', 'evaluate', 'rl_training/runs/train_20261129_153233_968901/checkpoints/step_100000/model.zip'),
            ('SAC_125K', 'PI + SAC 125K', 'evaluate', 'rl_training/runs/train_20261129_190446_455510/checkpoints/step_125000/model.zip'),
            ('SAC_150K', 'PI + SAC 150K', 'evaluate', 'rl_training/runs/train_20261130_002427_694805/checkpoints/step_150000/model.zip'),
        ],
        'out_dir': ROOT / 'rl_training/runs/eval_ours_075ms_3maps_100k_150k',
        'title_short': '100K · 125K · 150K',
        'report_name': 'bao_cao_PI_vs_Ours_100K_125K_150K_3_map.html',
    },
    'classical_vs_ours': {
        'controllers': [
            ('PI', 'PI (0%)', 'baseline', None),
            ('PID', 'PID', 'baseline', None),
            ('ADRC', 'LADRC / ESO', 'baseline', None),
            ('SAC_100K', 'PI + SAC 100K (Ours)', 'evaluate', 'rl_training/runs/train_20261129_153233_968901/checkpoints/step_100000/model.zip'),
        ],
        'effort_drive_configs': {
            'PID': 'rl_training/config/multi_terrain_075ms/effort_drive_pid.yaml',
            'ADRC': 'rl_training/config/multi_terrain_075ms/effort_drive_adrc.yaml',
        },
        'out_dir': ROOT / 'rl_training/runs/eval_classical_vs_ours_075ms_3maps',
        'title_short': 'PI · PID · LADRC/ESO · Ours 100K',
        'report_name': 'bao_cao_PI_PID_ADRC_vs_Ours_3_map.html',
    },
    'classical_all': {
        'controllers': [
            ('PI', 'PI', 'baseline', None),
            ('PID', 'PID', 'baseline', None),
            ('LQR', 'LQR / LQI', 'baseline', None),
            ('SMC', 'SMC (ISMC)', 'baseline', None),
            ('ADRC', 'LADRC / ESO', 'baseline', None),
            ('SAC_100K', 'PI + SAC 100K', 'evaluate', 'rl_training/runs/train_20261129_153233_968901/checkpoints/step_100000/model.zip'),
        ],
        'effort_drive_configs': {
            'PID': 'rl_training/config/multi_terrain_075ms/effort_drive_pid.yaml',
            'LQR': 'rl_training/config/multi_terrain_075ms/effort_drive_lqr.yaml',
            'SMC': 'rl_training/config/multi_terrain_075ms/effort_drive_smc.yaml',
            'ADRC': 'rl_training/config/multi_terrain_075ms/effort_drive_adrc.yaml',
        },
        'out_dir': ROOT / 'rl_training/runs/eval_classical_all_075ms_3maps',
        'title_short': 'PI · PID · LQR · SMC · LADRC · PI+SAC',
        'report_name': 'bao_cao_6_bo_dieu_khien_3_map.html',
    },
    'full_comparison': {
        'controllers': [
            ('PI', 'PI', 'baseline', None),
            ('PID', 'PID', 'baseline', None),
            ('LQR', 'LQR / LQI', 'baseline', None),
            ('SMC', 'SMC (ISMC)', 'baseline', None),
            ('ADRC', 'LADRC/ESO (wc=30)', 'baseline', None),
            ('ADRC_BS', 'LADRC/ESO (wc=18)', 'baseline', None),
            ('LADRC_SAC_100K', 'LADRC/ESO + SAC 100K', 'evaluate', 'rl_training/runs/train_20261201_052330_901467/checkpoints/step_100000/model.zip'),
        ],
        'effort_drive_configs': {
            'PI': 'rl_training/config/multi_terrain_075ms/effort_drive.yaml',
            'PID': 'rl_training/config/multi_terrain_075ms/effort_drive_pid.yaml',
            'LQR': 'rl_training/config/multi_terrain_075ms/effort_drive_lqr.yaml',
            'SMC': 'rl_training/config/multi_terrain_075ms/effort_drive_smc.yaml',
            'ADRC': 'rl_training/config/multi_terrain_075ms/effort_drive_adrc.yaml',
            'ADRC_BS': 'rl_training/config/multi_terrain_075ms/effort_drive_adrc_bs.yaml',
        },
        'train_configs': {
            'LADRC_SAC_100K': 'rl_training/runs/train_20261201_052330_901467/checkpoints/step_100000/config.yaml',
        },
        'out_dir': ROOT / 'rl_training/runs/eval_full_comparison_075ms_3maps',
        'title_short': 'PI · PID · LQR · SMC · LADRC (wc30/18) · LADRC+SAC 100K',
        'report_name': 'bao_cao_so_sanh_7_model_3_map.html',
    },
    'ladrc_decoupled_v3': {
        'controllers': [
            ('PID', 'PID', 'baseline', None),
            ('LQR', 'LQR / LQI', 'baseline', None),
            ('SMC', 'SMC (ISMC)', 'baseline', None),
            ('ADRC', 'LADRC/ESO (wc=30)', 'baseline', None),
            ('LADRC_SAC_100K', 'LADRC+SAC v1 (100K)', 'evaluate', 'rl_training/runs/train_20261201_052330_901467/checkpoints/step_100000/model.zip'),
            ('DEC_SAC_V3_50K', 'Decoupled ADRC+SAC v3 (50K)', 'evaluate', 'rl_training/runs/train_20261202_030051_330872/checkpoints/step_50000/model.zip'),
            ('DEC_SAC_V3_100K', 'Decoupled ADRC+SAC v3 (100K)', 'evaluate', 'rl_training/runs/train_20261202_030051_330872/checkpoints/step_100000/model.zip'),
        ],
        'effort_drive_configs': {
            'PID': 'rl_training/config/multi_terrain_075ms/effort_drive_pid.yaml',
            'LQR': 'rl_training/config/multi_terrain_075ms/effort_drive_lqr.yaml',
            'SMC': 'rl_training/config/multi_terrain_075ms/effort_drive_smc.yaml',
            'ADRC': 'rl_training/config/multi_terrain_075ms/effort_drive_adrc.yaml',
        },
        'train_configs': {
            'LADRC_SAC_100K': 'rl_training/runs/train_20261201_052330_901467/checkpoints/step_100000/config.yaml',
            'DEC_SAC_V3_50K': 'rl_training/runs/train_20261202_030051_330872/checkpoints/step_50000/config.yaml',
            'DEC_SAC_V3_100K': 'rl_training/runs/train_20261202_030051_330872/checkpoints/step_100000/config.yaml',
        },
        'out_dir': ROOT / 'rl_training/runs/eval_ladrc_decoupled_v3_50k_100k_3maps',
        'title_short': 'PID · LQR · SMC · LADRC · Decoupled ADRC+SAC v3 (50K & 100K)',
        'report_name': 'bao_cao_so_sanh_ladrc_decoupled_v3_50k_100k_3_map.html',
    },
    'ladrc_decoupled_v3_smooth': {
        'controllers': [
            ('PID', 'PID', 'baseline', None),
            ('LQR', 'LQR / LQI', 'baseline', None),
            ('SMC', 'SMC (ISMC)', 'baseline', None),
            ('ADRC', 'LADRC/ESO (wc=30)', 'baseline', None),
            ('DEC_SAC_V3_50K', 'Dec ADRC+SAC v3 50K (raw)', 'evaluate', 'rl_training/runs/train_20261202_030051_330872/checkpoints/step_50000/model.zip'),
            ('DEC_SAC_V3_50K_SMOOTH', 'Dec ADRC+SAC v3 50K (Opt1)', 'evaluate', 'rl_training/runs/train_20261202_030051_330872/checkpoints/step_50000/model.zip'),
        ],
        'effort_drive_configs': {
            'PID': 'rl_training/config/multi_terrain_075ms/effort_drive_pid.yaml',
            'LQR': 'rl_training/config/multi_terrain_075ms/effort_drive_lqr.yaml',
            'SMC': 'rl_training/config/multi_terrain_075ms/effort_drive_smc.yaml',
            'ADRC': 'rl_training/config/multi_terrain_075ms/effort_drive_adrc.yaml',
            'DEC_SAC_V3_50K_SMOOTH': 'rl_training/config/multi_terrain_075ms/effort_drive_adrc_decoupled_smooth.yaml',
        },
        'train_configs': {
            'DEC_SAC_V3_50K': 'rl_training/runs/train_20261202_030051_330872/checkpoints/step_50000/config.yaml',
            'DEC_SAC_V3_50K_SMOOTH': 'rl_training/runs/train_20261202_030051_330872/checkpoints/step_50000/config.yaml',
        },
        'out_dir': ROOT / 'rl_training/runs/eval_ladrc_decoupled_v3_50k_opt1_smooth_3maps',
        'title_short': 'PID · LQR · SMC · LADRC · Dec ADRC+SAC v3 50K (Raw vs Opt1)',
        'report_name': 'bao_cao_so_sanh_50k_opt1_smooth_3_map.html',
    },
    'ladrc_decoupled_v3_nyquist': {
        'controllers': [
            ('PID', 'PID', 'baseline', None),
            ('LQR', 'LQR / LQI', 'baseline', None),
            ('SMC', 'SMC (ISMC)', 'baseline', None),
            ('ADRC', 'LADRC/ESO (wc=30)', 'baseline', None),
            ('DEC_SAC_V3_50K', 'Dec ADRC+SAC v3 50K (wo=345)', 'evaluate', 'rl_training/runs/train_20261202_030051_330872/checkpoints/step_50000/model.zip'),
            ('DEC_SAC_V3_50K_NYQ', 'Dec ADRC+SAC v3 50K (wo=180)', 'evaluate', 'rl_training/runs/train_20261202_030051_330872/checkpoints/step_50000/model.zip'),
        ],
        'effort_drive_configs': {
            'PID': 'rl_training/config/multi_terrain_075ms/effort_drive_pid.yaml',
            'LQR': 'rl_training/config/multi_terrain_075ms/effort_drive_lqr.yaml',
            'SMC': 'rl_training/config/multi_terrain_075ms/effort_drive_smc.yaml',
            'ADRC': 'rl_training/config/multi_terrain_075ms/effort_drive_adrc.yaml',
            'DEC_SAC_V3_50K_NYQ': 'rl_training/config/multi_terrain_075ms/effort_drive_adrc_decoupled_nyquist.yaml',
        },
        'train_configs': {
            'DEC_SAC_V3_50K': 'rl_training/runs/train_20261202_030051_330872/checkpoints/step_50000/config.yaml',
            'DEC_SAC_V3_50K_NYQ': 'rl_training/runs/train_20261202_030051_330872/checkpoints/step_50000/config.yaml',
        },
        'out_dir': ROOT / 'rl_training/runs/eval_ladrc_decoupled_v3_50k_wo180_3maps',
        'title_short': 'PID · LQR · SMC · LADRC · Dec ADRC+SAC v3 50K (wo=345 vs wo=180)',
        'report_name': 'bao_cao_so_sanh_50k_wo180_3_map.html',
    },
    'ladrc_decoupled_v3_release': {
        'controllers': [
            ('PID', 'PID', 'baseline', None),
            ('LQR', 'LQR / LQI', 'baseline', None),
            ('SMC', 'SMC (ISMC)', 'baseline', None),
            ('ADRC', 'LADRC/ESO (wc=30)', 'baseline', None),
            ('DEC_SAC_V3_50K', 'Dec ADRC+SAC v3 50K (raw)', 'evaluate', 'rl_training/runs/train_20261202_030051_330872/checkpoints/step_50000/model.zip'),
            ('DEC_SAC_V3_50K_REL', 'Dec ADRC+SAC v3 50K (Rel)', 'evaluate', 'rl_training/runs/train_20261202_030051_330872/checkpoints/step_50000/model.zip'),
        ],
        'effort_drive_configs': {
            'PID': 'rl_training/config/multi_terrain_075ms/effort_drive_pid.yaml',
            'LQR': 'rl_training/config/multi_terrain_075ms/effort_drive_lqr.yaml',
            'SMC': 'rl_training/config/multi_terrain_075ms/effort_drive_smc.yaml',
            'ADRC': 'rl_training/config/multi_terrain_075ms/effort_drive_adrc.yaml',
            'DEC_SAC_V3_50K_REL': 'rl_training/config/multi_terrain_075ms/effort_drive_adrc_decoupled_release.yaml',
        },
        'train_configs': {
            'DEC_SAC_V3_50K': 'rl_training/runs/train_20261202_030051_330872/checkpoints/step_50000/config.yaml',
            'DEC_SAC_V3_50K_REL': 'rl_training/runs/train_20261202_030051_330872/checkpoints/step_50000/config.yaml',
        },
        'out_dir': ROOT / 'rl_training/runs/eval_ladrc_decoupled_v3_50k_release_3maps',
        'title_short': 'PID · LQR · SMC · LADRC · Dec ADRC+SAC v3 50K (Braking Release)',
        'report_name': 'bao_cao_so_sanh_50k_release_3_map.html',
    },
    'ladrc_decoupled_v3_damped': {
        'controllers': [
            ('PID', 'PID', 'baseline', None),
            ('LQR', 'LQR / LQI', 'baseline', None),
            ('SMC', 'SMC (ISMC)', 'baseline', None),
            ('ADRC', 'LADRC/ESO (wc=30)', 'baseline', None),
            ('DEC_SAC_V3_50K', 'Dec ADRC+SAC v3 50K (wo=345)', 'evaluate', 'rl_training/runs/train_20261202_030051_330872/checkpoints/step_50000/model.zip'),
            ('DEC_SAC_V3_50K_NYQ', 'Dec ADRC+SAC v3 50K (wc115/wo180)', 'evaluate', 'rl_training/runs/train_20261202_030051_330872/checkpoints/step_50000/model.zip'),
            ('DEC_SAC_V3_50K_DAMPED', 'Dec ADRC+SAC v3 50K (wc80/wo160)', 'evaluate', 'rl_training/runs/train_20261202_030051_330872/checkpoints/step_50000/model.zip'),
        ],
        'effort_drive_configs': {
            'PID': 'rl_training/config/multi_terrain_075ms/effort_drive_pid.yaml',
            'LQR': 'rl_training/config/multi_terrain_075ms/effort_drive_lqr.yaml',
            'SMC': 'rl_training/config/multi_terrain_075ms/effort_drive_smc.yaml',
            'ADRC': 'rl_training/config/multi_terrain_075ms/effort_drive_adrc.yaml',
            'DEC_SAC_V3_50K_NYQ': 'rl_training/config/multi_terrain_075ms/effort_drive_adrc_decoupled_nyquist.yaml',
            'DEC_SAC_V3_50K_DAMPED': 'rl_training/config/multi_terrain_075ms/effort_drive_adrc_decoupled_damped.yaml',
        },
        'train_configs': {
            'DEC_SAC_V3_50K': 'rl_training/runs/train_20261202_030051_330872/checkpoints/step_50000/config.yaml',
            'DEC_SAC_V3_50K_NYQ': 'rl_training/runs/train_20261202_030051_330872/checkpoints/step_50000/config.yaml',
            'DEC_SAC_V3_50K_DAMPED': 'rl_training/runs/train_20261202_030051_330872/checkpoints/step_50000/config.yaml',
        },
        'out_dir': ROOT / 'rl_training/runs/eval_ladrc_decoupled_v3_50k_wc80_wo160_3maps',
        'title_short': 'PID · LQR · SMC · LADRC · Dec ADRC+SAC v3 50K (wo345 vs wo180 vs wc80/wo160)',
        'report_name': 'bao_cao_so_sanh_50k_wc80_wo160_3_map.html',
    },
    'ladrc_decoupled_v3_ft_wo180': {
        'controllers': [
            ('PID', 'PID', 'baseline', None),
            ('LQR', 'LQR / LQI', 'baseline', None),
            ('SMC', 'SMC (ISMC)', 'baseline', None),
            ('ADRC', 'LADRC/ESO (wc=30)', 'baseline', None),
            ('DEC_SAC_V3_50K', 'Dec ADRC+SAC v3 50K (wo=345)', 'evaluate', 'rl_training/runs/train_20261202_030051_330872/checkpoints/step_50000/model.zip'),
            ('DEC_SAC_V3_50K_NYQ', 'Dec ADRC+SAC v3 50K (wo=180 pre-FT)', 'evaluate', 'rl_training/runs/train_20261202_030051_330872/checkpoints/step_50000/model.zip'),
            ('DEC_SAC_V3_FT15K', 'Dec ADRC+SAC v3 FT 15K (wo=180)', 'evaluate', 'rl_training/runs/train_20261202_184500_786198/checkpoints/step_15000/model.zip'),
            ('DEC_SAC_V3_FT30K', 'Dec ADRC+SAC v3 FT 30K (wo=180)', 'evaluate', 'rl_training/runs/train_20261202_184500_786198/checkpoints/step_30000/model.zip'),
        ],
        'effort_drive_configs': {
            'PID': 'rl_training/config/multi_terrain_075ms/effort_drive_pid.yaml',
            'LQR': 'rl_training/config/multi_terrain_075ms/effort_drive_lqr.yaml',
            'SMC': 'rl_training/config/multi_terrain_075ms/effort_drive_smc.yaml',
            'ADRC': 'rl_training/config/multi_terrain_075ms/effort_drive_adrc.yaml',
            'DEC_SAC_V3_50K_NYQ': 'rl_training/config/multi_terrain_075ms/effort_drive_adrc_decoupled_nyquist.yaml',
            'DEC_SAC_V3_FT15K': 'rl_training/config/multi_terrain_075ms/effort_drive_adrc_decoupled_nyquist.yaml',
            'DEC_SAC_V3_FT30K': 'rl_training/config/multi_terrain_075ms/effort_drive_adrc_decoupled_nyquist.yaml',
        },
        'train_configs': {
            'DEC_SAC_V3_50K': 'rl_training/runs/train_20261202_030051_330872/checkpoints/step_50000/config.yaml',
            'DEC_SAC_V3_50K_NYQ': 'rl_training/runs/train_20261202_030051_330872/checkpoints/step_50000/config.yaml',
            'DEC_SAC_V3_FT15K': 'rl_training/runs/train_20261202_184500_786198/checkpoints/step_15000/config.yaml',
            'DEC_SAC_V3_FT30K': 'rl_training/runs/train_20261202_184500_786198/checkpoints/step_30000/config.yaml',
        },
        'out_dir': ROOT / 'rl_training/runs/eval_ladrc_decoupled_v3_ft_wo180_3maps',
        'title_short': 'PID · LQR · SMC · LADRC · Dec ADRC+SAC v3 (50K vs FT-15K vs FT-30K)',
        'report_name': 'bao_cao_so_sanh_ft_wo180_15k_30k_3_map.html',
    },
    'ladrc_decoupled_v3_opt1_wc100b115': {
        'controllers': [
            ('PID', 'PID', 'baseline', None),
            ('LQR', 'LQR / LQI', 'baseline', None),
            ('SMC', 'SMC (ISMC)', 'baseline', None),
            ('ADRC', 'LADRC/ESO (wc=30)', 'baseline', None),
            ('PURE_B115', 'Pure wc100/wo240 b1.15', 'baseline', None),
            ('OPT1_30K', 'Opt1 SAC v3 30K (b1.15)', 'evaluate', 'rl_training/runs/train_20261203_083201_392932/checkpoints/step_30000/model.zip'),
            ('OPT1_50K', 'Opt1 SAC v3 50K (b1.15)', 'evaluate', 'rl_training/runs/train_20261203_083201_392932/checkpoints/step_50000/model.zip'),
            ('OPT1_70K', 'Opt1 SAC v3 70K (b1.15)', 'evaluate', 'rl_training/runs/train_20261203_143220_366276/checkpoints/step_70000/model.zip'),
            ('OPT1_100K', 'Opt1 SAC v3 100K (b1.15)', 'evaluate', 'rl_training/runs/train_20261203_181748_612956/checkpoints/step_100000/model.zip'),
        ],
        'effort_drive_configs': {
            'PID': 'rl_training/config/multi_terrain_075ms/effort_drive_pid.yaml',
            'LQR': 'rl_training/config/multi_terrain_075ms/effort_drive_lqr.yaml',
            'SMC': 'rl_training/config/multi_terrain_075ms/effort_drive_smc.yaml',
            'ADRC': 'rl_training/config/multi_terrain_075ms/effort_drive_adrc.yaml',
            'PURE_B115': 'rl_training/config/multi_terrain_075ms/effort_drive_adrc_decoupled_wc100_wo240_b115.yaml',
            'OPT1_30K': 'rl_training/config/multi_terrain_075ms/effort_drive_adrc_decoupled_wc100_wo240_b115.yaml',
            'OPT1_50K': 'rl_training/config/multi_terrain_075ms/effort_drive_adrc_decoupled_wc100_wo240_b115.yaml',
            'OPT1_70K': 'rl_training/config/multi_terrain_075ms/effort_drive_adrc_decoupled_wc100_wo240_b115.yaml',
            'OPT1_100K': 'rl_training/config/multi_terrain_075ms/effort_drive_adrc_decoupled_wc100_wo240_b115.yaml',
        },
        'train_configs': {
            'OPT1_30K': 'rl_training/runs/train_20261203_083201_392932/checkpoints/step_30000/config.yaml',
            'OPT1_50K': 'rl_training/runs/train_20261203_083201_392932/checkpoints/step_50000/config.yaml',
            'OPT1_70K': 'rl_training/runs/train_20261203_143220_366276/checkpoints/step_70000/config.yaml',
            'OPT1_100K': 'rl_training/runs/train_20261203_181748_612956/checkpoints/step_100000/config.yaml',
        },
        'out_dir': ROOT / 'rl_training/runs/eval_ladrc_decoupled_v3_opt1_wc100b115_3maps',
        'title_short': 'PID · LQR · SMC · LADRC · Pure b1.15 · Opt1 SAC v3 (30K / 50K / 70K / 100K)',
        'report_name': 'bao_cao_so_sanh_opt1_wc100b115_30k_50k_70k_100k_3_map.html',
    },
}

CONTROLLERS = SUITES['50k_100k']['controllers']

COLORS = {
    'PI': '#0c5b87',
    'PID': '#6366f1',
    'LQR': '#0ea5e9',
    'SMC': '#e11d48',
    'ADRC': '#d97706',
    'ADRC_BS': '#f59e0b',
    'PURE_B115': '#475569',
    'OPT1_30K': '#14b8a6',
    'OPT1_50K': '#0d9488',
    'OPT1_70K': '#059669',
    'OPT1_100K': '#15803d',
    'LADRC_SAC_100K': '#8b5cf6',
    'DEC_SAC_V3_50K': '#0d9488',
    'DEC_SAC_V3_50K_SMOOTH': '#15803d',
    'DEC_SAC_V3_50K_NYQ': '#059669',
    'DEC_SAC_V3_50K_REL': '#047857',
    'DEC_SAC_V3_50K_DAMPED': '#10b981',
    'DEC_SAC_V3_FT15K': '#0284c7',
    'DEC_SAC_V3_FT30K': '#15803d',
    'DEC_SAC_V3_100K': '#16a34a',
    'SAC_50K': '#d97706',
    'SAC_70K': '#7c3aed',
    'SAC_100K': '#059669',
    'SAC_125K': '#d97706',
    'SAC_150K': '#dc2626',
}

RADIUS, TRACK = 0.0625, 0.34273666


def weighted_rms(values, weights):
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    if len(v) == 0 or w.sum() <= 0:
        return float('nan')
    return float(np.sqrt(np.average(v ** 2, weights=w)))


def weighted_quantile(values, weights, q):
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    if len(v) == 0 or w.sum() <= 0:
        return float('nan')
    idx = np.argsort(v)
    v, w = v[idx], w[idx]
    cdf = np.cumsum(w) / w.sum()
    return float(np.interp(q, cdf, v))


def run_cell(map_key, map_yaml, world_sdf, ctrl_key, mode, model_rel, out_dir, episodes, seed, domain_id,
             effort_drive_cfg=None, train_cfg=None, numa_node=None):
    log_path = out_dir / f'{map_key}_{ctrl_key}.log'
    cfg_path = str(ROOT / train_cfg) if train_cfg is not None else str(CONFIG)
    cmd = []
    if numa_node is not None and shutil.which('numactl'):
        cmd += ['numactl', f'--cpunodebind={numa_node}', f'--membind={numa_node}']
    cmd += [
        PYTHON, '-u', str(ROOT / 'rl_training/train.py'),
        '--mode', mode,
        '--map', str(ROOT / map_yaml),
        '--world', world_sdf,
        '--config', cfg_path,
        '--episodes', str(episodes),
        '--seed', str(seed),
        '--device', 'cpu',
        '--headless',
    ]
    if model_rel is not None:
        cmd += ['--model', str(ROOT / model_rel)]
    if effort_drive_cfg is not None:
        cmd += ['--effort-drive-config', str(ROOT / effort_drive_cfg)]

    for attempt in range(1, 4):
        env = os.environ.copy()
        env['ROS_DOMAIN_ID'] = str(domain_id)
        env['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'
        env['GZ_IP'] = '127.0.0.1'
        env['GZ_PARTITION'] = f'nino_eval_{map_key}_{ctrl_key}_d{domain_id}_{int(time.time())}'

        print(f'>>> [{map_key} | {ctrl_key}] attempt {attempt}/3 (domain={domain_id}, numa={numa_node}) ...', flush=True)
        run_dir = None
        with log_path.open('w', encoding='utf-8') as log:
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                log.write(line)
                log.flush()
                if line.startswith('Run: '):
                    run_dir = line.split('Run: ', 1)[1].strip()
                elif line.startswith('{"episode"'):
                    print(f'    [{map_key} | {ctrl_key}] {line.strip()[:160]}', flush=True)
            code = proc.wait()
        if code == 0 and run_dir is not None:
            eps = sorted(Path(run_dir).glob('episode_*/steps.jsonl'))
            if len(eps) == episodes:
                return run_dir
        print(f'!!! [{map_key} | {ctrl_key}] attempt {attempt} exited {code}, retrying after 5s...', flush=True)
        time.sleep(5)
    raise RuntimeError(f'Failed cell {map_key} / {ctrl_key}; see {log_path}')


def analyze_episode(steps_path: Path, cfg_reward: dict, map_key: str, ctrl_key: str):
    rows = [json.loads(line) for line in steps_path.open(encoding='utf-8')]
    last = rows[-1]
    seed = int(rows[0].get('seed_label') or 0)

    # Pose ZOH samples
    pe, ph, pw = [], [], []
    for row in rows:
        w = row['sensor_windows']['pose']
        samples = [w['left_sample'], *w['samples']]
        s0, s1 = w['start_sim_s'], w['end_sim_s']
        for i, s in enumerate(samples):
            t0 = max(s['stamp_s'], s0)
            t1 = min(samples[i + 1]['stamp_s'], s1) if i + 1 < len(samples) else s1
            dt = max(0.0, t1 - t0)
            if dt > 0:
                pe.append(s['values'][0])
                ph.append(s['values'][1])
                pw.append(dt)

    # IMU ZOH samples (filtered 5 Hz) + vertical jerk d(az)/dt
    ay_list, az_list, roll_g, pitch_g, iw = [], [], [], [], []
    imu_by_stamp = {}
    vib_ay_loss = vib_az_loss = 0.0
    for row in rows:
        w = row['sensor_windows']['imu']
        samples = [w['left_sample'], *w['samples']]
        s0, s1 = w['start_sim_s'], w['end_sim_s']
        for i, s in enumerate(samples):
            imu_by_stamp[float(s['stamp_s'])] = float(s['filtered'][2])
            t0 = max(s['stamp_s'], s0)
            t1 = min(samples[i + 1]['stamp_s'], s1) if i + 1 < len(samples) else s1
            dt = max(0.0, t1 - t0)
            if dt > 0:
                ay, az = s['filtered'][1], s['filtered'][2]
                ay_list.append(ay)
                az_list.append(az)
                roll_g.append(s['gyro'][0])
                pitch_g.append(s['gyro'][1])
                iw.append(dt)
                vib_ay_loss += 0.5 * cfg_reward['vibration'] * dt * (ay / cfg_reward['ay_ref_m_s2']) ** 2
                vib_az_loss += 0.5 * cfg_reward['vibration'] * dt * (az / cfg_reward['az_ref_m_s2']) ** 2

    imu_stamps = sorted(imu_by_stamp)
    jerk_vals, jerk_w = [], []
    for t0, t1 in zip(imu_stamps[:-1], imu_stamps[1:]):
        dt_j = t1 - t0
        if 1e-4 < dt_j <= 0.10:
            jerk_vals.append((imu_by_stamp[t1] - imu_by_stamp[t0]) / dt_j)
            jerk_w.append(dt_j)

    # Control timing samples (50 Hz)
    ctrl_map = {}
    for row in rows:
        for s in row.get('control_timing_samples', []):
            ctrl_map[s['stamp_s']] = s
    ct = sorted(ctrl_map)
    cw = np.diff(ct, prepend=ct[0])
    if len(cw) > 1:
        cw[0] = cw[1]

    res_l = np.array([ctrl_map[t]['residual_accepted_before_slew'][0] for t in ct])
    res_r = np.array([ctrl_map[t]['residual_accepted_before_slew'][1] for t in ct])
    fin_l = np.array([ctrl_map[t]['final_torque_command'][0] for t in ct])
    fin_r = np.array([ctrl_map[t]['final_torque_command'][1] for t in ct])
    torque_sq_pair = 0.5 * (fin_l ** 2 + fin_r ** 2)
    torque_rms_nm = float(np.sqrt(np.average(torque_sq_pair, weights=cw))) if len(ct) > 0 and cw.sum() > 0 else float('nan')
    torque_l2_energy = float(np.sum((fin_l ** 2 + fin_r ** 2) * cw)) if len(ct) > 0 else float('nan')
    speed = RADIUS * 0.5 * np.array([ctrl_map[t]['wheel_velocity'][0] + ctrl_map[t]['wheel_velocity'][1] for t in ct])
    slew_any = np.array([any(ctrl_map[t]['slew_limited']) for t in ct], dtype=float)
    sat_any = np.array([any(ctrl_map[t]['saturated']) for t in ct], dtype=float)

    cmd_res = np.array([r['commanded_residual'] for r in rows], dtype=float)
    sign_flips = int(np.sum((cmd_res[1:, :] * cmd_res[:-1, :]) < -1e-6)) if len(cmd_res) > 1 else 0

    gates = np.array([float(r.get('asymmetric_gate_applied', r.get('asymmetric_gate', 0.0))) for r in rows])
    speed_scales = np.array([float(r.get('commanded_speed_scale', 1.0)) for r in rows])

    rt = Counter()
    for r in rows:
        for k, v in r['reward_terms'].items():
            rt[k] += float(v)
    total_reward = sum(rt.values())

    # Apples-to-apples benchmark reward using shared v2 formula from sac.yaml
    if rows[0].get('reward_version') == 'integrated_tracking_vibration_v2':
        reward_v2 = total_reward
    else:
        reward_v2 = float(rt['terminal'])
        prev_act = np.zeros(2, dtype=float)
        for r in rows:
            ri = r['reward_integrals']
            dt_r = float(ri['covered_s'])
            pose_sq = ri['pose_squared_s']
            imu_sq = ri['imu_squared_s']
            act = np.asarray(r.get('action', [0.0, 0.0]), dtype=float)
            reward_v2 += float(r['reward_terms'].get('progress', 0.0))
            reward_v2 -= 0.5 * cfg_reward['tracking'] * float(pose_sq[0]) / (cfg_reward['cross_track_ref_m'] ** 2)
            reward_v2 -= 0.5 * cfg_reward['tracking'] * float(pose_sq[1]) / (cfg_reward['heading_ref_rad'] ** 2)
            reward_v2 -= 0.5 * cfg_reward['vibration'] * (
                float(imu_sq[1]) / (cfg_reward['ay_ref_m_s2'] ** 2)
                + float(imu_sq[2]) / (cfg_reward['az_ref_m_s2'] ** 2)
            )
            reward_v2 -= cfg_reward['effort'] * float(np.dot(act, act)) * dt_r
            reward_v2 -= cfg_reward['smoothness'] * float(np.sum((act - prev_act) ** 2))
            reward_v2 -= cfg_reward['time'] * dt_r
            prev_act = act

    pe_arr = np.array(pe)
    ay_arr = np.array(ay_list)
    az_arr = np.array(az_list)

    return dict(
        map_key=map_key,
        ctrl_key=ctrl_key,
        seed=seed,
        outcome=last['outcome'],
        nav_success_pct=100.0 if last.get('nav2_succeeded') else 0.0,
        mission_pass_pct=100.0 if last.get('mission_pass') else 0.0,
        steps=len(rows),
        duration_s=float(last['simulation_time']),
        avg_speed_m_s=float(np.average(np.abs(speed), weights=cw)),
        speed_scale_mean=float(speed_scales.mean()),
        reward=total_reward,
        reward_v2=reward_v2,
        reward_progress=rt['progress'],
        reward_cross_track=rt['cross_track'],
        reward_heading=rt['heading'],
        reward_vibration=rt['vibration'],
        vib_ay_loss=vib_ay_loss,
        vib_az_loss=vib_az_loss,
        reward_effort=rt['effort'],
        reward_smoothness=rt['smoothness'],
        reward_time=rt['time'],
        reward_terminal=rt['terminal'],
        amcl_rmse_cm=100.0 * weighted_rms(pe_arr, pw),
        amcl_p95_cm=100.0 * weighted_quantile(np.abs(pe_arr), pw, 0.95),
        amcl_max_cm=100.0 * float(np.max(np.abs(pe_arr))),
        heading_rmse_deg=math.degrees(weighted_rms(ph, pw)),
        amcl_goal_xy_cm=100.0 * float(last.get('amcl_goal_xy_m', float('nan'))),
        ay_rms=weighted_rms(ay_arr, iw),
        ay_peak=float(np.max(np.abs(ay_arr))),
        az_rms=weighted_rms(az_arr, iw),
        az_peak=float(np.max(np.abs(az_arr))),
        jerk_rms=weighted_rms(jerk_vals, jerk_w),
        roll_rate_rms=weighted_rms(roll_g, iw),
        pitch_rate_rms=weighted_rms(pitch_g, iw),
        res_common_rms_nm=weighted_rms(0.5 * (res_l + res_r), cw),
        res_diff_rms_nm=weighted_rms(res_r - res_l, cw),
        final_diff_rms_nm=weighted_rms(fin_r - fin_l, cw),
        torque_rms_nm=torque_rms_nm,
        torque_l2_energy=torque_l2_energy,
        slew_pct=100.0 * float(np.average(slew_any, weights=cw)),
        sat_pct=100.0 * float(np.average(sat_any, weights=cw)),
        gate_mean=float(gates.mean()),
        gate_open_pct=100.0 * float((gates > 0.1).mean()),
        action_sign_flips=float(sign_flips),
        source=str(steps_path),
    )


def fmt(x, d=2):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return 'N/A'
    return f'{x:.{d}f}'.replace('.', ',')


def build_report(out_dir: Path, manifest: dict, suite_cfg: dict):
    controllers = suite_cfg['controllers']
    cfg_reward = yaml.safe_load(CONFIG.read_text(encoding='utf-8'))['reward']
    episodes_all = []
    for map_key, _, _, _ in MAPS:
        for ctrl_key, _, _, _ in controllers:
            run_dir = Path(manifest[map_key][ctrl_key])
            files = sorted(run_dir.glob('episode_*/steps.jsonl'))
            assert len(files) == 5, f'{map_key}/{ctrl_key}: expected 5 episodes, found {len(files)}'
            for f in files:
                episodes_all.append(analyze_episode(f, cfg_reward, map_key, ctrl_key))

    # Write per-episode CSV
    total_eps = len(episodes_all)
    ep_csv_name = f'tung_luot_{total_eps}_episodes.csv'
    ep_csv = out_dir / ep_csv_name
    with ep_csv.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(episodes_all[0].keys()))
        writer.writeheader()
        writer.writerows(episodes_all)

    metric_keys = [
        'mission_pass_pct', 'nav_success_pct', 'reward', 'reward_v2', 'amcl_rmse_cm', 'amcl_p95_cm',
        'amcl_max_cm', 'heading_rmse_deg', 'ay_rms', 'ay_peak', 'az_rms', 'az_peak', 'jerk_rms',
        'vib_ay_loss', 'vib_az_loss', 'roll_rate_rms', 'pitch_rate_rms', 'duration_s',
        'avg_speed_m_s', 'speed_scale_mean', 'res_common_rms_nm', 'res_diff_rms_nm', 'final_diff_rms_nm',
        'slew_pct', 'sat_pct', 'gate_mean', 'gate_open_pct', 'action_sign_flips',
        'reward_progress', 'reward_cross_track', 'reward_heading', 'reward_vibration',
        'reward_effort', 'reward_smoothness', 'reward_time', 'reward_terminal',
    ]

    summary = {'by_map': {}, 'overall': {}}
    summary_rows = []

    def agg(rows):
        out = {}
        for k in metric_keys:
            vals = [r[k] for r in rows if math.isfinite(r[k])]
            out[k] = dict(
                mean=mean(vals) if vals else float('nan'),
                std=stdev(vals) if len(vals) > 1 else 0.0,
                median=median(vals) if vals else float('nan'),
                max=max(vals) if vals else float('nan'),
                n=len(vals),
            )
        return out

    for map_key, map_label, _, _ in MAPS:
        summary['by_map'][map_key] = {}
        for ctrl_key, ctrl_label, _, _ in controllers:
            sub = [r for r in episodes_all if r['map_key'] == map_key and r['ctrl_key'] == ctrl_key]
            st = agg(sub)
            summary['by_map'][map_key][ctrl_key] = st
            for k in metric_keys:
                summary_rows.append(dict(scope=map_key, group=ctrl_key, metric=k, **st[k]))

    for ctrl_key, _, _, _ in controllers:
        sub = [r for r in episodes_all if r['ctrl_key'] == ctrl_key]
        st = agg(sub)
        summary['overall'][ctrl_key] = st
        for k in metric_keys:
            summary_rows.append(dict(scope='ALL_3_MAPS', group=ctrl_key, metric=k, **st[k]))

    sum_csv = out_dir / 'tong_hop_3_map.csv'
    with sum_csv.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['scope', 'group', 'metric', 'mean', 'std', 'median', 'max', 'n'])
        writer.writeheader()
        writer.writerows(summary_rows)
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

    # Print concise terminal summary
    print('\n==================== SUMMARY BY MAP (mean across 5 seeds) ====================')
    for map_key, map_label, _, _ in MAPS:
        print(f'\n--- {map_label} ---')
        print(f"{'Group':<28} {'Pass%':>6} {'RewV2':>8} {'RMSE cm':>8} {'Max cm':>8} {'Ay RMS':>7} {'Az RMS':>7} {'Jerk':>7} {'Slew%':>6} {'SpSc':>5}")
        for ctrl_key, ctrl_label, _, _ in controllers:
            s = summary['by_map'][map_key][ctrl_key]
            print(f"{ctrl_label:<28} {s['mission_pass_pct']['mean']:6.0f} {s['reward_v2']['mean']:8.2f} "
                  f"{s['amcl_rmse_cm']['mean']:8.2f} {s['amcl_max_cm']['mean']:8.2f} "
                  f"{s['ay_rms']['mean']:7.2f} {s['az_rms']['mean']:7.2f} {s['jerk_rms']['mean']:7.1f} "
                  f"{s['slew_pct']['mean']:6.1f} {s['speed_scale_mean']['mean']:5.2f}")

    print('\n--- OVERALL ACROSS ALL 3 MAPS (15 episodes / group) ---')
    print(f"{'Group':<28} {'Pass%':>6} {'RewV2':>8} {'RMSE cm':>8} {'Max cm':>8} {'Ay RMS':>7} {'Az RMS':>7} {'Jerk':>7} {'Slew%':>6} {'SpSc':>5}")
    for ctrl_key, ctrl_label, _, _ in controllers:
        s = summary['overall'][ctrl_key]
        print(f"{ctrl_label:<28} {s['mission_pass_pct']['mean']:6.1f} {s['reward_v2']['mean']:8.2f} "
              f"{s['amcl_rmse_cm']['mean']:8.2f} {s['amcl_max_cm']['mean']:8.2f} "
              f"{s['ay_rms']['mean']:7.2f} {s['az_rms']['mean']:7.2f} {s['jerk_rms']['mean']:7.1f} "
              f"{s['slew_pct']['mean']:6.1f} {s['speed_scale_mean']['mean']:5.2f}")

    # Generate SVG Charts (2x2 grid: Mission Pass %, Cross-track RMSE, RMS Ay, RMS Az + Gate chart)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'svg.fonttype': 'none',
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.0), layout='constrained')
    x = np.arange(len(MAPS))
    n_ctrl = len(controllers)
    w = 0.78 / n_ctrl
    short_maps = ['Dây cáp chéo', 'Dốc 7cm + Gờ vòm', 'Ổ gà tròn + Rãnh 2cm']
    chart_specs = [
        (axes[0, 0], 'mission_pass_pct', 'Tỷ lệ đạt nhiệm vụ (%)', '%'),
        (axes[0, 1], 'amcl_rmse_cm', 'RMSE lệch ngang (cm) — càng thấp càng tốt', 'cm'),
        (axes[1, 0], 'ay_rms', 'RMS gia tốc ngang Ay (m/s²) — càng thấp càng tốt', 'm/s²'),
        (axes[1, 1], 'az_rms', 'RMS gia tốc đứng Az (m/s²) — càng thấp càng tốt', 'm/s²'),
    ]
    for ax, key, title, ylabel in chart_specs:
        for idx, (ck, clabel, _, _) in enumerate(controllers):
            means = [summary['by_map'][mk][ck][key]['mean'] for mk, _, _, _ in MAPS]
            stds = [summary['by_map'][mk][ck][key]['std'] for mk, _, _, _ in MAPS]
            err = None if key == 'mission_pass_pct' else stds
            ax.bar(x + (idx - 0.5 * (n_ctrl - 1)) * w, means, width=w, yerr=err, capsize=2.2,
                   label=clabel, color=COLORS[ck], alpha=0.92)
        ax.set(title=title, xticks=x, xticklabels=short_maps, ylabel=ylabel)
        ax.grid(axis='y', alpha=0.22)
        if key == 'mission_pass_pct':
            ax.set_ylim(0, 115)
    axes[0, 0].legend(frameon=False, fontsize=8.5, ncol=2)
    buf = StringIO()
    fig.savefig(buf, format='svg')
    plt.close(fig)
    svg_main = '<svg role="img" aria-label="So sánh 4 bộ điều khiển trên 3 map"' + buf.getvalue().split('<svg', 1)[1]

    # Build HTML tables per map + overall + per-episode collapsible details
    table_metrics = [
        ('Tỷ lệ đạt nhiệm vụ (%)', 'mission_pass_pct', 1, False),
        ('Reward chuẩn v2 (công bằng)', 'reward_v2', 2, True),
        ('Reward gốc của mô hình', 'reward', 2, True),
        ('RMSE lệch ngang (cm)', 'amcl_rmse_cm', 2, True),
        ('P95 lệch ngang (cm)', 'amcl_p95_cm', 2, True),
        ('Max lệch ngang TB 5 lượt (cm)', 'amcl_max_cm', 2, True),
        ('RMSE lệch hướng (°)', 'heading_rmse_deg', 2, True),
        ('RMS Ay ngang (m/s²)', 'ay_rms', 2, True),
        ('Đỉnh |Ay| TB (m/s²)', 'ay_peak', 2, True),
        ('RMS Az đứng (m/s²)', 'az_rms', 2, True),
        ('Đỉnh |Az| TB (m/s²)', 'az_peak', 2, True),
        ('RMS Jerk đứng (m/s³)', 'jerk_rms', 1, True),
        ('Phạt rung Ay (điểm)', 'vib_ay_loss', 2, True),
        ('Phạt rung Az (điểm)', 'vib_az_loss', 2, True),
        ('Thời gian hoàn thành (s)', 'duration_s', 2, True),
        ('Tốc độ TB (m/s)', 'avg_speed_m_s', 3, True),
        ('Hệ số tốc độ speed_scale TB', 'speed_scale_mean', 3, True),
        ('RMS bù chung (L+R)/2 (N·m)', 'res_common_rms_nm', 3, False),
        ('RMS bù vi sai R−L (N·m)', 'res_diff_rms_nm', 3, False),
        ('Chạm slew limit (%)', 'slew_pct', 2, True),
        ('Chạm bão hòa 2 N·m (%)', 'sat_pct', 2, True),
        ('Tỷ lệ mở cổng IMU g > 0,1 (%)', 'gate_open_pct', 1, False),
        ('Số lần đảo dấu action / lượt', 'action_sign_flips', 1, False),
    ]

    def render_summary_table(scope_dict):
        rows_h = []
        for label, key, dec, show_std in table_metrics:
            cells = []
            for ck, _, _, _ in controllers:
                m = scope_dict[ck][key]
                val = f'{fmt(m["mean"], dec)} ± {fmt(m["std"], dec)}' if show_std else fmt(m['mean'], dec)
                cells.append(f'<td>{val}</td>')
            rows_h.append(f'<tr><th scope="row">{escape(label)}</th>' + ''.join(cells) + '</tr>')
        head = ''.join(f'<th>{escape(cl)}</th>' for _, cl, _, _ in controllers)
        return f'<div class="scroll"><table><thead><tr><th>Chỉ số</th>{head}</tr></thead><tbody>{"".join(rows_h)}</tbody></table></div>'

    map_sections = []
    for mk, mlabel, _, _ in MAPS:
        ep_rows = []
        for r in [e for e in episodes_all if e['map_key'] == mk]:
            cl = next(lbl for ck, lbl, _, _ in controllers if ck == r['ctrl_key'])
            ep_rows.append(
                f'<tr><th scope="row">{escape(cl)}</th><td>{r["seed"]}</td><td>{escape(r["outcome"])}</td>'
                f'<td>{"Đạt" if r["mission_pass_pct"] == 100 else "Không đạt"}</td>'
                f'<td>{fmt(r["reward"], 2)}</td><td>{fmt(r["amcl_rmse_cm"], 2)}</td>'
                f'<td>{fmt(r["amcl_max_cm"], 2)}</td><td>{fmt(r["ay_rms"], 2)}</td>'
                f'<td>{fmt(r["az_rms"], 2)}</td><td>{fmt(r["gate_open_pct"], 1)}%</td>'
                f'<td>{fmt(r["action_sign_flips"], 0)}</td></tr>'
            )
        map_sections.append(f'''
<section id="map-{mk}">
<h2>Map: {escape(mlabel)} (5 lượt / nhóm)</h2>
{render_summary_table(summary['by_map'][mk])}
<details><summary>Chi tiết {len(ep_rows)} lượt chạy trên map {escape(mk)}</summary>
<div class="scroll"><table><thead><tr>
<th>Nhóm</th><th>Seed</th><th>Nav2</th><th>Nhiệm vụ</th><th>Reward</th>
<th>RMSE ngang (cm)</th><th>Max ngang (cm)</th><th>RMS Ay</th><th>RMS Az</th>
<th>Mở cổng (%)</th><th>Đảo dấu</th>
</tr></thead><tbody>{''.join(ep_rows)}</tbody></table></div>
</details>
</section>''')

    title_short = suite_cfg['title_short']
    html = f'''<!doctype html>
<html lang="vi"><head><meta charset="utf-8">
<title>Báo cáo 3 Map · {escape(title_short)} · 0,75 m/s</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;max-width:1240px;margin:24px auto;padding:0 16px;color:#1b2836;line-height:1.5}}
h1,h2{{color:#0e3854}}
.toc{{display:flex;flex-wrap:wrap;gap:10px 18px;margin:12px 0 20px}}
.toc a{{color:#0c5b87;text-decoration:none;font-weight:600}}
table{{border-collapse:collapse;width:100%;margin:12px 0;font-size:.92rem}}
th,td{{border:1px solid #d5e0e8;padding:6px 10px;text-align:right}}
th[scope="row"]{{text-align:left;background:#f7fafc;font-weight:600}}
thead th{{background:#e9f1f7;text-align:center}}
details{{border:1px solid #dce6ed;border-radius:8px;padding:10px 12px;margin:12px 0}}
summary{{font-weight:650;cursor:pointer}}
.scroll{{overflow-x:auto}}
</style></head><body>
<header>
<h1>Đánh giá so sánh ({escape(title_short)}) trên 3 địa hình</h1>
<p>Tốc độ mục tiêu <strong>0,75 m/s</strong> · 5 lượt/nhóm/map (tổng <strong>{total_eps} lượt</strong>, seed 1–5, deterministic).</p>
<nav class="toc">
<a href="#bieu-do">Biểu đồ tổng hợp</a>
<a href="#tong-hop-3-map">Tổng hợp cả 3 map</a>
<a href="#map-long_hall">1. Dây cáp chéo</a>
<a href="#map-ramp_7cm">2. Dốc 7 cm + Gờ vòm</a>
<a href="#map-pothole_2cm">3. Ổ gà tròn + Rãnh 2 cm</a>
</nav>
</header>
<section id="bieu-do"><h2>Biểu đồ so sánh trên 3 địa hình</h2>{svg_main}</section>
<section id="tong-hop-3-map">
<h2>Tổng hợp chung trên cả 3 map (15 lượt / nhóm)</h2>
{render_summary_table(summary['overall'])}
<p>File dữ liệu: <a href="tong_hop_3_map.csv">tong_hop_3_map.csv</a> · <a href="{escape(ep_csv_name)}">{escape(ep_csv_name)}</a></p>
</section>
{''.join(map_sections)}
</body></html>'''

    report_path = out_dir / suite_cfg['report_name']
    report_path.write_text(html, encoding='utf-8')
    print(f'\nHTML report saved: {report_path}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=sorted(SUITES), default='50k_100k')
    parser.add_argument('--out-dir')
    parser.add_argument('--seed-manifest', help='Optional prior manifest.json to reuse identical completed cells')
    parser.add_argument('--episodes', type=int, default=5)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--domain-id', type=int, default=86)
    parser.add_argument('--max-workers', type=int, default=1, help='Parallel cells on distinct ROS_DOMAIN_IDs/NUMA nodes')
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()

    suite_cfg = SUITES[args.suite]
    controllers = suite_cfg['controllers']
    out_dir = Path(args.out_dir or suite_cfg['out_dir']).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else {}
    if args.seed_manifest:
        prior = json.loads(Path(args.seed_manifest).read_text(encoding='utf-8'))
        ctrl_keys = {ck for ck, _, _, _ in controllers}
        for mk, cells in prior.items():
            manifest.setdefault(mk, {})
            for ck, run_dir in cells.items():
                if ck in ctrl_keys and ck not in manifest[mk]:
                    if len(list(Path(run_dir).glob('episode_*/steps.jsonl'))) == args.episodes:
                        manifest[mk][ck] = run_dir
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')

    if not args.report_only:
        pending = []
        for map_key, _, map_yaml, world_sdf in MAPS:
            manifest.setdefault(map_key, {})
            for ctrl_key, _, mode, model_rel in controllers:
                existing = manifest[map_key].get(ctrl_key)
                if existing and len(list(Path(existing).glob('episode_*/steps.jsonl'))) == args.episodes:
                    print(f'=== Skipping completed [{map_key} | {ctrl_key}] -> {existing} ===', flush=True)
                    continue
                effort_cfg = suite_cfg.get('effort_drive_configs', {}).get(ctrl_key)
                train_cfg = suite_cfg.get('train_configs', {}).get(ctrl_key)
                pending.append((map_key, map_yaml, world_sdf, ctrl_key, mode, model_rel, effort_cfg, train_cfg))

        manifest_lock = threading.Lock()
        n_workers = max(1, int(args.max_workers))
        if n_workers == 1:
            for item in pending:
                map_key, map_yaml, world_sdf, ctrl_key, mode, model_rel, effort_cfg, train_cfg = item
                run_dir = run_cell(map_key, map_yaml, world_sdf, ctrl_key, mode, model_rel,
                                   out_dir, args.episodes, args.seed, args.domain_id,
                                   effort_drive_cfg=effort_cfg, train_cfg=train_cfg, numa_node=0)
                manifest[map_key][ctrl_key] = run_dir
                manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        else:
            slot_queue = list(range(n_workers))
            slot_lock = threading.Lock()

            def _run_with_slot(item):
                map_key, map_yaml, world_sdf, ctrl_key, mode, model_rel, effort_cfg, train_cfg = item
                with slot_lock:
                    slot = slot_queue.pop(0)
                try:
                    run_dir = run_cell(
                        map_key, map_yaml, world_sdf, ctrl_key, mode, model_rel,
                        out_dir, args.episodes, args.seed, args.domain_id + slot,
                        effort_drive_cfg=effort_cfg, train_cfg=train_cfg, numa_node=(slot % 2),
                    )
                    with manifest_lock:
                        manifest[map_key][ctrl_key] = run_dir
                        manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
                    return map_key, ctrl_key, run_dir
                finally:
                    with slot_lock:
                        slot_queue.append(slot)

            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                futs = [pool.submit(_run_with_slot, item) for item in pending]
                for fut in as_completed(futs):
                    fut.result()

    build_report(out_dir, manifest, suite_cfg)


if __name__ == '__main__':
    main()
