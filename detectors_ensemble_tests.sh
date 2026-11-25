#!/usr/bin/env bash

# R50_ND

python3 launch_ensemble_rn.py --ensemble-config ./test_ensemble/configs/r50nd/blurbg_family.json
python3 launch_ensemble_rn.py --ensemble-config ./test_ensemble/configs/r50nd/r50nd_enhance_port.json
python3 launch_ensemble_rn.py --ensemble-config ./test_ensemble/configs/r50nd/r50nd_sky_bluedrama.json
python3 launch_ensemble_rn.py --ensemble-config ./test_ensemble/configs/r50nd/r50nd_subj_pop.json

# R50_TF

python3 launch_ensemble_rn.py --ensemble-config ./test_ensemble/configs/r50tf/blurbg_family.json
python3 launch_ensemble_rn.py --ensemble-config ./test_ensemble/configs/r50tf/enhance_port.json
python3 launch_ensemble_rn.py --ensemble-config ./test_ensemble/configs/r50tf/sky_bluedrama.json
python3 launch_ensemble_rn.py --ensemble-config ./test_ensemble/configs/r50tf/subj_pop.json

# CLIP-D
python3 launch_ensemble.py --ensemble-config ./test_ensemble/configs/clipd/blurbg_family.json
python3 launch_ensemble.py --ensemble-config ./test_ensemble/configs/clipd/enhance_port.json
python3 launch_ensemble.py --ensemble-config ./test_ensemble/configs/clipd/sky_bluedrama.json
python3 launch_ensemble.py --ensemble-config ./test_ensemble/configs/clipd/subj_pop.json

# same thing with /fb/ /tl/ /tw/

# TODO: automatically load config given detector_name, preset_family and social_split