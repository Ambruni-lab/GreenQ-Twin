<<<<<<< HEAD
# GreenQ-Twin: Green AI Capstone

An image-based classifier with energy and emissions tracking, plus a carbon-aware EV charging scheduler.

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
# 1. Smoke test (no dataset needed)
python train_vision.py --model mobilenet_v3_small --smoke-test --epochs 1

# 2. Real training: put images in data/<class_name>/*.jpg
python train_vision.py --model mobilenet_v3_small --data data/
python train_vision.py --model resnet50 --data data/

# 3. Charging scheduler (synthetic grid profile)
python charging_scheduler.py --energy_kwh 30 --start 18 --deadline 30

# Or with real hourly data (columns: hour,gco2_per_kwh)
python charging_scheduler.py --csv grid.csv
```

Results (accuracy, training energy in kgCO2e, latency) are written to `results/`.

## Structure

- `train_vision.py`: fine-tunes MobileNetV3-Small or ResNet-50, logs emissions with CodeCarbon
- `charging_scheduler.py`: compares charge-now vs. lowest-carbon hours before departure
- `results/`: JSON outputs and CodeCarbon logs

## Limitations

- Quantum and neuromorphic components are not included in this version.
- The grid profile is synthetic unless a real CSV is supplied.
- Dataset source and license must be listed in the report.
=======
# GreenQ-Twin
>>>>>>> 326ba6b6b764e750609a70606740d2f50995a395
