# Drone Digi Twin

Wind simulation and energy-aware flight planning for drones in cities.

Given a map of building heights, the aim is to predict the wind and the radio signal between the buildings, then plan a flight that locates every possible radio transmitter with as little battery as possible. This repository covers the wind and the planning. The radio maps come from the [radio group's repository](https://github.com/YessineT/Neural-Prediction-of-RF-Coverage-Maps-for-Drone-Missions). It is a student project at Politecnico di Milano.

![Transmitters located and energy used by each planner, with one example tile](coverage/results/ladder.png)

## Features

- **City wind maps:** OpenFOAM simulations of [Hamburg HafenCity](scenes/README.md), checked against wind-tunnel measurements, and of the [DLR campus in Oberpfaffenhofen](DLR/README.md).
- **Wind prediction:** a neural network that predicts the wind on 128 × 128 m city tiles from the building map ([windtiles/](windtiles/README.md)).
- **Drone energy and battery model:** the energy a flight needs in a given wind ([DLR/planner/](DLR/planner/PLANNER.md)).
- **Route planning in wind:** planners that choose the route and the speed ([scenes/planner/](scenes/README.md#city-planner-comparison), [DLR/trajectory/](DLR/trajectory/README.md)).
- **Transmitter search:** classical planners, from a simple sweep to an energy search, that a reinforcement-learning planner will have to beat ([coverage/](coverage/)).

## Prerequisites

- Python 3.12 or newer
- Only to run new wind simulations: [OpenFOAM](https://www.openfoam.com/) v2306
- Only to view the DLR simulation in 3D: ParaView 6.2

## Installation

```bash
git clone https://github.com/gymnostar/Drone-Digi-Twin.git
cd Drone-Digi-Twin
python3 -m venv .venv
.venv/bin/pip install numpy scipy matplotlib h5py
```

The wind network needs PyTorch in its own environment; see [windtiles/README.md](windtiles/README.md#step-4-network).

## Usage

Compare the planners on 5 city tiles. This takes about 15 seconds after the first run, which downloads the radio group's tiles (about 125 MB):

```bash
.venv/bin/python coverage/run.py --tiles 5
```

Run all 135 test tiles (about 6 minutes on 4 cores) and rewrite the figure above:

```bash
.venv/bin/python coverage/run.py
```

These runs use the same wind everywhere on a tile. Unzip the [simulated wind maps](https://github.com/gymnostar/Drone-Digi-Twin/releases/tag/wind-dev-2m-v1) into `windtiles/data/wind/` to plan with a forecast and fly in the simulated wind:

```bash
.venv/bin/python coverage/run.py --wind cfd --prefix dev_ --plan-wind log_law --out tmp/cfd
```

To use the radio group's neural network instead of line-of-sight radio, install PyTorch and scikit-image and add `--radio network`. The first run predicts every map, which takes about 35 minutes on 4 cores for the test tiles:

```bash
.venv/bin/pip install torch scikit-image
.venv/bin/python coverage/run.py --wind cfd --prefix dev_ --radio network --out tmp/network
```

The mission rules, such as flight height and distance from buildings, are constants at the top of [coverage/mission.py](coverage/mission.py). To run the wind simulations, follow the guides in [scenes/](scenes/README.md#hafencity-wind-maps), [DLR/](DLR/README.md#how-to-run) and [windtiles/](windtiles/README.md).

## Testing

```bash
.venv/bin/python -m unittest discover -s coverage
.venv/bin/python -m unittest discover -s scenes/planner
.venv/bin/python -m unittest discover -s scenes/hafencity
```

Some of the HafenCity tests are skipped unless its data has been downloaded and its wind maps generated. The tests in `DLR/` use pytest: `.venv/bin/pip install pytest cvxpy`, then `.venv/bin/python -m pytest DLR --import-mode=importlib`.

## Roadmap

- Run the planners in simulated wind instead of uniform wind.
- Replace the line-of-sight radio maps with the radio group's network.
- Simulate the city tiles on a finer, 1 m mesh.
- Add an energy cost for turns and stops.
- Train a reinforcement-learning planner and compare it with the classical ones.

## License

No license has been chosen yet, so the code is not licensed for reuse. Third-party data keeps its own license.

## Acknowledgments

- Fausto Zamparelli and Henry Delacroix wrote the wind and planning code.
- Yessine Turki, Sami El Azaar and Mahdi made the radio maps and the city tiles ([dataset](https://huggingface.co/datasets/TYessine/airwise-rf-coverage-maps), CC BY 4.0).
- Luca Barletta, Stefano Rini, Arthur Garbuz and Alessia Radicula supervise and advise the project.
- The HafenCity measurements are from [Gronemeier et al. (2021)](https://doi.org/10.25835/0015082), CC BY 3.0.
