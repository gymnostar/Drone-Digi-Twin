# Drone Digi Twin

Wind simulation and energy-aware flight planning for drones in cities.

Given a map of building heights, the aim is to predict the wind and the radio signal between the buildings, then plan a flight that locates every possible radio transmitter with as little battery as possible. This repository covers the wind and the planning. The radio maps come from the [radio group's repository](https://github.com/YessineT/Neural-Prediction-of-RF-Coverage-Maps-for-Drone-Missions). It is a student project at Politecnico di Milano.

![Transmitters located and energy used by each planner, with one example tile](planner/results/ladder.png)

*Energy is relative to the energy search on the same tile, so 1.10 means 10 % more. "Unneeded stops dropped" lets the two simple planners also skip stops that the drone can do without because it listens while flying, as the energy search does. Those flights still locate every target; the exact share of the 24 was not measured.*

## Features

- **Wind maps:** OpenFOAM simulations of the wind on 128 × 128 m city tiles, and a neural network that predicts it from the building map.
- **Transmitter search:** classical planners, from a simple sweep to an energy search, and a neural network trained by imitation and reinforcement learning. On city tiles it has never seen, the best of 32 network routes takes 0.7 to 0.8 s to plan and uses 2 to 3 % more energy than the energy search, which takes 12 to 16 s (stopped early at the same quality, about 2 s). A single network route uses 9 to 14 % more, about the same as the best simple planner once that also drops the stops it does not need (11 to 14 %).
- **Locating transmitters:** the signal heard along the route is compared with what the radio group's network predicts for every possible position. In simulation, half of the transmitters are found to within 3.5 m and 82 % to within 10 m, without knowing their power.
- **Tried on a real place:** the whole chain, from building map to located transmitters, on a piece of the DLR campus. With the drone at 15 m, 22 of 24 transmitters are found to within 10 m; at 30 m, 15 of 24. Wind and signal are simulated there too.
- **Drone energy and battery model:** the energy a flight needs in a given wind ([how it works](reference/dlr/planner/ENERGY_MODEL.md)). Turns and stops cost energy too.

## Layout

| Folder | What is in it |
|---|---|
| [planner/](planner/) | The flight planners for the city tiles, the neural network planner, locating the transmitters, the mission rules, and the energy, battery and flight models. Start with `run.py`. |
| [wind/](wind/README.md) | The wind simulations of the city tiles and the network that predicts them. |
| [reference/](reference/README.md) | Earlier studies of Hamburg HafenCity and the DLR campus, kept because they explain the design choices. |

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

The wind network needs PyTorch in its own environment; see [wind/README.md](wind/README.md#step-4-network).

## Usage

Compare the planners on 5 city tiles with simple stand-ins for wind and radio. This takes about a minute after the first run, which downloads the radio group's tiles (about 125 MB):

```bash
.venv/bin/python planner/run.py --tiles 5 --wind log_law --radio stand_in
```

The full comparison uses simulated wind and the radio group's neural network. Unzip the [wind maps](https://github.com/gymnostar/Drone-Digi-Twin/releases/tag/wind-dev-2m-v1) into `wind/data/wind/`, then run all 135 test tiles and rewrite the figure above. It takes about an hour on 4 cores, plus the time to predict every radio map on the first run. To share the work between machines, see the first lines of [planner/run.py](planner/run.py):

```bash
.venv/bin/pip install torch scikit-image numba
.venv/bin/python planner/run.py
```

Flights slow down for corners and speed up again, which costs energy; add `--steady` to leave that out. Plans stay 1 m/s below the drone's top airspeed, because no wind map is exact. Add `--plan-wind log_law` to plan with a forecast and fly in the simulated wind. Add `--plan-wind network` to plan with the wind that our neural network predicts, without a simulation; for that, save `dev_b16_d4_s0.pt` from the wind maps release as `wind/data/models/dev_b16_d4_s0/model.pt`. In 8 m/s wind these plans are as good as plans on the simulated map. Add `--wind-speed 14` for strong wind. The network's error grows with the wind, so above 11 m/s these plans keep a larger margin: at 14 m/s they stay below 17 m/s airspeed instead of 19. No flight on the test tiles then exceeds the drone's 20 m/s, against 20 of 268 without the larger margin, for 0.9 / 6.5 % more energy at 15 / 30 m (median). On city types that the network was not trained on, 6 of 160 flights still do, so check those plans in the simulation. The figure above uses 8 m/s wind and 134 of the 135 tiles, because the wind simulation of `grid_0291` had not settled. Its two rows with dropped stops come from [planner/drop_stops.py](planner/drop_stops.py).

The trained neural network is in `planner/results/policy.pt`, so `run.py` needs no training. To train it again (several hours on 4 cores), run the three stages in the first lines of [planner/train_policy.py](planner/train_policy.py). Its training tiles are in neither the test tiles nor the held-out city types.

Measure how accurately the transmitters are located from the signal along the route. All tiles take about 6 hours on 4 cores, so start with 5:

```bash
.venv/bin/python planner/locate.py --tiles 5
```

Let the drone fly home as soon as it is certain enough of the position (about 7 hours for all tiles). This saves 11 % energy and locates as many transmitters:

```bash
.venv/bin/python planner/react.py --tiles 5
```

The steps for the DLR campus are in the first lines of [planner/demo.py](planner/demo.py).

![Location error of each method, and transmitters located against the energy used](planner/results/locate.png)

The mission rules, such as flight height and distance from buildings, are constants at the top of [planner/mission.py](planner/mission.py). To run the wind simulations, follow the guide in [wind/](wind/README.md).

## Testing

```bash
.venv/bin/python -m unittest discover -s planner
.venv/bin/python -m unittest discover -s reference/hafencity/planner
.venv/bin/python -m unittest discover -s reference/hafencity
```

Some of the HafenCity tests are skipped unless its data has been downloaded and its wind maps generated. The tests in `reference/dlr/` use pytest: `.venv/bin/pip install pytest cvxpy`, then `.venv/bin/python -m pytest reference/dlr --import-mode=importlib`.

## Roadmap

- Bring a single route of the neural network as close to the energy search as the best of 32.

## License

No license has been chosen yet, so the code is not licensed for reuse. Third-party data keeps its own license.

## Acknowledgments

- Fausto Zamparelli and Henry Delacroix wrote the wind and planning code.
- Yessine Turki, Sami El Azaar and Mahdi made the radio maps and the city tiles ([dataset](https://huggingface.co/datasets/TYessine/airwise-rf-coverage-maps), CC BY 4.0).
- Luca Barletta, Stefano Rini, Arthur Garbuz and Alessia Radicula supervise and advise the project.
- The HafenCity measurements are from [Gronemeier et al. (2021)](https://doi.org/10.25835/0015082), CC BY 3.0.
