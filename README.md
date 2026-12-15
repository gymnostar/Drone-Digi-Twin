# Drone Digi Twin

## Project Overview

Develop a simulation environment for training and validating autonomous drones in complex environments. The digital twin combines terrain, buildings, wind turbine infrastructure, CFD wind simulations, and RF propagation.

**Initial scope:** One wind turbine, surrounding buildings, terrain, and simplified wind modelling. Expand the environment progressively to limit computational costs.

**Later:** Implement RL workflow
## 1. Environment and Geometry

### Terrain and Buildings

Geographical data sources:
- Hamburg HafenCity, a district measured in a wind tunnel; see [wind scenes](scenes/README.md).
- DLR building geometry.

### Wind Turbine

- [Wind Turbine Geometry – Energy Encyclopedia](https://www.energyencyclopedia.com/en/free-downloads/3d-printing/wind-turbine-14)

Start with one turbine. Multiple turbines can be introduced later to investigate wake interactions, downstream velocity reduction, and increased turbulence.

### Geometry Preparation

Use **Autodesk Fusion 360** to assemble terrain, buildings, and turbine geometry. Prepare separate representations for CFD and RF simulations, as their geometric requirements differ.

## 2. CFD – OpenFOAM

### Turbine Modelling

Initially use OpenFOAM's `actuationDiskSource` to represent the rotor as a momentum sink without explicitly modelling blades.

Future extensions:
- Actuator line modelling.
- Explicit blade geometry.
- Large Eddy Simulation (LES).

### Mesh Generation

Use OpenFOAM's `blockMesh` and `snappyHexMesh` workflow:

1. **Background mesh:** Generate the computational domain using `blockMesh`.
2. **Castellation:** Refine cells around STL geometry.
3. **Snapping:** Adjust mesh points to match geometry surfaces.
4. **Boundary layers:** Optional; not initially required for the large-scale environmental model.

Reference: [Wind Flow Predictions Around Offshore Wind Turbines](https://www.emerald.com/ec/article/43/7/2807/1298297/Development-of-a-fast-numerical-tool-for-wind-flow)

The study uses poly-hexcore meshing as an alternative approach.

## 3. RF Propagation – Sionna

Sionna requires triangulated surface geometry and appropriate electromagnetic material properties.

Unlike CFD, RF ray tracing is sensitive to:
- Surface materials and conductivity.
- Reflections and scattering.
- Sharp edges and geometric details.
- Metal structures and window frames.

Therefore, simplify geometry for CFD while retaining relevant details for RF propagation.

**Initial target resolutions (to be validated):**
- CFD: approximately 2 m.
- RF (Sionna): approximately 1 m.

## 4. Development Workflow

| Stage | Development | Software |
|---|---|---|
| 1 | Terrain and building geometry | Fusion 360 |
| 2 | Wind turbine integration | Fusion 360 |
| 3 | CFD mesh and wind simulation | OpenFOAM |
| 4 | RF geometry and propagation maps | Sionna |
| 5 | Wind and RF map integration | Python |
| 6 | Autonomous mission planning | Python |
| 7 | Drone simulation and validation | Unreal Engine + Project AirSim |

## 5. Software and Versions

| Software | Version / Configuration | Purpose |
|---|---|---|
| OpenFOAM | v2306 (DLR HPC, to be confirmed) | CFD and wind modelling |
| Fusion 360 | N/A | Geometry preparation |
| Sionna | To be confirmed | RF ray tracing |
| Python | 3.9.13 (local Windows environment) | Simulation integration and mission planning |
| Project AirSim Python Client | 1.0.2 (`projectairsim==1.0.2`) | Python API for drone control and simulation |
| NumPy | 2.0.2 | Numerical computing |
| Matplotlib | 3.9.4 | Data visualization |
| Unreal Engine | 5.7 | 3D simulation environment |
| Project AirSim | 1.0.1 (local installation) | Autonomous drone simulation |
| ParaView | To be confirmed | CFD post-processing |

*Note: Project AirSim simulator (1.0.1) and Python client (1.0.2) have separate version numbers.*
**Long-term objective:** Integrate CFD wind fields, RF propagation maps, and autonomous mission planning into a digital twin for energy-aware drone navigation in complex environments.


## Wind scenes

The wind maps and the drone energy comparison are in `scenes/`, built on Hamburg HafenCity. The SWiFT turbine and Niigata scenes were removed (see the design decisions).

- [Design decisions](scenes/README.md#design-decisions): every choice, why it was made and the evidence.
- [HafenCity wind maps](scenes/README.md#hafencity-wind-maps): data, run steps, mesh study and the wind lookup command.
- [City planner comparison](scenes/README.md#city-planner-comparison): how to run it and the headline result.
- [Cases and evidence](scenes/): scripts, protocol, recorded metrics and figures.

## DLR work

Henry contributed the `DLR/` folder:

- [DLR/README.md](DLR/README.md): what was done, how to run it, assumptions and open points.
- [DLR/windCase/](DLR/windCase/): OpenFOAM v2306 case for the DLR Oberpfaffenhofen scene (no turbine yet). Run `Allrun.noturbine`.
- [DLR/wind-data/](DLR/wind-data/README.md): 2016–2025 wind reports from the EDMO airfield, plus the DLR weather station as a validation candidate.
- [DLR/atlas/](DLR/atlas/README.md): 12-direction wind atlas with a lookup for any direction and speed.
- [DLR/planner/](DLR/planner/PLANNER.md): drone energy and battery model, graph planner and the RL prototype environment.
- [DLR/trajectory/](DLR/trajectory/README.md) and [DLR/wind_regression/](DLR/wind_regression/README.md): wind-aware Bezier trajectory planner and the wind-along-path fit.
- For the 3D view, run the case, then use `DLR/Open Wind View.command` on macOS with ParaView 6.2.

## Wind on the RF tiles

The current direction: wind on the radio group's 128 m city tiles, a network that predicts it, and a mission planner that uses both wind and radio maps.

- [windtiles/README.md](windtiles/README.md): how the tiles are rebuilt, simulated, turned into a dataset and used to train the wind network; `windtiles/api.py` is the interface for the planner.
- [windtiles/DECISIONS.md](windtiles/DECISIONS.md): every choice with its evidence.
- [rl/](rl/headroom.py): first coverage probe for the mission planner.
- The tiles, wind data and trained models are generated and not tracked (`windtiles/data/`).

## Coverage baseline planners

`coverage/` holds the classical planners that a reinforcement-learning planner has to beat. The drone takes off from a corner of a 128 m tile, flies over the streets at 15 or 30 m, and lands where it started. On the way it must make each of the 24 candidate radio sources localisable (heard from 3 points at least 20 m apart and not on one line) for as little energy as possible.

```bash
.venv/bin/python coverage/run.py --tiles 5     # quick check, about 15 s (the first run downloads 125 MB)
.venv/bin/python coverage/run.py               # all 135 test tiles, 6 minutes on 4 cores
.venv/bin/python -m unittest discover -s coverage
```

- `mission.py`: the rules as named constants (our assumptions, easy to change), the legal airspace and the score.
- `fields.py`: the radio and wind maps, each behind one function. Both are stand-ins for now: line of sight for the radio, one uniform wind per altitude. Once the CFD wind is in `windtiles/data/wind/`, `--wind cfd --prefix dev_ --plan-wind log_law` plans on the forecast and flies in the CFD wind, on the tiles that have a file (add `--split ood` for the held-out city types and `--out <folder>` to save).
- `planners.py`: lawnmower, greedy, integer program and energy search.
- `tiles.py`: downloads the radio group's tiles and ray-traced maps.

The energy search is the number to beat: a median flight of 4.3 kJ at 15 m and 3.6 kJ at 30 m. Greedy needs about a third more, and a lawnmower sweep 3.4 to 4.3 times as much. The figure shows the main case, a 1 mW transmitter (heard down to −84 dB path gain). [summary.json](coverage/results/summary.json) also holds an easier one, 100 mW (−104 dB). Because the wind is uniform, these results say nothing about what a wind map saves.

![Sources localised and energy of each planner, and one example tile](coverage/results/ladder.png)
