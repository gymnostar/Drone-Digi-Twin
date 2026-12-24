# Earlier studies

Finished work on two real places and one early test. The current system in `planner/` and `wind/` does not run any of this code; the results are kept because they explain its design.

| Study | What it showed | What it supports today |
|---|---|---|
| [hafencity/](hafencity/README.md) | Steady-wind simulations of a real district match wind-tunnel measurements to about 4% of the reference wind speed at 25 m and above, and about 13% near the street. | The simulation settings in `wind/case.py`. |
| [hafencity/](hafencity/README.md) | Planning with a wind map saves about 1% energy there, mostly by choosing the speed for each part of the route. Flights planned without wind broke the 20 m/s airspeed limit in 43 of 120 cases, against 16 with the map. | The speed choice, the airspeed limit and the 20% battery reserve in `planner/flight.py`. |
| [dlr/atlas/](dlr/atlas/README.md) | Doubling the wind speed changes the wind pattern by only about 0.4% of the reference speed. | One simulation per wind direction, scaled to any speed (checked again on a city tile in [wind/scaling/](../wind/scaling/REPORT.md)). |
| [dlr/planner/](dlr/planner/ENERGY_MODEL.md) | A published rotor-power model and a battery model, with their checks. | `planner/energy.py` and `planner/battery.py` are exact copies. |
| [dlr/planner/](dlr/planner/RL_ENV.md) | A small reinforcement-learning example learns the best route on one map, and learns faster with a shaped reward. | A starting point for the reinforcement-learning planner. |
| [dlr/trajectory/](dlr/trajectory/README.md), [dlr/wind_regression/](dlr/wind_regression/README.md) | Smooth curved routes that use the wind. | Not used: the tile planner flies straight legs. |
| [coverage_probe/](coverage_probe/headroom.py) | On 135 tiles and 4 wind directions, a greedy planner that knows the wind saves 1% on average but loses in 23% of cases. | Greedy routes are too noisy to show what the wind map is worth, so `planner/` compares them with a stronger search. |

`hafencity/` uses the energy, battery and flight code in `planner/`. `dlr/` keeps its own copy of the first two, and a test checks that both copies stay the same.
