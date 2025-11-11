## Simulator for Ride-hailing Network
### Setup
1. `N` drivers across `d` locations, `0.1N` orders sampled at each timestep.
2. Drivers transition between locations based on order assignments and oscillation patterns

#### Environment
1. `Network` class simulates the ride-hailing system
2. `env.step(action)` executes assignments and updates driver states

### Agent
1. Assignment strategy using Hungarian algorithm
2. Minimizes total distance between drivers and pickup locations


### Testing
1. Markov entanglement estimation
2. Policy evaluation and convergence


### Usage
1. Run `process_order.py` to generate order distribution.
2. Set up the configuration in `run.py` and then
```
python run.py
```
