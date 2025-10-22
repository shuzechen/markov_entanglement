# markov_entanglement
Code for paper "Multi-agent Markov Entanglement"

## Installation

Install the package using pip:

```bash
pip install -e .
```

## Usage

The package provides an `estimate` function for estimating Markov entanglement:

```python
import markov_entanglement

# Create a trajectory (list of tuples)
trajectory = [(0, 1), (1, 2), (2, 3)]

# Define a policy function
def my_policy(state):
    return state * 2

# Estimate Markov entanglement
result = markov_entanglement.estimate(trajectory, my_policy)
```

### API Reference

#### `markov_entanglement.estimate(trajectory, policy)`

Estimate Markov entanglement.

**Parameters:**
- `trajectory` (list of tuples): A list of tuples representing the trajectory.
- `policy` (function): A function representing the policy.

**Returns:**
- Result of the estimation (implementation pending).

## Examples

See the `examples/demo.py` file for more usage examples.
