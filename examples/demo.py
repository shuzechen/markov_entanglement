"""Example usage of markov_entanglement package.

This script demonstrates how to use the markov_entanglement.estimate() API.
"""

import markov_entanglement


def main():
    """Demonstrate the markov_entanglement API."""
    
    # Example 1: Basic usage
    print("Example 1: Basic usage")
    print("-" * 40)
    
    # Create a sample trajectory (list of tuples)
    trajectory = [(0, 1), (1, 2), (2, 3), (3, 4)]
    print(f"Trajectory: {trajectory}")
    
    # Define a sample policy function
    def simple_policy(state):
        """A simple policy that doubles the state."""
        return state * 2
    
    print(f"Policy: simple_policy (doubles the state)")
    
    # Call the estimate function
    result = markov_entanglement.estimate(trajectory, simple_policy)
    print(f"Result: {result}")
    print()
    
    # Example 2: With a different policy
    print("Example 2: Different policy")
    print("-" * 40)
    
    trajectory2 = [(0.5, 1.0), (1.0, 1.5), (1.5, 2.0)]
    print(f"Trajectory: {trajectory2}")
    
    # Another policy function
    def complex_policy(state):
        """A more complex policy."""
        if state < 1:
            return state + 0.5
        else:
            return state * 1.5
    
    print(f"Policy: complex_policy (conditional)")
    
    result2 = markov_entanglement.estimate(trajectory2, complex_policy)
    print(f"Result: {result2}")
    print()
    
    print("✓ API demonstration complete!")


if __name__ == "__main__":
    main()
