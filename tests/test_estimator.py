"""Tests for markov_entanglement package."""

import sys
import os

# Add parent directory to path to import the package
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import markov_entanglement


def test_estimate_api_exists():
    """Test that estimate function is accessible via the package API."""
    assert hasattr(markov_entanglement, 'estimate')
    assert callable(markov_entanglement.estimate)


def test_estimate_accepts_trajectory_and_policy():
    """Test that estimate function accepts trajectory and policy arguments."""
    # Sample trajectory (list of tuples)
    trajectory = [(0, 1), (1, 2), (2, 3)]
    
    # Sample policy function
    def sample_policy(state):
        return state + 1
    
    # Call estimate - should not raise an error
    result = markov_entanglement.estimate(trajectory, sample_policy)
    
    # For now, we expect None as it's a placeholder implementation
    assert result is None


def test_estimate_with_empty_trajectory():
    """Test that estimate handles empty trajectory."""
    trajectory = []
    
    def sample_policy(state):
        return state
    
    # Should not raise an error
    result = markov_entanglement.estimate(trajectory, sample_policy)
    assert result is None


if __name__ == '__main__':
    test_estimate_api_exists()
    print("✓ test_estimate_api_exists passed")
    
    test_estimate_accepts_trajectory_and_policy()
    print("✓ test_estimate_accepts_trajectory_and_policy passed")
    
    test_estimate_with_empty_trajectory()
    print("✓ test_estimate_with_empty_trajectory passed")
    
    print("\nAll tests passed!")
