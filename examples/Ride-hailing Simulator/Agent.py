import numpy as np
from utils import *
from scipy.optimize import linear_sum_assignment

class Agent():
    def __init__(self, N, d, gamma, distance_matrix=None):
        self.N = N
        self.d = d
        self.gamma = gamma
        self.distance_matrix = distance_matrix

    def select_action(self, state, orders):
        """
        Greedy assignment that minimizes total cost while respecting supply constraints.
        Cost = 0 for exact pickup location, cost = 1 for adjacent states, etc.
        """
        action =[order.i for order in orders]  # Default action: assign to pickup location
        action = np.array(action)
        
        # Count how many agents are being assigned from each state
        state_demand = np.zeros(self.d, dtype=int)
        for pickup_location in action:
            state_demand[pickup_location] += 1
        
        flag = False
        # Assert that demand doesn't exceed available agents at each state
        for i in range(self.d):
            if state_demand[i] > state[i]:
                flag = True
        if not flag:
            return action  # If all constraints are satisfied, return the action

        # Create cost matrix: orders x states
        num_orders = len(orders)
        cost_matrix = np.zeros((num_orders, self.d))
        
        for order_idx, order in enumerate(orders):
            for state_idx in range(self.d):
                # Calculate circular distance: min of clockwise and counterclockwise 
                cost_matrix[order_idx, state_idx] = self.distance_matrix[state_idx, order.i]
        
        # Use Hungarian algorithm for optimal assignment
        action = self._solve_assignment_problem(cost_matrix, state, orders)
        
        return action
    
    def _solve_assignment_problem(self, cost_matrix, state, orders):
        """
        Solve the assignment problem using Hungarian algorithm with supply constraints.
        """
        num_orders, num_states = cost_matrix.shape
        
        # Create expanded cost matrix to handle supply constraints
        # Each state can have multiple "copies" based on its supply
        
                
        # Create expanded cost matrix and state mapping
        expanded_cost_matrix = []
        state_mapping = []  # Maps expanded index back to original state
        
        for state_idx in range(num_states):
            supply = int(state[state_idx])
            for _ in range(supply):
                expanded_cost_matrix.append(cost_matrix[:, state_idx])
                state_mapping.append(state_idx)
        
        expanded_cost_matrix = np.array(expanded_cost_matrix).T  # Transpose to get (orders x expanded_states)
        
        # Use Hungarian algorithm
        row_indices, col_indices = linear_sum_assignment(expanded_cost_matrix)
        
        # Map back to original states
        action = np.array([state_mapping[col_idx] for col_idx in col_indices])
        
        # Verify the solution respects constraints
        state_demand = np.zeros(num_states, dtype=int)
        for pickup_location in action:
            state_demand[pickup_location] += 1
        
        for i in range(num_states):
            if state_demand[i] > state[i]:
                raise ValueError(f"Assignment violates supply constraint at state {i}: "
                               f"assigned {state_demand[i]} but only {int(state[i])} available")
        
        return action
    


class Local_V_Agent():
    def __init__(self, N, d, gamma):
        self.N = N
        self.d = d
        self.gamma = gamma
        self.reset()
    
    def reset(self):
        self.transition = np.zeros((self.d, self.d))
        self.reward = np.zeros(self.d)

    def update(self, transition, reward):
        self.transition += transition
        self.reward += reward
    
    def get_value(self):
        # Normalize transition matrix and reward, then use compute_value_function from utils.py
        P = np.zeros((self.d, self.d))
        R = np.zeros(self.d)
        for i in range(self.d):
            row_sum = np.sum(self.transition[i, :])
            if row_sum > 0:
                P[i, :] = self.transition[i, :] / row_sum
                R[i] = self.reward[i] / row_sum
            else:
                P[i, i] = 1.0  # Stay in the same state if no transitions recorded

        return compute_value_function(P, R, self.gamma)
