import numpy as np
import tqdm
from utils import Order, sample_order, sums
import time
import copy


class Network():
    def __init__(self, N, d, order_distribution, distance_matrix, num_order=1, travel_delay=False):
        self.N = N
        self.d = d
        self.num_order = num_order
        self.travel_delay = travel_delay
        if N % d != 0:
            raise ValueError("N must be divisible by d.")
        
        self.order_distribution = order_distribution
        self.distance_matrix = distance_matrix
        
        self.lmax = self.d + 4
        self.delay_queue = np.zeros((self.d, self.lmax))

        self.reset()

    def step(self, action):
        """
        action: shape (num_order, ) represent which driver's location for each order
        Each element in action is the location index of the driver assigned to the corresponding order
        
        Returns:
            state: Updated state after transitions
            total_reward: Total reward for this step
            transition: d×d transition matrix (normalized) showing agent movements
            reward: length-d array with average rewards per state
        """
        total_reward = 0
        
        # Initialize transition matrix and reward tracking
        transition = np.zeros((self.d, self.d))
        reward = np.zeros(self.d)  # Sum of rewards per state
        
        # Store initial state for transition tracking
        initial_state = self.state.copy()
        
        # Step 1: Remove drivers who are assigned to orders (they won't oscillate)
        order_fulfillment_transitions = np.zeros((self.d, self.d))
        
        for idx, (order, driver_location) in enumerate(zip(self.curr_orders, action)):
            # Remove driver from their current location (they're now busy with the order)
            self.state[driver_location] -= 1
            
            # Calculate reward for this order
            pick_distance = self.distance_matrix[driver_location, order.i]
            order_reward = (order.reward + pick_distance) / 2
            total_reward += order_reward
            
            # Track reward for the source state
            reward[driver_location] += order_reward
            
            # Record transition for order fulfillment (will be added after processing all orders)
            if self.travel_delay:
                # With travel delay: driver goes to delay queue, we'll handle this separately
                pass
            else:
                # Without travel delay: driver immediately appears at drop-off location
                order_fulfillment_transitions[driver_location, order.j] += 1

        # Step 2: Add oscillation to remaining (unassigned) drivers
        oscillation_transitions = self._add_driver_oscillation()
        
        # Step 3: Process order fulfillment for drivers who took orders
        for idx, (order, driver_location) in enumerate(zip(self.curr_orders, action)):
            if self.travel_delay:
                # With travel delay: driver goes to delay queue based on travel distance
                self.delay_queue[order.j][order.distance] += 1
            else:
                # Without travel delay: driver immediately appears at drop-off location
                self.state[order.j] += 1
        
        # Step 4: Process delay queue (drivers completing their previous trips)
        delay_completion_transitions = np.zeros((self.d, self.d))
        if self.travel_delay:
            # Add drivers who completed their trips (from delay_queue[:, 0])
            for dest_zone in range(self.d):
                completed_drivers = self.delay_queue[dest_zone, 0]
                if completed_drivers > 0:
                    # For delay queue, we assume they're "coming from nowhere" (or we could track this separately)
                    # For now, we'll add them to the diagonal to maintain matrix structure
                    delay_completion_transitions[dest_zone, dest_zone] += completed_drivers
            
            self.state += self.delay_queue[:, 0]
            # Shift the delay queue: everyone moves one step closer to completion
            self.delay_queue[:, :-1] = self.delay_queue[:, 1:]
            self.delay_queue[:, -1] = 0

        # Combine all transitions
        transition = oscillation_transitions + order_fulfillment_transitions + delay_completion_transitions

        # Step 5: Generate new orders for the next step
        self.curr_orders = sample_order(self.order_distribution, self.num_order)

        return self.state, total_reward, transition, reward

    def reset(self):
        self.state = np.array([self.N/self.d]*self.d)
        self.delay_queue = np.zeros((self.d, self.lmax))
        self.curr_orders = sample_order(self.order_distribution, self.num_order)
        # self.state = np.zeros(self.d)
        # self.state[0] = self.N
        return self.state, self.curr_orders
    

    def sample_orders(self):
        return sample_order(self.order_distribution, self.num_order)


    def _add_driver_oscillation(self):
        """
        Add randomness by allowing drivers to oscillate between adjacent zones.
        For each driver at zone d, with probability 0.05 they move to d-1 or d+1 with equal probability.
        Optimized implementation using binomial distributions for homogeneous drivers.
        
        Returns:
            oscillation_transitions: d×d matrix where element [i,j] represents number of drivers
                                   moving from state i to state j due to oscillation
        """
        oscillation_prob = 0.1
        
        # Create transition matrix for oscillation
        oscillation_transitions = np.zeros((self.d, self.d))
        
        # Create array to track net changes for each zone
        state_changes = np.zeros(self.d)
        
        for zone in range(self.d):
            num_drivers = int(self.state[zone])
            
            if num_drivers > 0:
                # Sample number of drivers that will oscillate using binomial distribution
                num_oscillating = np.random.binomial(num_drivers, oscillation_prob)
                
                # Drivers staying in the same zone
                num_staying = num_drivers - num_oscillating
                oscillation_transitions[zone, zone] = num_staying
                
                if num_oscillating > 0:
                    # For oscillating drivers, decide direction (50/50 split)
                    num_move_prev = np.random.binomial(num_oscillating, 0.5)
                    num_move_next = num_oscillating - num_move_prev
                    
                    # Determine adjacent zones (with circular wrapping)
                    prev_zone = (zone - 1) % self.d  # Wraps: 0 -> d-1
                    next_zone = (zone + 1) % self.d  # Wraps: d-1 -> 0
                    
                    # Record transitions
                    oscillation_transitions[zone, prev_zone] = num_move_prev
                    oscillation_transitions[zone, next_zone] = num_move_next
                    
                    # Apply movements
                    state_changes[zone] -= num_oscillating
                    state_changes[prev_zone] += num_move_prev
                    state_changes[next_zone] += num_move_next
        
        # Apply all state changes at once
        self.state += state_changes
        
        # Ensure no negative states (safety check)
        assert np.all(self.state >= 0), "Negative state detected after oscillation."
        
        return oscillation_transitions


from Agent import Agent

def Value_Learning_MC(env, agent, gamma, trajectory_length=25, num_sims=1000):
        """
        Value Learning Monte Carlo
        """
        Values = []

        import concurrent.futures

        with concurrent.futures.ProcessPoolExecutor() as executor:
            futures = [executor.submit(MC_once, env, agent, gamma, trajectory_length) for _ in range(num_sims)]
            for future in tqdm.tqdm(concurrent.futures.as_completed(futures), total=num_sims, desc="Value Learning MC"):
                Values.append(future.result())

        mean_value = np.mean(Values)
        std_value = np.std(Values)

        print(f"Value Learning MC: {mean_value} +- {std_value/np.sqrt(num_sims)}")


        return mean_value, std_value/np.sqrt(num_sims)




def MC_once(env, agent, gamma, trajectory_length):
    """
    Monte-Carlo simulation for one trajectory.
    
    Args:
        env: The environment object (will be copied to avoid modification)
        agent: The agent object for action selection
        gamma: Discount factor for rewards
        trajectory_length: Number of steps to simulate
    
    Returns:
        float: Total discounted reward for this trajectory
    """
    # Create a deep copy of the environment to avoid modifying the original
    # This is crucial for multi-processing where each process needs its own copy
    env_copy = copy.deepcopy(env)
    
    total_reward = 0.0
    
    # Simulate for trajectory_length steps
    for step in range(trajectory_length):
        # Get current orders from the copied environment
        curr_orders = env_copy.curr_orders
        
        # Agent selects action based on current state and orders
        action = agent.select_action(env_copy.state, curr_orders)
        
        # Take a step in the environment and get reward
        state, reward, transition_matrix, state_rewards = env_copy.step(action)
        
        # Accumulate discounted reward
        total_reward += (gamma ** step) * reward
    
    return total_reward