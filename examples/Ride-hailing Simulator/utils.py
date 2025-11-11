import numpy as np


class Order():
    def __init__(self, i, j, reward=None):
        self.i = i # pick-up
        self.j = j # drop-off
        self.reward = reward if reward is not None else 2 + np.abs(i-j)
        self.distance = np.abs(i-j)


# Randomized Env 
def distance_reward(state, order, gamma):
    """
    Get the reward of a state and an order based on the distance
    """
    distance = np.abs(state - order.i) + np.abs(order.i - order.j)
    reward = order.reward / (distance+1)

    return reward * 0.5 # No large than 1


def generate_distance_matrix(d):
    """
    Generate a distance matrix for the given number of zones.
    """
    distance_matrix = np.zeros((d, d))
    for i in range(d):
        for j in range(d):
            direct_distance = abs(i - j)
            circular_distance = d - direct_distance
            distance_matrix[i, j] = min(direct_distance, circular_distance)
    return distance_matrix


def generate_distance_matrix_NYC(d=15):
    """
    Load the preprocessed distance matrix for NYC dataset
    """
    distance_matrix = np.load('distance_matrix.npy')
    assert distance_matrix.shape == (d, d), "Distance matrix shape mismatch."
    return distance_matrix


# Special Env described in Yash et.al. 2023
def fixed_reward_I(state, order, gamma):
    """
    Get the reward of a state and an order based on the special case by Yash et.al. 2023
    """
    if order.i == 1 and order.j == 2:
        return 1
    else:
        return 0.5
    

def fixed_reward_matrix(d):
    reward_matrix = np.zeros((d,d))
    for i in range(d):
        for j in range(d):
            reward_matrix[i,j] = np.abs(i - j) + 2
    return reward_matrix


def fixed_reward_NYC(d=15):
    """
    Load the preprocessed reward mean matrix for NYC dataset
    """
    reward_mean = np.load('reward_mean.npy')
    assert reward_mean.shape == (d, d), "Reward mean matrix shape mismatch."
    return reward_mean

    
def fixed_reward_II(state, order, gamma):
    """
    Get the reward of a state and an order based on the special case by Yash et.al. 2023
    """
    if state == order.i:
        return 1
    else:
        return 0.5


def generate_order_distribution(d):
    """
    Generate the distribution of dxd
    """
    Dis = np.random.rand(d, d)
    Dis = Dis / Dis.sum()

    return Dis


def generate_order_distribution_II(d=3):
    """
    Generate the distribution of 3x3 following Appendix H.1 in Yash et.al. 2023
    """
    Dis = np.zeros((d, d))
    Dis[0, 1] = 0.15
    Dis[1, 2] = 1/3+0.15
    Dis[2, 1] = 1/3-0.15
    Dis[1, 0] = 1/3-0.15

    return Dis


def generate_order_distribution_III(d=30):
    """
    Generate order distribution for ride-hailing simulation.
    
    Args:
        d (int): Number of zones in the map
        
    Returns:
        np.ndarray: d x d matrix where element (i,j) represents the probability 
                   of an order from zone i to zone j
    """
    # Starting distribution: hotzone at d//2
    start_hotzone = d // 2
    start_probs = np.zeros(d)
    
    # Generate exponential distribution based on distance to hotzone
    for i in range(d):
        distance = abs(i - start_hotzone)
        start_probs[i] = np.exp(-distance*0.2)  # Exponential decay with distance
    
    # Normalize starting probabilities
    start_probs = start_probs / start_probs.sum()
    
    # Ending distribution: two hotzones at 1 and d-1 (0-indexed)
    end_hotzone_1 = 1
    end_hotzone_2 = d - 1
    end_probs = np.zeros(d)
    
    # Generate two exponential distributions and sum them
    for j in range(d):
        distance_1 = abs(j - end_hotzone_1)
        distance_2 = abs(j - end_hotzone_2)
        
        # Sum of two exponential distributions
        prob_1 = np.exp(-distance_1*0.2)
        prob_2 = np.exp(-distance_2*0.1)
        end_probs[j] = prob_1 + prob_2
    
    # Normalize ending probabilities
    end_probs = end_probs / end_probs.sum()
    
    # Create the d x d order distribution matrix
    order_distribution = np.outer(start_probs, end_probs)
    
    return order_distribution


def generate_order_distribution_IV(d=30):
    """
    Uniformly at random generate the distribution of dxd
    """
    return np.ones((d, d)) / (d ** 2)


def generate_order_distribution_NYC(d=15):
    """
    Load the preprocessed order distribution for NYC dataset
    """
    order_distribution = np.load('order_distribution.npy')
    assert order_distribution.shape == (d, d), "Order distribution shape mismatch."
    # Normalize to ensure it's a valid probability distribution
    order_distribution = order_distribution / order_distribution.sum()
    return order_distribution


reward_matrix = fixed_reward_NYC()


def sample_order(order_distribution, num_order=1):
    """
    Sample orders from the distribution
    
    Args:
        order_distribution (np.ndarray): d x d matrix representing order probabilities
        num_order (int): Number of orders to sample (default: 1)
        
    Returns:
        list: List of tuples (i, j) representing orders from zone i to zone j
    """
    d = order_distribution.shape[0]
    orders = []
    
    for _ in range(num_order):
        i = np.random.choice(d, p=order_distribution.sum(axis=1))
        j = np.random.choice(d, p=order_distribution[i]/order_distribution[i].sum())
        reward = reward_matrix[i, j]
        orders.append(Order(i, j, reward))

    return orders


def action_to_policy(state, action, s_k):
    """
    Convert action to policy representation
    
    Args:
        action (np.ndarray): Array of length num_orders where each element is the assigned driver index
        s_k (int): The target state
    """
    mask = (action == s_k)
    policy = mask.astype(int)
    policy = np.append(policy, state[s_k] - policy.sum())  # Add the probability of not being assigned
    return policy / policy.sum()


def compute_value_function(P: np.ndarray, R: np.ndarray, g: float) -> np.ndarray:
    """
    Compute the Value Function given the Transition Matrix and Reward Matrix
    """
    return np.linalg.inv(np.eye(P.shape[0]) - g * P) @ R

