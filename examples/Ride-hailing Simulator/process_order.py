import numpy as np
import pandas as pd
import os


zone_dict = {
    1: [103, 104, 10],
    2: [12, 13, 261],
    3: [87,88],
    4: [125, 231, 45, 209, 158, 249],
    5: [113,114, 211,144, 79,148, 4,232],
    6:[68,246, 100,186,90,164,234, 107,170],
    7: [137, 224, 50, 48, 163,230,161],
    8: [162,229,233, 239,143,142, 24,151,238],
    9:[43, 237,141,140, 202],
    10: [236,263,262, 75],
    11:[194, 152,166],
    12: [42, 41, 174],
    13: [116,244,120],
    14: [243,128,127,153]
}



zone_to_group_map_list = [
  0, 15, 15, 15, 5, 15, 15, 15, 15, 15, 
  1, 15, 2, 2, 15, 15, 15, 15, 15, 15, 
  15, 15, 15, 15, 8, 15, 15, 15, 15, 15, 
  15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 
  12, 12, 9, 15, 4, 15, 15, 7, 7, 7, 
  15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 
  15, 15, 15, 15, 15, 15, 15, 6, 15, 15, 
  15, 15, 15, 15, 10, 15, 15, 15, 5, 15, 
  15, 15, 15, 15, 15, 15, 15, 3, 3, 6, 
  15, 15, 15, 15, 15, 15, 15, 15, 15, 6, 
  1, 15, 15, 1, 15, 15, 15, 6, 15, 15, 
  15, 15, 5, 5, 15, 13, 15, 15, 15, 13, 
  15, 15, 15, 15, 4, 15, 14, 14, 15, 15, 
  15, 2, 15, 7, 15, 15, 7, 15, 15, 9, 
  9, 8, 8, 5, 15, 5, 15, 5, 7, 15, 
  8, 11, 14, 15, 15, 15, 15, 4, 15, 15, 
  7, 8, 7, 6, 15, 11, 15, 15, 15, 6, 
  15, 15, 15, 15, 12, 15, 15, 6, 15, 15, 
  15, 15, 15, 15, 15, 6, 15, 15, 15, 15, 
  15, 15, 15, 15, 15, 15, 15, 15, 15, 11, 
  15, 15, 9, 15, 15, 15, 15, 15, 15, 4, 
  15, 5, 15, 15, 15, 15, 15, 15, 15, 15, 
  15, 15, 15, 7, 15, 15, 15, 15, 8, 7, 
  4, 15, 5, 8, 6, 10, 9, 8, 8, 8, 
  15, 15, 14, 13, 15, 6, 15, 15, 4, 15, 
  15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 
  2, 10, 10
]

def load_preprocessed_data(data_dir='RH_PE'):
    """
    Load preprocessed order data from saved numpy arrays.
    
    Returns:
        tuple: (order_distribution, reward_mean, reward_std, distance_matrix)
    """
    order_distribution = np.load(os.path.join(data_dir, 'order_distribution.npy'))
    reward_mean = np.load(os.path.join(data_dir, 'reward_mean.npy'))
    reward_std = np.load(os.path.join(data_dir, 'reward_std.npy'))
    distance_matrix = np.load(os.path.join(data_dir, 'distance_matrix.npy'))
    
    return order_distribution, reward_mean, reward_std, distance_matrix


if __name__ == "__main__":
    d = 15  # 15 groups (1-15), stored in array indices 0-14
    order_distribution = np.zeros((d, d))
    reward_mean = np.zeros((d, d))
    reward_std = np.zeros((d, d))
    distance_matrix = np.zeros((d, d))
    
    # TODO: Read order.csv
    print("Reading orders.csv...")
    df = pd.read_csv('orders.csv')
    print(f"Total orders loaded: {len(df)}")
    
    # Convert columns to numeric, handling any errors
    df['PULocationID'] = pd.to_numeric(df['PULocationID'], errors='coerce')
    df['DOLocationID'] = pd.to_numeric(df['DOLocationID'], errors='coerce')
    df['total_amount'] = pd.to_numeric(df['total_amount'], errors='coerce')
    df['trip_distance'] = pd.to_numeric(df['trip_distance'], errors='coerce')
    
    # Drop rows with NaN values
    df = df.dropna()
    print(f"Orders after cleaning: {len(df)}")
    
    # Map Zone IDs to Group IDs (1-based), then convert to 0-based array indices
    # zone_to_group_map_list[zone_id] gives group_id (1-30)
    # We store in array index group_id - 1 (0-29)
    df['PU_Group'] = df['PULocationID'].apply(lambda x: zone_to_group_map_list[int(x)] if int(x) < len(zone_to_group_map_list) else 0)
    df['DO_Group'] = df['DOLocationID'].apply(lambda x: zone_to_group_map_list[int(x)] if int(x) < len(zone_to_group_map_list) else 0)
    
    # Filter out orders with group 0 (invalid zones)
    df_valid = df[(df['PU_Group'] > 0) & (df['DO_Group'] > 0)].copy()
    print(f"Valid orders (groups 1-30): {len(df_valid)}")
    
    # Convert to 0-based indexing for array storage
    df_valid['PU_Group'] = df_valid['PU_Group'] - 1
    df_valid['DO_Group'] = df_valid['DO_Group'] - 1
    
    # Store rewards and distances for each group pair
    reward_sums = {}
    distance_sums = {}
    reward_squared_sums = {}
    order_counts = {}
    
    for idx, row in df_valid.iterrows():
        pu_group = int(row['PU_Group'])
        do_group = int(row['DO_Group'])
        reward = row['total_amount']
        distance = row['trip_distance']
        
        key = (pu_group, do_group)
        
        if key not in order_counts:
            order_counts[key] = 0
            reward_sums[key] = 0.0
            reward_squared_sums[key] = 0.0
            distance_sums[key] = 0.0
        
        order_counts[key] += 1
        reward_sums[key] += reward
        reward_squared_sums[key] += reward ** 2
        distance_sums[key] += distance
    
    # 1. Generate order_distribution based on group
    print("\nGenerating order_distribution...")
    for (pu, do), count in order_counts.items():
        order_distribution[pu, do] = count
    
    # 2. Generate reward_mean and reward_std based on group
    print("Generating reward_mean and reward_std...")
    for (pu, do), count in order_counts.items():
        mean_reward = reward_sums[(pu, do)] / count
        reward_mean[pu, do] = mean_reward
        
        # Calculate std: sqrt(E[X^2] - E[X]^2)
        mean_squared = reward_squared_sums[(pu, do)] / count
        variance = mean_squared - mean_reward ** 2
        reward_std[pu, do] = np.sqrt(max(0, variance))  # max to handle numerical errors
    
    # 3. Generate distance_matrix based on group
    print("Generating distance_matrix...")
    for (pu, do), count in order_counts.items():
        distance_matrix[pu, do] = distance_sums[(pu, do)] / count
    
    # 4. Store the numpy arrays
    print("\nSaving preprocessed data...")
    np.save('order_distribution.npy', order_distribution)
    np.save('reward_mean.npy', reward_mean)
    np.save('reward_std.npy', reward_std)
    np.save('distance_matrix.npy', distance_matrix)
    
    print("\nPreprocessing complete!")
    print(f"Order distribution shape: {order_distribution.shape}")
    print(f"Note: array[i,j] corresponds to group (i+1, j+1)")
    print(f"Total orders in distribution: {np.sum(order_distribution)}")
    print(f"Non-zero entries in order_distribution: {np.count_nonzero(order_distribution)}")
    print(f"Reward mean range: [{np.min(reward_mean[reward_mean > 0]):.2f}, {np.max(reward_mean):.2f}]")
    print(f"Reward std range: [{np.min(reward_std[reward_std > 0]):.2f}, {np.max(reward_std):.2f}]")
    print(f"Distance range: [{np.min(distance_matrix[distance_matrix > 0]):.2f}, {np.max(distance_matrix):.2f}]")
    print("\nFiles saved:")
    print("  - order_distribution.npy")
    print("  - reward_mean.npy")
    print("  - reward_std.npy")
    print("  - distance_matrix.npy")
    print("\nUse load_preprocessed_data() to load these arrays.")