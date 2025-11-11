import numpy as np
import tqdm
from utils import *
from Agent import *
from Env import *
from plot import *
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import cvxpy as cp

import warnings
warnings.filterwarnings("ignore", category=UserWarning)


def run_entanglement_trial(env, agent, states):
    """Run a single entanglement estimation trial"""
    # np.random.seed(trial_seed)
    
    order = env.sample_orders()
    
    # Group data by location for independent optimization
    location_data = {s_k: {'policies': [], 'weights': []} for s_k in range(env.d)}
    
    for state in states:
        for s_k in range(env.d):
            if state[s_k] == 0:
                continue
            policy = action_to_policy(state, agent.select_action(state, order), s_k)
            location_data[s_k]['policies'].append(policy)
            location_data[s_k]['weights'].append(state[s_k] / (2 * env.N))
    
    total_loss = 0
    total_count = 0
    
    # Optimize independently for each location s_k
    for s_k in range(env.d):
        if not location_data[s_k]['policies']:
            continue
            
        # Data for this location only
        policies_sk = np.array(location_data[s_k]['policies'])  # Shape: (num_terms_sk, num_order+1)
        weights_sk = np.array(location_data[s_k]['weights'])    # Shape: (num_terms_sk,)
        
        # CVXPY variable for this location only (much smaller problem)
        pi_star_sk = cp.Variable(env.num_order+1, nonneg=True)
        
        # Vectorized objective for this location
        # Compute all L1 norms for this location at once
        l1_norms = cp.norm(policies_sk - pi_star_sk, 1, axis=1)  # Shape: (num_terms_sk,)
        weighted_norms = cp.multiply(weights_sk, l1_norms)  # Element-wise multiplication
        
        # Objective: minimize weighted L1 loss for this location
        objective = cp.Minimize(cp.sum(weighted_norms))
        
        # Constraint: pi_star_sk sums to 1 (probability simplex)
        constraints = [cp.sum(pi_star_sk) == 1]
        
        # Solve the independent problem for this location
        prob = cp.Problem(objective, constraints)
        location_loss = prob.solve()
        
        if location_loss is not None and not np.isinf(location_loss):
            total_loss += location_loss
            total_count += len(policies_sk)
    
    # Return average loss across all states
    return total_loss / len(states) if len(states) > 0 else float('inf')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Ride-Hailing Simulator')
    parser.add_argument('-N', type=int, default=1350, help='Number of drivers')
    parser.add_argument('-d', type=int, default=15, help='Number of locations')
    parser.add_argument('--num_order', type=int, default=135, help='Number of orders per time step')
    parser.add_argument('--gamma', type=float, default=0.5, help='Discount factor')
    parser.add_argument('--num_steps', type=int, default=7000, help='Number of simulation steps')
    parser.add_argument('--num_rho', type=int, default=50, help='Number of samples for policy evaluation')
    parser.add_argument('--simulate', type=bool, default=False, help='Whether to run the simulation')
    parser.add_argument('--NYC', type=bool, default=False, help='Whether to use NYC data')
    parser.add_argument('--test_entanglement', type=bool, default=False, help='Whether to test entanglement estimation')
    parser.add_argument('--test_evaluation', type=bool, default=False, help='Whether to test policy evaluation')
    parser.add_argument('--store', type=bool, default=False, help='Whether to store results')
    parser.add_argument('--plot_results', type=bool, default=True, help='Whether to plot results')
    args = parser.parse_args()

    if args.NYC:
        order_distribution = generate_order_distribution_NYC(d=args.d)
        distance_matrix = generate_distance_matrix_NYC(d=args.d)
    else:
        order_distribution = generate_order_distribution_IV(d=args.d)
        distance_matrix = generate_distance_matrix(d=args.d)
    env = Network(args.N, args.d, order_distribution, distance_matrix, args.num_order)
    agent = Agent(args.N, args.d, args.gamma, distance_matrix)
    local_V_agent = Local_V_Agent(args.N, args.d, args.gamma)

    if args.simulate:
        total_reward = 0
        states = []
        print("Starting simulation...")
        for step in tqdm.tqdm(range(args.num_steps)):
            curr_orders = env.curr_orders
            action = agent.select_action(env.state, curr_orders)
            
            state, reward, transition_matrix, state_rewards = env.step(action)
            if step >= 0.2 * args.num_steps:
                states.append(state.copy())
                local_V_agent.update(transition_matrix, state_rewards)
            total_reward += (args.gamma ** step) * reward

            if (step + 1) % 100 == 0:
                print(f"The current state is {state}, the total reward is {total_reward}")

    # Estimate Entanglement
    if args.test_entanglement:
        num_trial_Z = 50
        print("Estimating entanglement...")
        
        # Use concurrent execution for trials
        entanglements = []
        with ProcessPoolExecutor(max_workers=10) as executor:
            # Submit all trials
            futures = [
                executor.submit(run_entanglement_trial, env, agent, states)
                for _ in range(num_trial_Z)
            ]
            
            # Collect results with progress bar
            for future in tqdm.tqdm(as_completed(futures), total=num_trial_Z, desc="Running trials"):
                entanglements.append(future.result())

        print(f"Estimated entanglement (average L1 loss): {np.mean(entanglements)} +- {np.std(entanglements)/np.sqrt(num_trial_Z)}")


    # Test Policy Evaluation
    if args.test_evaluation:
        local_Vs = local_V_agent.get_value()
        global_Q_values = []
        global_Q_stds = 0
        loss = []

        for _ in tqdm.tqdm(range(args.num_rho), desc="Policy Evaluation Samples"):
            mean_Q_MC, std_Q_MC = Value_Learning_MC(env, agent, args.gamma, num_sims=3*args.N)
            global_Q_values.append(mean_Q_MC)
            global_Q_stds += std_Q_MC
            state, reward, transition_matrix, state_rewards = env.step(agent.select_action(env.state, env.curr_orders))
            Q_value_Approx = np.sum( state_rewards + args.gamma * transition_matrix.dot(local_Vs) )
            loss.append(np.abs(Q_value_Approx - mean_Q_MC))

            print(f"Q-Value_Approx: {Q_value_Approx}")
            print(f"Q-Value_MC: {mean_Q_MC} +- {std_Q_MC}")
            print(f"Diff: {loss[-1]}")

        mean_loss = np.mean(loss)
        std_loss = np.std(loss)
        global_Q_stds /= args.num_rho
        print(f"Loss: {mean_loss} +- {std_loss/np.sqrt(args.num_rho) + global_Q_stds}")
        mean_global_Q_values = np.mean(global_Q_values)

        if args.store:
            with open(f"results_NYC/result_{args.N}", "w") as f:
                # f.write(f"Q-values Approx: {Q_value_Approx} +- {std_Q_Approx/np.sqrt(args.num_evals)}\n")
                # f.write(f"Value_MC: {mean_Q_value_MC} +- {std_Q_Value_MC/np.sqrt(args.num_evals)}\n")
                f.write(f"Global Q-value: {mean_global_Q_values}\n")
                f.write(f"Loss: {mean_loss} +- {std_loss/np.sqrt(args.num_rho) + global_Q_stds}\n")
                if args.test_entanglement:
                    mean_ent = np.mean(entanglements)
                    std_ent = np.std(entanglements)
                    f.write(f"Entanglement: {mean_ent} +- {std_ent/np.sqrt(num_trial_Z)}\n")



    # Optionally plot results
    if args.plot_results:
        # mean_ent = []
        # std_ent = []
        mean_ent = []
        std_ent = []
        # plot_results_entanglement(mean_ent, std_ent)
        plot_results_entanglement_II(mean_ent, std_ent)

        # Results for N = 150, 300, 450, 600, 750, 900, 1050, 1200 (NYC)
        mean_loss = []
        std_loss = []
        mean_Qs = []
        plot_relative_loss(mean_loss, std_loss, mean_Qs)