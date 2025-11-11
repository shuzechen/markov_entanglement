import numpy as np
import matplotlib.pyplot as plt



def plot_results_entanglement(mean_ent, std_ent):
    mean_ent.insert(0, 0)
    std_ent.insert(0, 0)

    plt.rcParams['font.family'] = ['serif']
    plt.rcParams['font.serif'] = ['Times New Roman'] + plt.rcParams['font.serif']
    plt.rcParams.update({'font.size': 15})
    
    x = range(0, 1200+1, 150)
    # multiply mean_ent and std_ent by x
    mean_ent = [m * x[i] for i, m in enumerate(mean_ent)]
    std_ent = [s * x[i] for i, s in enumerate(std_ent)]
    plt.figure(figsize=(8, 6))
    plt.errorbar(x, mean_ent, yerr=std_ent, fmt = 'o',capsize = 5, markeredgewidth = 1)
    plt.plot(x, mean_ent, '-', label='Monte-Carlo') 
    plt.xlabel('Number of Agents')
    x_ticks = [150*i for i in range(10)]
    # x_ticks = [200*i for i in range(10)]
    plt.xticks(x_ticks)

    # Calculate the constant C based on the first data point
    C = mean_ent[1] / np.sqrt(200)
    
    # Generate a smooth curve for the theoretical relationship
    x_smooth = np.linspace(0, 1350, 2000)
    y_theory_smooth = [C * np.sqrt(xi) for xi in x_smooth]
    
    # Using N·E(P)
    # Set y-axis to display with one decimal place
    plt.gca().yaxis.set_major_formatter(plt.matplotlib.ticker.FormatStrFormatter('%.1f'))
    # Plot the theoretical curve
    plt.plot(x_smooth, y_theory_smooth, '-', label='$O(\sqrt{N})$')
    
    # plt.ylabel('$\|Q^\pi-\hat{Q}\|_\mu$')
    plt.title('Empirical Measure of Entanglement')
    plt.legend(loc='upper left', fontsize=14)
    plt.grid(True)
    plt.savefig('results_NYC/ent_vs_N_RH.png')



def plot_results_entanglement_II(mean_ent, std_ent):
    # mean_ent.insert(0, 0)
    # std_ent.insert(0, 0)

    plt.rcParams['font.family'] = ['serif']
    plt.rcParams['font.serif'] = ['Times New Roman'] + plt.rcParams['font.serif']
    plt.rcParams.update({'font.size': 15})

    x = [150*(i+1) for i in range(len(mean_ent))]
    # multiply mean_ent and std_ent by x
    mean_ent = [m for i, m in enumerate(mean_ent)]
    std_ent = [s for i, s in enumerate(std_ent)]
    plt.figure(figsize=(8, 6))
    plt.errorbar(x, mean_ent, yerr=std_ent, fmt = 'o',capsize = 5, markeredgewidth = 1)
    plt.plot(x, mean_ent, '-', label='Monte-Carlo') 
    plt.xlabel('Number of Agents')
    x_ticks = [150*i for i in range(11)]
    # x_ticks = [200*i for i in range(10)]
    plt.xticks(x_ticks)

    # Calculate the constant C based on the first data point
    C = mean_ent[3] * np.sqrt(600)
    
    # Generate a smooth curve for the theoretical relationship
    x_smooth = np.linspace(0, 1600, 2000)
    y_theory_smooth = [C / np.sqrt(xi) for xi in x_smooth]
    
    # Using N·E(P)
    # Set y-axis to display with one decimal place
    # plt.gca().yaxis.set_major_formatter(plt.matplotlib.ticker.FormatStrFormatter('%.1f'))
    # # Plot the theoretical curve
    # plt.plot(x_smooth, y_theory_smooth, '-', label='$O(\sqrt{N})$')
    
    # Using E(P)
        # Set y-axis to display as percentages with one decimal place
    plt.gca().yaxis.set_major_formatter(plt.matplotlib.ticker.FormatStrFormatter('%.3f'))
    # Set y-axis ticks with intervals of 0.01 up to 0.05
    y_ticks = np.arange(0, 0.075, 0.015)
    plt.yticks(y_ticks)
    # Set y-axis limits to truncate at 0.075
    plt.ylim(0, 0.075)

    # Plot the theoretical curve
    plt.plot(x_smooth, y_theory_smooth, '-', label='$O(1/\sqrt{N})$')
 

    # plt.ylabel('$\|Q^\pi-\hat{Q}\|_\mu$')
    plt.title('Empirical Measure of Entanglement')
    plt.legend(loc='upper left', fontsize=14)
    plt.grid(True)
    plt.savefig('results_NYC/ent_vs_N_RH.png')



def plot_relative_loss(mean_loss, std_loss, Q_value):
    mean_loss = [mean_loss[i] / Q_value[i] for i in range(len(mean_loss))]
    std_loss = [std_loss[i] / Q_value[i] for i in range(len(std_loss))]
    # mean_loss.insert(0, 0)
    # std_loss.insert(0, 0)
    plt.rcParams['font.family'] = ['serif']
    plt.rcParams['font.serif'] = ['Times New Roman'] + plt.rcParams['font.serif']
    plt.rcParams.update({'font.size': 15})
    
    x = [150*(i+1) for i in range(len(mean_loss))]
    plt.figure(figsize=(8, 6))
    plt.errorbar(x, mean_loss, yerr=std_loss, fmt = 'o',capsize = 5, markeredgewidth = 1)
    plt.plot(x, mean_loss, '-', label='Local TD') 
    plt.xlabel('Number of Agents')
    x_ticks = [150*i for i in range(11)]
    plt.xticks(x_ticks)

    # Calculate the constant C based on the first data point
    C = mean_loss[1] * np.sqrt(300)

    # Generate a smooth curve for the theoretical relationship
    x_smooth = np.linspace(0, 1600, 2000)
    y_theory_smooth = [C / np.sqrt(xi) for xi in x_smooth]
    
    # Set y-axis to display as percentages with one decimal place
    plt.gca().yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(xmax=1.0, decimals=1))
    # Set y-axis ticks with intervals of 0.01 up to 0.05
    y_ticks = np.arange(0, 0.15, 0.03)
    plt.yticks(y_ticks)
    # Set y-axis limits to truncate at 0.15
    plt.ylim(0, 0.15)

    # Plot the theoretical curve
    plt.plot(x_smooth, y_theory_smooth, '-', label='$O(1/\sqrt{N})$')
    
    # plt.ylabel('$\|Q^\pi-\hat{Q}\|_\mu$')
    plt.title('Relative Error')
    plt.legend(loc='upper left', fontsize=14)
    plt.grid(True)
    plt.savefig('results_NYC/loss_vs_N_relative_RH.png')