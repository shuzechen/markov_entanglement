## Simulator for Homogeneous RMAB
### Setup
1. `N` agents with `2` actions
2. A given index policy $\pi$
3. `d` states
4. `alpha` activations
#### Utility Function
1. `generate_Transition_Matrix` function output two `d x d` matrix
2. `env.step` next config
3. `env.m_star` compute by iteration
### Agent
1. Learn by `sarsa`. Use a resample trick for implementation convenienvce. 
2. Transition matrix of size `2d x 2d`


### Testings
1. $\|m-m^*\|_\infty$ taking average
2. $|\pi(a_1=1|s)-\pi^\ast(a_1|s_1)|$ taking average
3. Test $O(\sqrt N)$ in policy evaluation
4. Test Markov entanglement
   
### Usage
Set up the configuration in `run.py` and then
```
python run.py
```