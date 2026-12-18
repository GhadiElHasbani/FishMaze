from main import run_network


n_steps_per_rollout = 2048
page_size = 16
learning_rates = [3e-4]
ent_coefs = [0.01]
n_rollouts_train = page_size*65
n_rollouts_test = page_size*2
n_agents = 5

run_network(protocol='continuous', n_steps_per_rollout=n_steps_per_rollout, n_rollouts_train=n_rollouts_train, n_rollouts_test=n_rollouts_test,
            plot_trajectories_for_first_agent_only=True,
            learning_rates=learning_rates, ent_coefs=ent_coefs, distinguish_wall_from_arc=True, n_agents=n_agents,
            stochastic_reward=True, reset_after_max_n_steps_since_last_reset=page_size*n_steps_per_rollout)
