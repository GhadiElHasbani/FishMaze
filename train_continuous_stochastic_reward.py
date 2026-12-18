from main import run_network


n_steps_per_rollout = 2048
learning_rates = [3e-4]
ent_coefs = [0., 0.01, 0.02, 0.03, 0.05, 0.07]
n_rollouts_train = 16*65
n_rollouts_test = 16*2

run_network(protocol='continuous', n_steps_per_rollout=n_steps_per_rollout, n_rollouts_train=n_rollouts_train, n_rollouts_test=n_rollouts_test,
            learning_rates=learning_rates, ent_coefs=ent_coefs, stochastic_reward=True, stochastic_reward_each_n_steps=n_steps_per_rollout*16)
