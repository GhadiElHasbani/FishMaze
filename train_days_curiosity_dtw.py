from main import run_network


n_steps_per_rollout = 2048
learning_rates = [3e-4]
ent_coefs = [0.]
n_rollouts_train = 16*80
n_rollouts_test = 16*40

run_network(protocol='days', n_agents=21, n_steps_per_rollout=n_steps_per_rollout, n_rollouts_train=n_rollouts_train, n_rollouts_test=n_rollouts_test,
            learning_rates=learning_rates, ent_coefs=ent_coefs, test_reg=False, test_pots=True, test_2_tubes=False, two_pot_test=True,
            curiosity_reward=True, new_tank=True, parallelize_agents=True,
            distinguish_wall_from_arc=True,
            distinguish_wall_from_wall=[1,1,1,1,1,3,3],
            include_distance_to_wall=True)
