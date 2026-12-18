from main import run_network


n_steps_per_rollout = 2048
learning_rates = [3e-4]
ent_coefs = [0.1]
n_rollouts_train = 16*65
n_rollouts_test = 16*2

run_network(protocol='continuous', n_steps_per_rollout=n_steps_per_rollout, n_rollouts_train=n_rollouts_train, n_rollouts_test=n_rollouts_test,
            learning_rates=learning_rates, ent_coefs=ent_coefs,
            distinguish_wall_from_arc=True, distinguish_wall_from_wall=[1,3,3,4,1],
            include_distance_to_wall=True)
