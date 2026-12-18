from main import multiprotocol_testing_metrics


n_steps_per_rollout = 2048
learning_rate = 3e-4
ent_coef = 0.01
n_rollouts_train = 16*65
n_rollouts_test = 16

multiprotocol_testing_metrics(n_steps_per_rollout=n_steps_per_rollout, n_rollouts_train=n_rollouts_train, n_rollouts_test=n_rollouts_test,
                              learning_rate=learning_rate, ent_coef=ent_coef,
                              distinguish_wall_from_arc=True)
