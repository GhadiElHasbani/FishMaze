from environment_plotter import EnvironmentPlotter
from network import Network


n_steps_per_episode = 2048
learning_rates = [3e-4, 3e-5]
ent_coefs = [0., 0.01, 0.02, 0.03, 0.05, 0.07]
n_episodes_train = 16*65
n_episodes_test = 16*2

for learning_rate in learning_rates:
    for ent_coef in ent_coefs:
        save_model_to = f'models/consecutive_reward/agent_{learning_rate}_{n_episodes_train}_{ent_coef}'

        # train
        net = Network(n_steps_per_episode=n_steps_per_episode, n_episodes=n_episodes_train,
                      learning_rate=learning_rate, ent_coef=ent_coef,
                      reset_after_n_consecutive_rewards=5,
                      log_dir=f'logs/consecutive_reward/agent_{learning_rate}_{n_episodes_train}_{ent_coef}/train/',
                      render=False)

        net.train(save_model_to=save_model_to)

        environment_plotter = EnvironmentPlotter(net)
        training_results_dir = f'agents/consecutive_reward/agent_{learning_rate}_{n_episodes_train}_{ent_coef}/train'
        environment_plotter.plot_episode_grid(save_dir=training_results_dir, show=False)
        environment_plotter.plot_tube_metrics(save_dir=training_results_dir, show=False)
        environment_plotter.plot_learning_curve(save_dir=training_results_dir, show=False)

        # test
        test_net = Network(n_steps_per_episode=n_steps_per_episode, n_episodes=n_episodes_test,
                           learning_rate=learning_rate, ent_coef=ent_coef,
                           reset_after_n_steps=n_steps_per_episode * 4,
                           log_dir=f'logs/consecutive_reward/agent_{learning_rate}_{n_episodes_train}_{ent_coef}/test/',
                           render=False)
        test_net.test(save_model_to, deterministic=False)

        environment_plotter_test = EnvironmentPlotter(test_net)
        testing_results_dir = f'agents/consecutive_reward/agent_{learning_rate}_{n_episodes_train}_{ent_coef}/test'
        environment_plotter_test.plot_episode_grid(save_dir=testing_results_dir, show=False)
        environment_plotter_test.plot_tube_metrics(save_dir=testing_results_dir, show=False)
        environment_plotter_test.plot_learning_curve(save_dir=testing_results_dir, show=False)
