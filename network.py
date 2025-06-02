import gymnasium as gym
from environment import MazeEnv
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.utils import get_action_masks

from stable_baselines3.common.vec_env.subproc_vec_env import SubprocVecEnv
from stable_baselines3.common.env_util import make_vec_env
from sb3_contrib.common.maskable.callbacks import  MaskableEvalCallback
from stable_baselines3.common.callbacks import StopTrainingOnNoModelImprovement, StopTrainingOnRewardThreshold

import os
import numpy as np

from pygame_screen_record import ScreenRecorder

from environment_plotter import EnvironmentPlotter

model_dir = "models"
log_dir = "logs"


def train(n_steps_per_episode: int = 2048, n_episodes: int = 30,
          render: bool = False,
          save_pygame_animation: bool = False,
          save_to: str = "my_training_recording.mp4"):
    #env = make_vec_env("environment-v0", n_envs=12,
    #                   env_kwargs={'render_mode': 'human',
    #                               'fixed_target_location': np.array([110., 120.]),
    #                               'walls': ([[10., 10.], [500., 10.]], [[500., 10.], [10., 500.]], [[10., 500.], [10., 10.]]),
    #                               'arcs': (((0., 300.), (100., 100.), 50.),),
    #                               'walls_form_polygon': True},
    #                   vec_env_cls=SubprocVecEnv)

    env = gym.make("environment-v0",
                   fixed_target_location=np.array([90., 100.]),
                   walls=([[10., 10.], [400., 10.]], [[400., 10.], [450., 60.]], [[450., 60.], [60., 450.]], [[60., 450.], [10., 400.]], [[10., 400.], [10., 10.]]),
                   arcs=(((60., 360.), (100., 100.), 40.),),
                   walls_form_polygon=True,
                   render_mode='human' if render else None,
                   n_steps_per_episode=n_steps_per_episode,
                   terminate_after_n_steps=int(n_steps_per_episode*n_episodes),
                   do_not_terminate=True)
    env.reset()

    if save_pygame_animation:
        recorder = ScreenRecorder(100)  # pass your desired fps
        recorder.start_rec()  # start recording
    # Increase ent_coef to encourage exploration, this resulted in a better solution.
    model = MaskablePPO('MultiInputPolicy', env, n_steps=n_steps_per_episode, batch_size=64, n_epochs=10,
                        learning_rate=3e-4,
                        verbose=1, device='cpu', ent_coef=0.05)

    model.learn(total_timesteps=int(n_steps_per_episode*n_episodes))

    if save_pygame_animation:
        print("Saving recording...")
        recorder.stop_rec()
        recorder.save_recording(save_to)
    env.close()
    return env


def test(model_name, render=True):
    env = gym.make("environment-v0",
                   fixed_target_location=np.array([90., 100.]),
                   walls=([[10., 10.], [400., 10.]], [[400., 10.], [450., 60.]], [[450., 60.], [60., 450.]], [[60., 450.], [10., 400.]], [[10., 400.], [10., 10.]]),
                   arcs=(((60., 360.), (100., 100.), 40.),),
                   walls_form_polygon=True,
                   render_mode='human')
    # Load model
    model = MaskablePPO.load(f'models/MaskablePPO/{model_name}', env=env)

    rewards = 0
    # Run a test
    obs, _ = env.reset()

    while True:
        action_masks = get_action_masks(env)
        action, _ = model.predict(observation=obs, deterministic=True, action_masks=action_masks) # Turn on deterministic, so predict always returns the same behavior
        obs, reward, terminated, _, _ = env.step(action)
        rewards += reward

        if terminated:
            break

    print(f"Total rewards: {rewards}")


if __name__ == '__main__':
    n_steps_per_episode = 2048
    i = 0
    env = train(save_to=f"my_training_recording{i + 1}.mp4", n_steps_per_episode=n_steps_per_episode, n_episodes=16*10)
    environment_plotter = EnvironmentPlotter(env, n_steps_per_episode=n_steps_per_episode)
    environment_plotter.plot_episode_grid(save_dir='agents/agent_3e-4_160')
