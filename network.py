import numpy as np
from typing import Tuple, List
from numpy.typing import NDArray

import gymnasium as gym
from environment import MazeEnv
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.utils import get_action_masks
from stable_baselines3.common.logger import configure

from pygame_screen_record import ScreenRecorder


class Network:

    def __init__(self,
                 fixed_target_location: NDArray[float] = np.array([90., 100.]),
                 walls: Tuple[List[List[float]]] = ([[10., 10.], [400., 10.]], [[400., 10.], [450., 60.]], [[450., 60.], [60., 450.]],
                              [[60., 450.], [10., 400.]], [[10., 400.], [10., 10.]]),
                 arcs: Tuple[Tuple[Tuple[float, float], Tuple[float, float], float]] = (((60., 360.), (100., 100.), 40.),),
                 n_steps_per_episode: int = 2048, n_episodes: int = 30,
                 learning_rate: float = 3e-4, ent_coef: float = 0.05,
                 reset_after_n_steps: int = None,
                 reset_after_n_consecutive_rewards: int = None,
                 log_dir: str = None,
                 render: bool = True):

        self.n_steps_per_episode = n_steps_per_episode
        self.n_episodes = n_episodes
        self.render = render
        self.total_timesteps = int(n_steps_per_episode * n_episodes)

        env = gym.make("environment-v0",
                       fixed_target_location=fixed_target_location,
                       walls=walls,
                       arcs=arcs,
                       walls_form_polygon=True,
                       render_mode='human' if self.render else None,
                       n_steps_per_episode=self.n_steps_per_episode,
                       terminate_after_n_steps=self.total_timesteps,
                       reset_after_n_steps=reset_after_n_steps,
                       reset_after_n_consecutive_rewards=reset_after_n_consecutive_rewards,
                       do_not_terminate=True)
        env.reset()

        self.learning_rate = learning_rate
        self.ent_coef = ent_coef

        self.log_dir = f'logs/agent_{self.learning_rate}_{self.n_episodes}_{ent_coef}/' if log_dir is None else log_dir

        self.env = env

    def train(self,
              seed: int = None,
              save_pygame_animation: bool = False,
              save_fps: int = 100,
              save_to: str = "my_training_recording.mp4",
              save_model: bool = True,
              save_model_to: str = "my_model"):

        if save_pygame_animation:
            recorder = ScreenRecorder(save_fps)  # pass your desired fps
            recorder.start_rec()  # start recording
        # Increase ent_coef to encourage exploration, this resulted in a better solution.
        model = MaskablePPO('MultiInputPolicy', self.env, n_steps=self.n_steps_per_episode, batch_size=64, n_epochs=10,
                            learning_rate=self.learning_rate,
                            verbose=1, device='cpu', ent_coef=self.ent_coef,
                            seed=seed)
        logger = configure(self.log_dir, ["stdout", "csv"])
        model.set_logger(logger)
        model.learn(total_timesteps=self.total_timesteps)

        if save_model:
            model.save(save_model_to)

        if save_pygame_animation:
            print("Saving recording...")
            recorder.stop_rec()
            recorder.save_recording(save_to)

        self.env.close()

    def test(self, model_path, deterministic: bool = False):
        model = MaskablePPO.load(model_path, env=self.env)
        logger = configure(self.log_dir, ["stdout", "csv"])
        model.set_logger(logger)
        rewards = 0
        # Run a test
        obs, _ = self.env.reset()

        count = 0
        while True and count <= self.total_timesteps:
            action_masks = get_action_masks(self.env)
            action, _ = model.predict(observation=obs, deterministic=deterministic,
                                      action_masks=action_masks)
            obs, reward, terminated, _, _ = self.env.step(action)
            rewards += reward

            if terminated:
                break

            count += 1

        print(f"Total rewards: {rewards}")

