import numpy as np
from typing import Tuple, List
from numpy.typing import NDArray

import gymnasium as gym

from curiosityPPO import CuriousMaskablePPO
from environment import MazeEnv
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.utils import get_action_masks
from stable_baselines3.common.logger import configure

from pygame_screen_record import ScreenRecorder

import time

from gymnasium.spaces.utils import flatten
import torch as th

class Network:

    def __init__(self,
                 fixed_target_location: NDArray[float] = np.array([90., 100.]),
                 walls: Tuple[List[List[float]]] = ([[10., 10.], [400., 10.]], [[400., 10.], [450., 60.]], [[450., 60.], [60., 450.]],
                              [[60., 450.], [10., 400.]], [[10., 400.], [10., 10.]]),
                 arcs: Tuple[Tuple[Tuple[float, float], Tuple[float, float], float]] = (((60., 360.), (100., 100.), 40.),),
                 obstacles: Tuple[List[List[float]]] = None,
                 n_steps_per_rollout: int = 2048, n_rollouts: int = 30,
                 learning_rate: float = 3e-4, ent_coef: float = 0.05,
                 sight_line_length: float = 1000.,
                 fixed_agent_reset_location: NDArray[float] = None,
                 include_distance_to_wall: bool = False,
                 distinguish_wall_from_arc: bool = False,
                 distinguish_arc_inside_outside: bool = False,
                 distinguish_wall_from_wall: List[int] = None,
                 introduce_pot_at_rollout: int = None,
                 reset_after_n_steps: int = None,
                 reset_after_n_consecutive_rewards: int = None,
                 reset_after_max_n_steps_since_last_reset: int = None,
                 stochastic_reward: bool = False,
                 stochastic_reward_each_n_steps: int = 2048 * 16,
                 novelty_reward: bool = False,
                 curiosity_reward: bool = False,
                 log_dir: str = None,
                 render: bool = True,
                 testing: bool = False):

        self.n_steps_per_rollout = n_steps_per_rollout
        self.n_rollouts = n_rollouts
        self.render = render
        self.total_timesteps = int(n_steps_per_rollout * n_rollouts)

        env = gym.make("environment-v0",
                       fixed_target_location=fixed_target_location,
                       fixed_agent_reset_location=fixed_agent_reset_location,
                       walls=walls,
                       arcs=arcs,
                       obstacles=obstacles,
                       walls_form_polygon=True,
                       include_distance_to_wall=include_distance_to_wall,
                       sight_line_length=sight_line_length,
                       distinguish_wall_from_arc=distinguish_wall_from_arc,
                       distinguish_arc_inside_outside=distinguish_arc_inside_outside,
                       distinguish_wall_from_wall=distinguish_wall_from_wall,
                       render_mode='human' if self.render else None,
                       introduce_pot_at_rollout=introduce_pot_at_rollout,
                       n_steps_per_rollout=self.n_steps_per_rollout,
                       terminate_after_n_steps=self.total_timesteps,
                       reset_after_n_steps=reset_after_n_steps,
                       reset_after_n_consecutive_rewards=reset_after_n_consecutive_rewards,
                       reset_after_max_n_steps_since_last_reset=reset_after_max_n_steps_since_last_reset,
                       stochastic_reward=stochastic_reward,
                       stochastic_reward_each_n_steps=stochastic_reward_each_n_steps,
                       novelty_reward=novelty_reward,
                       curiosity_reward=curiosity_reward,
                       do_not_terminate=True,
                       testing=testing)
        env.reset()

        self.learning_rate = learning_rate
        self.ent_coef = ent_coef
        self.log_dir = f'logs/agent_{self.learning_rate}_{self.n_rollouts}_{ent_coef}/' if log_dir is None else log_dir

        self.env = env

        self.curiosity_reward = curiosity_reward
        self.novelty_reward = novelty_reward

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

        if self.curiosity_reward:
            model = CuriousMaskablePPO("MultiInputPolicy", self.env,
                                        n_steps=self.n_steps_per_rollout,  batch_size=64, n_epochs=10, learning_rate=self.learning_rate, verbose=1,
                                        device="cpu", ent_coef=self.ent_coef, seed=seed,
                                        curiosity_beta=1., curiosity_feature_dim=128, curiosity_hidden_dim=256,
                                        curiosity_lr=1e-3, curiosity_epochs=1)
        else:

            model = MaskablePPO('MultiInputPolicy', self.env, n_steps=self.n_steps_per_rollout, batch_size=64, n_epochs=10,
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

        #if save_model:
        #    file = open(f'{save_model_to}.pkl', 'wb')
        #    pickle.dump(self.env.unwrapped, file)

    def test(self, model_path, deterministic: bool = False):

        if self.curiosity_reward:
            model = CuriousMaskablePPO.load(model_path, env=self.env)
        else:
            model = MaskablePPO.load(model_path, env=self.env)

        logger = configure(
            self.log_dir,
            ["stdout", "csv"],
        )
        model.set_logger(logger)

        obs, _ = self.env.reset()

        rollout_size = self.n_steps_per_rollout

        total_timesteps = 0
        iteration = 0

        start_time = time.time()

        while total_timesteps < self.total_timesteps:

            # =====================================================
            # Reset rollout statistics
            # =====================================================

            rollout_reward = 0.0

            intrinsic_rewards = []
            novelty_rewards = []

            num_transitions = 0

            # =====================================================
            # Collect one rollout
            # =====================================================

            for _ in range(rollout_size):

                if total_timesteps >= self.total_timesteps:
                    break

                action_masks = get_action_masks(self.env)

                action, _ = model.predict(
                    observation=obs,
                    deterministic=deterministic,
                    action_masks=action_masks,
                )

                next_obs, reward, terminated, truncated, info = (
                    self.env.step(action)
                )

                # -------------------------------------------------
                # Extrinsic reward
                # -------------------------------------------------

                rollout_reward += float(reward)

                # -------------------------------------------------
                # Curiosity
                # -------------------------------------------------

                if self.curiosity_reward:
                    obs_tensor = th.as_tensor(
                        obs["observation"],
                        dtype=th.float32,
                        device=model.device,
                    ).reshape(1, -1)

                    next_obs_tensor = th.as_tensor(
                        next_obs["observation"],
                        dtype=th.float32,
                        device=model.device,
                    ).reshape(1, -1)

                    action_value = int(np.asarray(action).reshape(-1)[0])

                    action_tensor = th.tensor(
                        [action_value],
                        dtype=th.long,
                        device=model.device,
                    )

                    intrinsic_reward = model.icm.get_intrinsic_reward(
                        obs_tensor,
                        next_obs_tensor,
                        action_tensor,
                    )

                    intrinsic_rewards.append(
                        intrinsic_reward.item()
                    )

                # -------------------------------------------------
                # Update counters
                # -------------------------------------------------

                num_transitions += 1
                total_timesteps += 1

                obs = next_obs

                # -------------------------------------------------
                # Episode ended
                # -------------------------------------------------

                if terminated or truncated:
                    obs, _ = self.env.reset()

            # =====================================================
            # End of rollout
            # =====================================================

            iteration += 1

            elapsed = time.time() - start_time

            fps = (
                total_timesteps / elapsed
                if elapsed > 0
                else 0
            )

            # =====================================================
            # Common metrics
            # =====================================================

            logger.record(
                "time/total_timesteps",
                total_timesteps,
            )

            logger.record(
                "time/fps",
                int(fps),
            )

            logger.record(
                "time/iterations",
                iteration,
            )

            logger.record(
                "time/time_elapsed",
                int(elapsed),
            )

            logger.record(
                "rollout/reward",
                rollout_reward,
            )

            # =====================================================
            # Curiosity metrics
            # =====================================================

            if self.curiosity_reward:

                if intrinsic_rewards:
                    logger.record(
                        "icm/mean_intrinsic_reward",
                        np.mean(intrinsic_rewards),
                    )

                logger.record(
                    "icm/num_transitions",
                    num_transitions,
                )

            # =====================================================
            # Novelty metrics
            # =====================================================

            if self.novelty_reward:

                logger.record(
                    "novelty/num_transitions",
                    num_transitions,
                )

            # =====================================================
            # Write rollout to CSV
            # =====================================================

            logger.dump(
                step=total_timesteps
            )
