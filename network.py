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

model_dir = "models"
log_dir = "logs"


def train(save_to: str = "my_training_recording.mp4"):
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
                   render_mode='human')
    env.reset()
    recorder = ScreenRecorder(100)  # pass your desired fps
    recorder.start_rec()  # start recording
    # Increase ent_coef to encourage exploration, this resulted in a better solution.
    model = MaskablePPO('MultiInputPolicy', env, n_steps=2048, batch_size=64, n_epochs=10,
                        verbose=1, device='cpu', tensorboard_log=log_dir, ent_coef=0.05)

    eval_callback = MaskableEvalCallback(
        env,
        eval_freq=int(1000),
        # callback_on_new_best = StopTrainingOnRewardThreshold(reward_threshold=???, verbose=1)
        # callback_after_eval  = StopTrainingOnNoModelImprovement(max_no_improvement_evals=???, min_evals=???, verbose=1)
        verbose=1,
        best_model_save_path=os.path.join(model_dir, 'MaskablePPO'),
    )

    """
    total_timesteps: pass in a very large number to train (almost) indefinitely.
    callback: pass in reference to a callback fuction above
    """
    model.learn(total_timesteps=int(2048*30))#, callback=eval_callback)

    recorder.stop_rec()
    recorder.save_recording(save_to)
    env.close()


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
    terminated = False

    while True:
        action_masks = get_action_masks(env)
        action, _ = model.predict(observation=obs, deterministic=True, action_masks=action_masks) # Turn on deterministic, so predict always returns the same behavior
        obs, reward, terminated, _, _ = env.step(action)
        rewards += reward

        if terminated:
            break

    print(f"Total rewards: {rewards}")


if __name__ == '__main__':
    train()