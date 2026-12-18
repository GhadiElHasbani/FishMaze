import numpy as np
import torch
from gym.vector.utils import spaces
from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer, MaskableDictRolloutBuffer
from sb3_contrib.common.maskable.utils import is_masking_supported, get_action_masks

from stable_baselines3.common.utils import obs_as_tensor
from sb3_contrib import MaskablePPO

from icm import ICM


class CuriousMaskablePPO(MaskablePPO):

    def __init__(
        self,
        *args,
        curiosity_beta=1.,
        curiosity_feature_dim=128,
        curiosity_hidden_dim=256,
        curiosity_lr=1e-3,
        curiosity_epochs=1,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.curiosity_beta = curiosity_beta
        self.curiosity_epochs = curiosity_epochs

        # ----------------------------------------
        # Determine observation/action dimensions
        # ----------------------------------------

        obs_space = self.observation_space
        action_space = self.action_space

        obs_dim = obs_space["observation"].shape[0]

        assert hasattr(action_space, "n"), (
            "This ICM implementation expects Discrete actions."
        )

        n_actions = action_space.n

        # ----------------------------------------
        # ICM
        # ----------------------------------------

        self.icm = ICM(
            obs_dim=obs_dim,
            n_actions=n_actions,
            feature_dim=curiosity_feature_dim,
            hidden_dim=curiosity_hidden_dim,
        ).to(self.device)

        self.icm_optimizer = torch.optim.Adam(
            self.icm.parameters(),
            lr=curiosity_lr,
        )

        # Temporary rollout storage for ICM
        self.icm_states = []
        self.icm_next_states = []
        self.icm_actions = []

        self.icm_reward_sum = 0.0
        self.icm_reward_count = 0

    def _get_icm_observation(self, obs):
        """
        Extract the actual vector from the Dict observation.
        """

        return obs["observation"]

    def _calculate_intrinsic_reward(
        self,
        obs,
        next_obs,
        actions,
    ):
        obs_array = self._extract_icm_obs(obs)
        next_obs_array = self._extract_icm_obs(next_obs)

        obs_tensor = torch.as_tensor(
            obs_array,
            dtype=torch.float32,
            device=self.device,
        )

        next_obs_tensor = torch.as_tensor(
            next_obs_array,
            dtype=torch.float32,
            device=self.device,
        )

        actions_tensor = torch.as_tensor(
            actions,
            dtype=torch.long,
            device=self.device,
        )

        intrinsic_reward = self.icm.get_intrinsic_reward(
            obs_tensor,
            next_obs_tensor,
            actions_tensor,
        )

        return intrinsic_reward

    def _get_icm_next_obs(
        self,
        new_obs,
        dones,
        infos,
    ):
        """
        Construct the observation to use as s' for ICM.

        For normal transitions:
            new_obs

        For terminal transitions:
            infos[idx]["terminal_observation"]
        """

        # Copy the vectorized Dict observation
        icm_next_obs = {
            key: np.array(value, copy=True)
            for key, value in new_obs.items()
        }

        for idx, done in enumerate(dones):

            if not done:
                continue

            terminal_obs = infos[idx].get(
                "terminal_observation"
            )

            if terminal_obs is None:
                continue

            # terminal_obs is expected to have the same
            # Dict structure as the observation space.
            for key in icm_next_obs.keys():
                icm_next_obs[key][idx] = (
                    terminal_obs[key]
                )

        return icm_next_obs

    def _extract_icm_obs(self, obs):
        return obs["observation"]

    def _store_icm_transitions(
        self,
        obs,
        next_obs,
        actions,
        dones,
    ):
        states = self._extract_icm_obs(obs)
        next_states = self._extract_icm_obs(next_obs)

        for idx in range(len(actions)):

            self.icm_states.append(
                np.array(
                    states[idx],
                    copy=True,
                )
            )

            self.icm_next_states.append(
                np.array(
                    next_states[idx],
                    copy=True,
                )
            )

            self.icm_actions.append(
                int(actions[idx])
            )

    def collect_rollouts(
            self,
            env,
            callback,
            rollout_buffer,
            n_rollout_steps,
            use_masking=True,
    ) -> bool:

        assert isinstance(
            rollout_buffer,
            (
                MaskableRolloutBuffer,
                MaskableDictRolloutBuffer,
            ),
        ), "RolloutBuffer doesn't support action masking"

        assert (
                self._last_obs is not None
        ), "No previous observation was provided"

        # -----------------------------------------
        # Reset ICM rollout storage
        # -----------------------------------------

        self.icm_states = []
        self.icm_next_states = []
        self.icm_actions = []

        self.icm_reward_sum = 0.0
        self.icm_reward_count = 0

        # -----------------------------------------
        # PPO setup
        # -----------------------------------------

        self.policy.set_training_mode(False)

        n_steps = 0
        action_masks = None

        rollout_buffer.reset()

        if use_masking and not is_masking_supported(env):
            raise ValueError(
                "Environment does not support action masking. "
                "Consider using ActionMasker wrapper"
            )

        callback.on_rollout_start()

        while n_steps < n_rollout_steps:

            # -------------------------------------
            # Get action from PPO policy
            # -------------------------------------

            with torch.no_grad():

                obs_tensor = obs_as_tensor(
                    self._last_obs,
                    self.device,
                )

                if use_masking:
                    action_masks = get_action_masks(env)

                actions, values, log_probs = (
                    self.policy(
                        obs_tensor,
                        action_masks=action_masks,
                    )
                )

            actions = actions.cpu().numpy()

            # -------------------------------------
            # Environment step
            # -------------------------------------

            new_obs, rewards, dones, infos = env.step(
                actions
            )

            self.num_timesteps += env.num_envs

            # -------------------------------------
            # Callback
            # -------------------------------------

            callback.update_locals(locals())

            if not callback.on_step():
                return False

            self._update_info_buffer(
                infos,
                dones,
            )

            n_steps += 1

            # -------------------------------------
            # Discrete action shape
            # -------------------------------------

            if isinstance(
                    self.action_space,
                    spaces.Discrete,
            ):
                actions = actions.reshape(-1, 1)

            # =================================================
            # ICM
            # =================================================

            # new_obs can be the RESET observation when done=True.
            #
            # For normal terminal episodes, replace it with
            # terminal_observation so that ICM sees:
            #
            #     s_t -> terminal_state
            #
            # rather than:
            #
            #     s_t -> reset_state
            #
            icm_next_obs = self._get_icm_next_obs(
                new_obs,
                dones,
                infos,
            )

            # Calculate curiosity reward
            intrinsic_rewards = (
                self._calculate_intrinsic_reward(
                    self._last_obs,
                    icm_next_obs,
                    actions.flatten(),
                )
            )

            intrinsic_rewards_np = (
                intrinsic_rewards
                .detach()
                .cpu()
                .numpy()
            )

            # -----------------------------------------
            # Manual-reset handling
            # -----------------------------------------
            #
            # If your environment called self.reset()
            # internally and set:
            #
            #     info["manual_reset"] = True
            #
            # then this transition should NOT receive
            # an ICM curiosity reward.
            #
            for idx, done in enumerate(dones):

                if infos[idx].get(
                        "manual_reset",
                        False,
                ):
                    intrinsic_rewards_np[idx] = 0.0

            # -----------------------------------------
            # Add curiosity reward to PPO reward
            # -----------------------------------------

            # Your environment reward is 0 in your
            # current use case, so this is effectively:
            #
            # reward = curiosity_beta * intrinsic_reward
            #
            rewards = (
                    rewards
                    + self.curiosity_beta
                    * intrinsic_rewards_np
            )

            # -----------------------------------------
            # Save transitions for ICM training
            # -----------------------------------------
            #
            # Do this manually rather than using
            # _store_icm_transitions(), because we want
            # to SKIP manual-reset transitions.

            current_states = self._extract_icm_obs(
                self._last_obs
            )

            next_states = self._extract_icm_obs(
                icm_next_obs
            )

            for idx, done in enumerate(dones):

                # -------------------------------------
                # IMPORTANT:
                # Do not train ICM on manual-reset
                # transitions.
                # -------------------------------------

                if infos[idx].get(
                        "manual_reset",
                        False,
                ):
                    continue

                self.icm_states.append(
                    np.array(
                        current_states[idx],
                        copy=True,
                    )
                )

                self.icm_next_states.append(
                    np.array(
                        next_states[idx],
                        copy=True,
                    )
                )

                self.icm_actions.append(
                    int(actions.flatten()[idx])
                )

            # -----------------------------------------
            # Logging
            # -----------------------------------------
            #
            # Only count actual curiosity rewards.
            # Manual-reset transitions have been set
            # to zero above.

            self.icm_reward_sum += float(
                intrinsic_rewards_np.sum()
            )

            self.icm_reward_count += len(
                intrinsic_rewards_np
            )

            # =================================================
            # Normal SB3 timeout handling
            # =================================================

            for idx, done in enumerate(dones):

                if (
                        done
                        and infos[idx].get(
                    "terminal_observation"
                ) is not None
                        and infos[idx].get(
                    "TimeLimit.truncated",
                    False,
                )
                ):
                    terminal_obs = (
                        self.policy.obs_to_tensor(
                            infos[idx][
                                "terminal_observation"
                            ]
                        )[0]
                    )

                    with torch.no_grad():
                        terminal_value = (
                            self.policy.predict_values(
                                terminal_obs
                            )[0]
                        )

                    rewards[idx] += (
                            self.gamma
                            * terminal_value
                    )

            # -----------------------------------------
            # Store in PPO rollout buffer
            # -----------------------------------------

            rollout_buffer.add(
                self._last_obs,
                actions,
                rewards,
                self._last_episode_starts,
                values,
                log_probs,
                action_masks=action_masks,
            )

            # -----------------------------------------
            # Advance environment state
            # -----------------------------------------

            self._last_obs = new_obs
            self._last_episode_starts = dones

        # ---------------------------------------------
        # Bootstrap final value
        # ---------------------------------------------

        with torch.no_grad():

            values = self.policy.predict_values(
                obs_as_tensor(
                    new_obs,
                    self.device,
                )
            )

        # ---------------------------------------------
        # GAE
        # ---------------------------------------------

        rollout_buffer.compute_returns_and_advantage(
            last_values=values,
            dones=dones,
        )

        callback.on_rollout_end()

        return True

    def _train_icm(self):

        if len(self.icm_states) == 0:
            return

        states = torch.as_tensor(
            np.asarray(self.icm_states),
            dtype=torch.float32,
            device=self.device,
        )

        next_states = torch.as_tensor(
            np.asarray(self.icm_next_states),
            dtype=torch.float32,
            device=self.device,
        )

        actions = torch.as_tensor(
            np.asarray(self.icm_actions),
            dtype=torch.long,
            device=self.device,
        )

        # -----------------------------------------
        # Train ICM
        # -----------------------------------------

        for _ in range(self.curiosity_epochs):
            (
                loss,
                forward_loss,
                inverse_loss,
            ) = self.icm.compute_loss(
                states,
                next_states,
                actions,
            )

            self.icm_optimizer.zero_grad()

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                self.icm.parameters(),
                max_norm=10.0,
            )

            self.icm_optimizer.step()

        # -----------------------------------------
        # Logging
        # -----------------------------------------

        mean_intrinsic_reward = (
                self.icm_reward_sum
                / max(self.icm_reward_count, 1)
        )

        self.logger.record(
            "icm/loss",
            loss.item(),
        )

        self.logger.record(
            "icm/forward_loss",
            forward_loss.item(),
        )

        self.logger.record(
            "icm/inverse_loss",
            inverse_loss.item(),
        )

        self.logger.record(
            "icm/mean_intrinsic_reward",
            mean_intrinsic_reward,
        )

        self.logger.record(
            "icm/num_transitions",
            len(self.icm_states),
        )

    def train(self):

        # -----------------------------------------
        # Normal PPO training
        # -----------------------------------------

        super().train()

        # -----------------------------------------
        # ICM training
        # -----------------------------------------

        self._train_icm()
