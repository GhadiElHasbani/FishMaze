import torch as th
import torch.nn as nn
import torch.nn.functional as F


class ICM(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        feature_dim: int = 128,
        hidden_dim: int = 256,
    ):
        super().__init__()

        self.n_actions = n_actions

        # State -> feature representation
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim),
            nn.ReLU(),
        )

        # (phi(s), action) -> phi(s')
        self.forward_model = nn.Sequential(
            nn.Linear(feature_dim + n_actions, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim),
        )

        # (phi(s), phi(s')) -> action
        self.inverse_model = nn.Sequential(
            nn.Linear(feature_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )

    @th.no_grad()
    def get_intrinsic_reward(
        self,
        obs: th.Tensor,
        next_obs: th.Tensor,
        actions: th.Tensor,
    ) -> th.Tensor:

        phi = self.encoder(obs)
        next_phi = self.encoder(next_obs)

        action_one_hot = F.one_hot(
            actions.long(),
            num_classes=self.n_actions,
        ).float()

        predicted_next_phi = self.forward_model(
            th.cat([phi, action_one_hot], dim=-1)
        )

        # One scalar curiosity reward per environment
        intrinsic_reward = 0.5 * (
            predicted_next_phi - next_phi
        ).pow(2).mean(dim=-1)

        return intrinsic_reward

    def compute_loss(
        self,
        obs: th.Tensor,
        next_obs: th.Tensor,
        actions: th.Tensor,
    ):

        phi = self.encoder(obs)

        # Target representation
        next_phi = self.encoder(next_obs)

        action_one_hot = F.one_hot(
            actions.long(),
            num_classes=self.n_actions,
        ).float()

        # ----------------------------
        # Forward model
        # ----------------------------

        predicted_next_phi = self.forward_model(
            th.cat([phi, action_one_hot], dim=-1)
        )

        forward_loss = 0.5 * (
            predicted_next_phi - next_phi.detach()
        ).pow(2).mean()

        # ----------------------------
        # Inverse model
        # ----------------------------

        predicted_action = self.inverse_model(
            th.cat([phi, next_phi.detach()], dim=-1)
        )

        inverse_loss = F.cross_entropy(
            predicted_action,
            actions.long(),
        )

        # ----------------------------
        # Total ICM loss
        # ----------------------------

        loss = (
            0.8 * forward_loss
            + 0.2 * inverse_loss
        )

        return loss, forward_loss, inverse_loss
