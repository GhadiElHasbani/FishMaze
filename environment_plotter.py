import os.path

import pandas as pd

import matplotlib.pyplot as plt
import matplotlib.gridspec as GridSpec
import matplotlib
from matplotlib.backends.backend_pdf import PdfPages

import numpy as np
from shapely.plotting import plot_line

from network import Network


def set_fontsize(fig,fontsize):
    """
    For each text object of a figure fig, set the font size to fontsize
    """
    def match(artist):
        return artist.__module__ == "matplotlib.text"

    for textobj in fig.findobj(match=match):
        textobj.set_fontsize(fontsize)


class EnvironmentPlotter:

    def __init__(self, network: Network):
        self.network = network
        self.environment = network.env
        self.n_steps_per_rollout = network.n_steps_per_rollout

    def plot_segments(self, ax: plt.Axes):
        if self.environment.unwrapped.segments is not None:
            for segment in self.environment.unwrapped.segments:
                plot_line(segment, ax=ax, color='black', linewidth=2, add_points=False)
        if self.environment.unwrapped.obstacle_segments is not None:
            for segment in self.environment.unwrapped.obstacle_segments:
                plot_line(segment, ax=ax, color='black', linewidth=2, add_points=False)

    def plot_arcs(self, ax: plt.Axes):
        if self.environment.unwrapped.arcs is not None:
            for arc in self.environment.unwrapped.arcs:
                plot_line(arc, ax=ax, color='black', linewidth=2, add_points=False)

    def plot_walls(self, ax: plt.Axes, skip_arcs: bool = False):
        self.plot_segments(ax=ax)
        if not skip_arcs:
            self.plot_arcs(ax=ax)

    def plot_rollout(self, ax: plt.Axes, rollout: int, bound_markers: bool = True, plot_target: bool = True):
        self.plot_walls(ax=ax, skip_arcs=True if self.environment.unwrapped.introduce_pot_at_rollout is not None and rollout < self.environment.unwrapped.introduce_pot_at_rollout else False)

        if plot_target and not self.environment.unwrapped.novelty_reward and not self.environment.unwrapped.curiosity_reward:
            target_patch = self.environment.unwrapped.target_patch.exterior
            ax.scatter(*target_patch.centroid.coords[0], color='red',
                       s=target_patch.centroid.distance(target_patch))

        for position in range(1 + rollout * self.n_steps_per_rollout, (rollout + 1)*self.n_steps_per_rollout):
            if position - 1 > 1 + rollout * self.n_steps_per_rollout and position in self.environment.unwrapped.reset_at_step and self.environment.unwrapped.reset_after_n_consecutive_rewards is not None:
                pass
            else:
                ax.plot(np.array(self.environment.unwrapped.positions)[position-1:position+1][:, 0],
                        np.array(self.environment.unwrapped.positions)[position-1:position+1][:, 1], linewidth=1,
                        color='magenta' if self.environment.unwrapped.reward_present_sequence[position] else "purple")
            if bound_markers:
                if (position == 1 + rollout * self.n_steps_per_rollout or
                        (position - 1 in self.environment.unwrapped.reset_at_step and
                         self.environment.unwrapped.reset_after_n_consecutive_rewards is not None)):
                    ax.scatter(self.environment.unwrapped.positions[position - 1][0],
                               self.environment.unwrapped.positions[position - 1][1], marker="^", color="green")
                elif (position == (rollout + 1) * self.n_steps_per_rollout - 1 or
                      (position + 1 in self.environment.unwrapped.reset_at_step and
                       self.environment.unwrapped.reset_after_n_consecutive_rewards is not None)):
                    ax.scatter(self.environment.unwrapped.positions[position - 1][0],
                               self.environment.unwrapped.positions[position - 1][1], marker="^", color="red")

        ax.set_title(f'Rollout {rollout}')

    def plot_episode_grid(self,
                          plot_target: bool = True,
                          plots_per_page: int = 4**2,
                          save_dir: str = "agent", save: bool = True, save_as_png: bool = False,
                          show: bool = True):
        n_steps = len(self.environment.unwrapped.positions)
        n_rollouts = int(n_steps / self.n_steps_per_rollout)
        n_pages = int(np.ceil(n_rollouts / plots_per_page))

        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        with PdfPages('/'.join([save_dir, "episode_grid.pdf"])) as pdf:
            for page in range(n_pages):
                fig = plt.figure(figsize=(15, 15), dpi=100)
                gs = GridSpec.GridSpec(int(np.sqrt(plots_per_page)), int(np.sqrt(plots_per_page)))
                row_count = 0
                col_count = 0
                for rollout in range(page*plots_per_page, min([(page+1)*plots_per_page, n_rollouts])):
                    ax = fig.add_subplot(gs[row_count, col_count])
                    ax.set_aspect('equal', 'box')
                    self.plot_rollout(ax=ax, rollout=rollout, plot_target=plot_target)

                    col_count += 1
                    if col_count == 1:
                        ax.set_ylabel('y')
                    else:
                        ax.set_yticks([])
                    if row_count == int(np.sqrt(plots_per_page)) - 1:
                        ax.set_xlabel('x')
                    else:
                        ax.set_xticks([])
                    if col_count == int(np.sqrt(plots_per_page)):
                        col_count = 0
                        row_count += 1

                fig.suptitle("$c_{entropy}$ = " + f"{self.network.ent_coef}, learning rate = {self.network.learning_rate}, " + "$N_{rollouts}$" + f" = {self.network.n_rollouts}",
                             fontsize=35)
                #plt.tight_layout()
                if save:
                    if save_as_png:
                        plt.savefig('/'.join([save_dir, f'page_{page + 1}.png']))
                    pdf.savefig()
                if show:
                    plt.show()
                plt.close()

    def plot_tube_metrics(self,
                          fig: plt.Figure = None,
                          ax_total_steps: plt.Axes = None,
                          ax_count_enters: plt.Axes = None,
                          ax_total_rewards: plt.Axes = None,
                          label_by_ent_coef: bool = False,
                          label_by_agent: bool = False,
                          label_by_protocol: bool = False,
                          protocol: str = None,
                          run_count: int = 0,
                          last_run_count: int = 0,
                          save_dir: str = "agent", save: bool = True,
                          show: bool = True, plot_v_lines: bool = False):

        if label_by_ent_coef or label_by_agent or label_by_protocol:
            colors = matplotlib.cm.tab20(range(10))
        else:
            colors = matplotlib.cm.tab20(range(len(self.network.env.unwrapped.arcs)))
        linestyles = ['-', '--', '-.', ':']

        if fig is None:
            fig = plt.figure(figsize=(15, 15), dpi=100)
            gs = GridSpec.GridSpec(3, 1)

            ax_total_steps = fig.add_subplot(gs[0, 0])
            ax_count_enters = fig.add_subplot(gs[1, 0])
            ax_total_rewards = fig.add_subplot(gs[2, 0])

        for arc in range(len(self.network.env.unwrapped.arcs)):

            total_steps = []
            count_enters = []
            total_rewards = []
            for rollout in range(self.network.n_rollouts):
                rollout_filter = np.logical_and((rollout + 1)*self.n_steps_per_rollout > np.array(self.network.env.unwrapped.arc_entered_step[arc]),
                                                np.array(self.network.env.unwrapped.arc_entered_step[arc]) >= rollout * self.n_steps_per_rollout)
                total_steps.append(np.sum(np.array(self.network.env.unwrapped.in_arc_duration[arc])[rollout_filter]))
                count_enters.append(np.sum(rollout_filter))
                total_rewards.append(np.sum(np.array(self.network.env.unwrapped.reward_acheived_while_in_arc[arc])[rollout_filter]))
                if self.network.env.unwrapped.reset_after_n_steps is not None and (rollout + 1) % (self.network.env.unwrapped.reset_after_n_steps / self.network.env.unwrapped.n_steps_per_rollout) == 0:
                    if plot_v_lines:
                        ax_total_steps.axvline(rollout, linestyle='--')
                        ax_count_enters.axvline(rollout, linestyle='--')
                        ax_total_rewards.axvline(rollout, linestyle='--')

            if label_by_ent_coef:
                label = f"EC = {self.network.ent_coef}"
            elif label_by_agent:
                label = f"Agent = {run_count + 1}"
            elif label_by_protocol:
                label = protocol
            else:
                label = f"Arc {arc}"
            ax_total_steps.plot(np.arange(self.network.n_rollouts), total_steps, label=label, linewidth=5,
                                color=colors[arc if not (label_by_ent_coef or label_by_agent or label_by_protocol) else run_count], linestyle=linestyles[arc])
            ax_total_steps.set_ylabel("Total steps in tube")
            ax_count_enters.plot(np.arange(self.network.n_rollouts), count_enters, label=label, linewidth=5,
                                 color=colors[arc if not (label_by_ent_coef or label_by_agent or label_by_protocol) else run_count], linestyle=linestyles[arc])
            ax_count_enters.set_ylabel("Times entered tube")
            ax_total_rewards.plot(np.arange(self.network.n_rollouts), total_rewards, label=label, linewidth=5,
                                  color=colors[arc if not (label_by_ent_coef or label_by_agent or label_by_protocol) else run_count], linestyle=linestyles[arc])
            ax_total_rewards.set_ylabel("Total reward")

        if (len(self.network.env.unwrapped.arcs) > 1 and not (label_by_ent_coef and label_by_agent and label_by_protocol)) or ((label_by_ent_coef or label_by_agent or label_by_protocol) and run_count == last_run_count):
            handles, labels = ax_total_steps.get_legend_handles_labels()
            fig.legend(handles, labels, loc='upper center')

        ax_total_steps.set_xticks([])
        ax_count_enters.set_xticks([])
        ax_total_rewards.set_xticklabels(ax_total_rewards.get_xticklabels(), rotation=45)
        ax_total_rewards.set_xlabel("# Rollout")

        set_fontsize(fig, 20)

        fig.suptitle("$c_{entropy}$ = " + f"{self.network.ent_coef}, learning rate = {self.network.learning_rate}, " + "$N_{rollouts}$" + f" = {self.network.n_rollouts}",
                     fontsize=35)

        if save:
            if not os.path.exists(save_dir):
                os.makedirs(save_dir)
            fig.savefig('/'.join([save_dir, 'tube_metrics.png']))
        if show:
            plt.show()
        if fig is None:
            plt.close(fig)

    def plot_cumulative_tube_metrics(self,
                                     fig: plt.Figure = None,
                                     ax_total_steps: plt.Axes = None,
                                     ax_count_enters: plt.Axes = None,
                                     ax_total_rewards: plt.Axes = None,
                                     label_by_ent_coef: bool = False,
                                     label_by_agent: bool = False,
                                     label_by_protocol: bool = False,
                                     protocol: str = None,
                                     save_dir: str = "agent", save: bool = True,
                                     run_count: int = 0,
                                     last_run_count: int = 0,
                                     show: bool = True,
                                     plot_v_lines: bool = False):
        if label_by_ent_coef or label_by_agent or label_by_protocol:
            colors = matplotlib.cm.tab20(range(10))
        else:
            colors = matplotlib.cm.tab20(range(len(self.network.env.unwrapped.arcs)))
        linestyles = ['-', '--', '-.', ':']

        if self.network.env.unwrapped.reset_after_n_steps is not None:
            reset_every_n_rollouts = int(self.network.env.unwrapped.reset_after_n_steps / self.network.env.unwrapped.n_steps_per_rollout)
        else:
            reset_every_n_rollouts = self.network.n_rollouts

        if fig is None:
            fig = plt.figure(figsize=(15, 15), dpi=100)
            gs = GridSpec.GridSpec(3, 1)

            ax_total_steps = fig.add_subplot(gs[0, 0])
            ax_count_enters = fig.add_subplot(gs[1, 0])
            ax_total_rewards = fig.add_subplot(gs[2, 0])
        for arc in range(len(self.network.env.unwrapped.arcs)):

            total_steps = []
            count_enters = []
            total_rewards = []
            one_rollout_back = False
            count_resets = 0
            for rollout in range(self.network.n_rollouts):
                rollout_filter = np.logical_and((rollout + 1) * self.n_steps_per_rollout > np.array(self.network.env.unwrapped.arc_entered_step[arc]),
                                                np.array(self.network.env.unwrapped.arc_entered_step[arc]) >= rollout * self.n_steps_per_rollout)
                total_steps.append(np.sum(np.array(self.network.env.unwrapped.in_arc_duration[arc])[rollout_filter]))
                count_enters.append(np.sum(rollout_filter))
                total_rewards.append(
                    np.sum(np.array(self.network.env.unwrapped.reward_acheived_while_in_arc[arc])[rollout_filter]))
                if one_rollout_back:
                    total_steps[-1] += total_steps[-2]
                    count_enters[-1] += count_enters[-2]
                    total_rewards[-1] += total_rewards[-2]
                else:
                    one_rollout_back = True
                if (rollout + 1) % reset_every_n_rollouts == 0:
                    if plot_v_lines:
                        ax_total_steps.axvline(rollout, linestyle='--')
                        ax_count_enters.axvline(rollout, linestyle='--')
                        ax_total_rewards.axvline(rollout, linestyle='--')
                    one_rollout_back = False

                    if rollout > 0:
                        if label_by_ent_coef:
                            label = f"EC = {self.network.ent_coef}" if count_resets == 0 else None
                        elif label_by_agent:
                            label = f"Agent = {run_count + 1}" if count_resets == 0 else None
                        elif label_by_protocol:
                            label = protocol if count_resets == 0 else None
                        else:
                            label = f"Arc {arc}" if count_resets == 0 else None
                        ax_total_steps.plot(count_resets + np.arange(-1 if count_resets > 0 else 0, reset_every_n_rollouts), total_steps,
                                            label=label, color=colors[arc if not (label_by_ent_coef or label_by_agent or label_by_protocol) else run_count], linestyle=linestyles[arc],
                                            linewidth=5)
                        ax_count_enters.plot(count_resets + np.arange(-1 if count_resets > 0 else 0, reset_every_n_rollouts), count_enters,
                                             label=label, color=colors[arc if not (label_by_ent_coef or label_by_agent or label_by_protocol) else run_count], linestyle=linestyles[arc],
                                             linewidth=5)
                        ax_total_rewards.plot(count_resets + np.arange(-1 if count_resets > 0 else 0, reset_every_n_rollouts), np.log10(total_rewards) if np.sum(total_rewards) > 0 else np.zeros_like(total_rewards),
                                              label=label, color=colors[arc if not (label_by_ent_coef or label_by_agent or label_by_protocol) else run_count], linestyle=linestyles[arc],
                                              linewidth=5)
                        count_resets += reset_every_n_rollouts
                        total_steps = [0]
                        count_enters = [0]
                        total_rewards = [0]
            ax_total_steps.set_ylabel("Total steps in tube")
            ax_count_enters.set_ylabel("Times entered tube")
            ax_total_rewards.set_ylabel("$log_{10}$(Total reward)")

        if (len(self.network.env.unwrapped.arcs) > 1 and not (label_by_ent_coef and label_by_agent and label_by_protocol)) or ((label_by_ent_coef or label_by_agent or label_by_protocol) and run_count == last_run_count):
            handles, labels = ax_total_steps.get_legend_handles_labels()
            fig.legend(handles, labels)

        ax_total_steps.set_xticks([])
        ax_count_enters.set_xticks([])
        ax_total_rewards.set_xticklabels(ax_total_rewards.get_xticklabels(), rotation=45)
        ax_total_rewards.set_xlabel("# Rollout")

        set_fontsize(fig, 20)

        if label_by_ent_coef:
            fig.suptitle(f"learning rate = {self.network.learning_rate}, " + "$N_{rollouts}$" + f" = {self.network.n_rollouts}",
            fontsize=35)
        else:
            fig.suptitle(
                "$c_{entropy}$ = " + f"{self.network.ent_coef}, learning rate = {self.network.learning_rate}, " + "$N_{rollouts}$" + f" = {self.network.n_rollouts}",
                fontsize=35)

        if save:
            if not os.path.exists(save_dir):
                os.makedirs(save_dir)
            fig.savefig('/'.join([save_dir, 'cumulative_tube_metrics.png']))
        if show:
            plt.show()
        if fig is None:
            plt.close(fig)

    def plot_learning_curve(self, save_dir: str, save: bool = True, show: bool = True):

        progress_df = pd.read_csv(os.path.join(self.network.log_dir, 'progress.csv'))

        fig = plt.figure(figsize=(15, 15), dpi=100)
        ax = fig.add_subplot(111)
        ax.plot(np.arange(len(progress_df)), progress_df.loc[:, 'train/loss'], label='train/loss')
        ax.plot(np.arange(len(progress_df)), progress_df.loc[:, 'train/value_loss'], label='train/value_loss')
        ax.plot(np.arange(len(progress_df)), progress_df.loc[:, 'train/entropy_loss'], label='train/entropy_loss')
        if self.network.env.unwrapped.curiosity_reward:
            ax.plot(np.arange(len(progress_df)), progress_df.loc[:, 'icm/inverse_loss'], label='icm/inverse_loss')
            ax.plot(np.arange(len(progress_df)), progress_df.loc[:, 'icm/forward_loss'], label='icm/forward_loss')
        ax.set_xlabel("# Rollout")
        ax.set_ylabel("Loss")
        ax.set_title("$c_{entropy}$ = " + f"{self.network.ent_coef}, learning rate = {self.network.learning_rate}, " + "$N_{rollouts}$" + f" = {self.network.n_rollouts}")
        ax.legend()
        if save:
            if not os.path.exists(save_dir):
                os.makedirs(save_dir)
            plt.savefig('/'.join([save_dir, f'learning_curve.png']))
        if show:
            plt.show()
        plt.close(fig)

    def plot_reward_over_time(self, save_dir: str, save: bool = True, show: bool = True):

        fig = plt.figure(figsize=(15, 15), dpi=100)
        ax = fig.add_subplot(111)
        if self.network.env.unwrapped.curiosity_reward:
            progress_df = pd.read_csv(os.path.join(self.network.log_dir, 'progress.csv'))
            ax.plot(np.arange(len(progress_df)), progress_df.loc[:, 'icm/mean_intrinsic_reward'])
            ax.set_ylabel("Mean Intrinsic Reward")
        else:
            ax.plot(np.arange(len(self.environment.unwrapped.reward_tracker_rollouts)), self.environment.unwrapped.reward_tracker_rollouts)
            ax.set_ylabel("Reward")
        ax.set_xlabel("# Rollout")
        ax.set_title("$c_{entropy}$ = " + f"{self.network.ent_coef}, learning rate = {self.network.learning_rate}, " + "$N_{rollouts}$" + f" = {self.network.n_rollouts}")
        if save:
            if not os.path.exists(save_dir):
                os.makedirs(save_dir)
            plt.savefig('/'.join([save_dir, f'reward_over_time.png']))
        if show:
            plt.show()
        plt.close(fig)
