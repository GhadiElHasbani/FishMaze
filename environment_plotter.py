import os.path

import pandas as pd

import matplotlib.pyplot as plt
import matplotlib.gridspec as GridSpec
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
        self.n_steps_per_episode = network.n_steps_per_episode

    def plot_segments(self, ax: plt.Axes):
        if self.environment.unwrapped.segments is not None:
            for segment in self.environment.unwrapped.segments:
                plot_line(segment, ax=ax, color='black', linewidth=2, add_points=False)

    def plot_arcs(self, ax: plt.Axes):
        if self.environment.unwrapped.arcs is not None:
            for arc in self.environment.unwrapped.arcs:
                plot_line(arc, ax=ax, color='black', linewidth=2, add_points=False)

    def plot_walls(self, ax: plt.Axes):
        self.plot_segments(ax=ax)
        self.plot_arcs(ax=ax)

    def plot_episode(self, ax: plt.Axes, episode: int, bound_markers: bool = True):
        self.plot_walls(ax=ax)

        target_patch = self.environment.unwrapped.target_patch.exterior
        ax.scatter(*target_patch.centroid.coords[0], color='red',
                   s=target_patch.centroid.distance(target_patch))

        for position in range(1 + episode * self.n_steps_per_episode, (episode + 1)*self.n_steps_per_episode):
            ax.plot(np.array(self.environment.unwrapped.positions)[position-1:position+1][:, 0],
                    np.array(self.environment.unwrapped.positions)[position-1:position+1][:, 1], color='magenta', linewidth=1)
            if bound_markers:
                if position == 1 + episode * self.n_steps_per_episode:
                    ax.scatter(self.environment.unwrapped.positions[position - 1][0],
                               self.environment.unwrapped.positions[position - 1][1], marker="^", color="green")
                elif position == (episode + 1) * self.n_steps_per_episode - 1:
                    ax.scatter(self.environment.unwrapped.positions[position - 1][0],
                               self.environment.unwrapped.positions[position - 1][1], marker="^", color="red")

        ax.set_title(f'Episode {episode}')

    def plot_episode_grid(self,
                          plots_per_page: int = 4**2,
                          save_dir: str = "agent", save: bool = True, save_as_png: bool = False,
                          show: bool = True):

        n_steps = len(self.environment.unwrapped.positions)
        n_episodes = int(n_steps / self.n_steps_per_episode)
        n_pages = int(np.ceil(n_episodes / plots_per_page))

        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        with PdfPages('/'.join([save_dir, "episode_grid.pdf"])) as pdf:
            for page in range(n_pages):
                fig = plt.figure(figsize=(15, 15), dpi=100)
                gs = GridSpec.GridSpec(int(np.sqrt(plots_per_page)), int(np.sqrt(plots_per_page)))
                row_count = 0
                col_count = 0
                for episode in range(page*plots_per_page, min([(page+1)*plots_per_page, n_episodes])):
                    ax = fig.add_subplot(gs[row_count, col_count])
                    ax.set_aspect('equal', 'box')
                    self.plot_episode(ax=ax, episode=episode)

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

                plt.suptitle("$c_{entropy}$ = " + f"{self.network.ent_coef}, learning rate = {self.network.learning_rate}, " + "$N_{episodes}$" + f" = {self.network.n_episodes}",
                             fontsize=35)
                #plt.tight_layout()
                if save:
                    if save_as_png:
                        plt.savefig('/'.join([save_dir, f'page_{page + 1}.png']))
                    pdf.savefig()
                if show:
                    plt.show()
                plt.close()

