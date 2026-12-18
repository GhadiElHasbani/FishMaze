import os
from typing import List

import numpy as np
import pandas as pd
import shapely
from matplotlib import pyplot as plt
import matplotlib.gridspec as GridSpec
from numpy.typing import NDArray

import utils
from environment_plotter import EnvironmentPlotter
from network import Network

from joblib import Parallel, delayed


def run_network(protocol: str = 'continuous',
                n_agents: int = 1, #multiagent so far only supported with 1 parameter combo
                sight_line_length: float = 1000.,
                include_distance_to_wall: bool = False,
                distinguish_wall_from_arc: bool = False,
                distinguish_arc_inside_outside: bool = False,
                distinguish_wall_from_wall: List[int] = None,
                stochastic_reward: bool = False,
                stochastic_reward_each_n_steps: int = 2048*16,
                novelty_reward: bool = False,
                curiosity_reward: bool = False,
                new_tank: bool = False, simple_tank: bool = False,
                introduce_pot_at_rollout: int = None,
                fixed_agent_reset_location: NDArray[float] = None,
                reset_training_each_n_rollouts: int = 16,
                reset_after_n_consecutive_rewards: int = 5,
                reset_after_max_n_steps_since_last_reset: int = None,
                reset_testing_each_n_rollouts: int = 4,
                ent_coefs: List[float] = [0., 0.01, 0.02, 0.03, 0.05, 0.07], learning_rates: List[float] = [3e-4],
                n_steps_per_rollout: int = 2048, n_rollouts_test: int = 16*2, n_rollouts_train: int = 16*65,
                plot_trajectories: bool = True,
                plot_metrics: bool = True,
                plot_training_trajectories: bool = True,
                plot_testing_trajectories: bool = True,
                plot_trajectories_for_first_agent_only: bool = False,
                test_pots: bool = True, test_2_tubes: bool = True, train: bool = True, test_reg: bool = True,
                two_pot_test: bool = False,
                parallelize_agents: bool = False,
                save_trajectories: bool = True):

    obstacles = ([[200., 100.],  [250., 60.]],
                 [[225., 80.],  [265., 130.]])
    new_tank_arcs = (((0., 360.), (100., 100.), 40.),
                     ((60., 360), (50., 200.), 20.),
                     ((60., 360.), (350., 70.), 30.),
                     ((0., 360.), (200., 200.), 50.))
    simple_tank_arcs = (((0., 360.), (100., 100.), 40.),)
    old_tank_arcs = (((60., 360.), (100., 100.), 40.),)
    if n_agents > 1:
        multiagent = True
    else:
        multiagent = False

    for learning_rate in learning_rates:

        fig_tr = plt.figure(figsize=(15, 15), dpi=100)
        gs_tr = GridSpec.GridSpec(3, 1)

        ax_total_steps_tr = fig_tr.add_subplot(gs_tr[0, 0])
        ax_count_enters_tr = fig_tr.add_subplot(gs_tr[1, 0])
        ax_total_rewards_tr = fig_tr.add_subplot(gs_tr[2, 0])

        fig_te = plt.figure(figsize=(15, 15), dpi=100)
        gs_te = GridSpec.GridSpec(3, 1)

        ax_total_steps_te = fig_te.add_subplot(gs_te[0, 0])
        ax_count_enters_te = fig_te.add_subplot(gs_te[1, 0])
        ax_total_rewards_te = fig_te.add_subplot(gs_te[2, 0])

        fig_te2 = plt.figure(figsize=(15, 15), dpi=100)
        gs_te2 = GridSpec.GridSpec(3, 1)

        ax_total_steps_te2 = fig_te2.add_subplot(gs_te2[0, 0])
        ax_count_enters_te2 = fig_te2.add_subplot(gs_te2[1, 0])
        ax_total_rewards_te2 = fig_te2.add_subplot(gs_te2[2, 0])

        count = 0
        last_count = len(learning_rates) * len(ent_coefs) - 1

        protocol_name = protocol
        if stochastic_reward:
            protocol_name += "_stochastic_reward"
        if novelty_reward:
            protocol_name += "_novelty_reward"
        if curiosity_reward:
            protocol_name += "_curiosity_reward"
        if simple_tank:
            protocol_name += "_simple_tank"
        if introduce_pot_at_rollout is not None:
            protocol_name += "_introduce_pot"
        if fixed_agent_reset_location is not None:
            protocol_name += "_fixed_reset"
        if include_distance_to_wall:
            protocol_name += "_dtw"
        if sight_line_length < 1000.:
            protocol_name += "_ray_limited"
        if distinguish_wall_from_wall is not None or distinguish_wall_from_arc or distinguish_arc_inside_outside:
            protocol_name += f"_{(len(np.unique(distinguish_wall_from_wall)) if distinguish_wall_from_wall is not None else 1) + (2 if distinguish_wall_from_arc else 1) + (1 if distinguish_arc_inside_outside else 0) - (1 if novelty_reward or curiosity_reward else 0)}c"
        if multiagent:
            protocol_name += "_multiagent"
        if parallelize_agents:
            protocol_name += "_parallel"

        for ent_coef in ent_coefs:
            config = {
                'protocol': protocol,
                'protocol_name': protocol_name,
                'n_agents': n_agents,

                'learning_rate': learning_rate,
                'ent_coef': ent_coef,

                'sight_line_length': sight_line_length,
                'include_distance_to_wall': include_distance_to_wall,
                'distinguish_wall_from_arc': distinguish_wall_from_arc,
                'distinguish_arc_inside_outside': distinguish_arc_inside_outside,
                'distinguish_wall_from_wall': distinguish_wall_from_wall,

                'stochastic_reward': stochastic_reward,
                'stochastic_reward_each_n_steps': stochastic_reward_each_n_steps,
                'novelty_reward': novelty_reward,
                'curiosity_reward': curiosity_reward,

                'new_tank': new_tank,
                'simple_tank': simple_tank,
                'introduce_pot_at_rollout': introduce_pot_at_rollout,
                'fixed_agent_reset_location': fixed_agent_reset_location,

                'reset_training_each_n_rollouts': reset_training_each_n_rollouts,
                'reset_after_n_consecutive_rewards': reset_after_n_consecutive_rewards,
                'reset_after_max_n_steps_since_last_reset': reset_after_max_n_steps_since_last_reset,
                'reset_testing_each_n_rollouts': reset_testing_each_n_rollouts,

                'n_steps_per_rollout': n_steps_per_rollout,
                'n_rollouts_train': n_rollouts_train,
                'n_rollouts_test': n_rollouts_test,

                'plot_trajectories': plot_trajectories,
                'plot_metrics': plot_metrics,
                'plot_training_trajectories': plot_training_trajectories,
                'plot_testing_trajectories': plot_testing_trajectories,
                'plot_trajectories_for_first_agent_only': plot_trajectories_for_first_agent_only,

                'test_pots': test_pots,
                'test_2_tubes': test_2_tubes,
                'train': train,
                'test_reg': test_reg,
                'two_pot_test': two_pot_test,

                'obstacles': obstacles,
                'new_tank_arcs': new_tank_arcs,
                'simple_tank_arcs': simple_tank_arcs,
                'old_tank_arcs': old_tank_arcs,

                'save_trajectories': save_trajectories
            }
            if parallelize_agents:

                # ------------------------------------------------------------
                # Parallel mode
                #
                # Turn OFF ALL plotting.
                # Numerical calculations and CSV output remain enabled.
                # ------------------------------------------------------------

                parallel_config = config.copy()

                parallel_config['plot_trajectories'] = False
                parallel_config['plot_metrics'] = False
                parallel_config['plot_training_trajectories'] = False
                parallel_config['plot_testing_trajectories'] = False

                Parallel(n_jobs=min(n_agents, max(1, os.cpu_count() - 2)))(
                    delayed(run_single_agent)(
                        agent=agent,
                        config=parallel_config,
                        count=0,
                        last_count=0,
                        plot_objects=None
                    )
                    for agent in range(n_agents)
                )

            else:

                # ------------------------------------------------------------
                # Sequential mode
                #
                # This is where all your original matplotlib machinery lives.
                # ------------------------------------------------------------

                fig_tr = plt.figure(figsize=(15, 15), dpi=100)
                gs_tr = GridSpec.GridSpec(3, 1)

                ax_total_steps_tr = fig_tr.add_subplot(gs_tr[0, 0])
                ax_count_enters_tr = fig_tr.add_subplot(gs_tr[1, 0])
                ax_total_rewards_tr = fig_tr.add_subplot(gs_tr[2, 0])

                fig_te = plt.figure(figsize=(15, 15), dpi=100)
                gs_te = GridSpec.GridSpec(3, 1)

                ax_total_steps_te = fig_te.add_subplot(gs_te[0, 0])
                ax_count_enters_te = fig_te.add_subplot(gs_te[1, 0])
                ax_total_rewards_te = fig_te.add_subplot(gs_te[2, 0])

                fig_te2 = plt.figure(figsize=(15, 15), dpi=100)
                gs_te2 = GridSpec.GridSpec(3, 1)

                ax_total_steps_te2 = fig_te2.add_subplot(gs_te2[0, 0])
                ax_count_enters_te2 = fig_te2.add_subplot(gs_te2[1, 0])
                ax_total_rewards_te2 = fig_te2.add_subplot(gs_te2[2, 0])

                # ------------------------------------------------------------
                # Agent-specific shared figures
                # Only needed for multiagent sequential mode.
                # ------------------------------------------------------------

                plot_objects = {
                    'fig_tr': fig_tr,
                    'ax_total_steps_tr': ax_total_steps_tr,
                    'ax_count_enters_tr': ax_count_enters_tr,
                    'ax_total_rewards_tr': ax_total_rewards_tr,

                    'fig_te': fig_te,
                    'ax_total_steps_te': ax_total_steps_te,
                    'ax_count_enters_te': ax_count_enters_te,
                    'ax_total_rewards_te': ax_total_rewards_te,

                    'fig_te2': fig_te2,
                    'ax_total_steps_te2': ax_total_steps_te2,
                    'ax_count_enters_te2': ax_count_enters_te2,
                    'ax_total_rewards_te2': ax_total_rewards_te2,
                }

                if multiagent:
                    fig_tr_agents = plt.figure(figsize=(15, 15), dpi=100)
                    gs_tr_agents = GridSpec.GridSpec(3, 1)

                    ax_total_steps_tr_agents = fig_tr_agents.add_subplot(
                        gs_tr_agents[0, 0]
                    )
                    ax_count_enters_tr_agents = fig_tr_agents.add_subplot(
                        gs_tr_agents[1, 0]
                    )
                    ax_total_rewards_tr_agents = fig_tr_agents.add_subplot(
                        gs_tr_agents[2, 0]
                    )

                    fig_te_agents = plt.figure(figsize=(15, 15), dpi=100)
                    gs_te_agents = GridSpec.GridSpec(3, 1)

                    ax_total_steps_te_agents = fig_te_agents.add_subplot(
                        gs_te_agents[0, 0]
                    )
                    ax_count_enters_te_agents = fig_te_agents.add_subplot(
                        gs_te_agents[1, 0]
                    )
                    ax_total_rewards_te_agents = fig_te_agents.add_subplot(
                        gs_te_agents[2, 0]
                    )

                    fig_te2_agents = plt.figure(figsize=(15, 15), dpi=100)
                    gs_te2_agents = GridSpec.GridSpec(3, 1)

                    ax_total_steps_te2_agents = fig_te2_agents.add_subplot(
                        gs_te2_agents[0, 0]
                    )
                    ax_count_enters_te2_agents = fig_te2_agents.add_subplot(
                        gs_te2_agents[1, 0]
                    )
                    ax_total_rewards_te2_agents = fig_te2_agents.add_subplot(
                        gs_te2_agents[2, 0]
                    )

                    fig_tr_agents_cum = plt.figure(figsize=(15, 15), dpi=100)
                    gs_tr_agents_cum = GridSpec.GridSpec(3, 1)

                    ax_total_steps_tr_agents_cum = fig_tr_agents_cum.add_subplot(
                        gs_tr_agents_cum[0, 0]
                    )
                    ax_count_enters_tr_agents_cum = fig_tr_agents_cum.add_subplot(
                        gs_tr_agents_cum[1, 0]
                    )
                    ax_total_rewards_tr_agents_cum = fig_tr_agents_cum.add_subplot(
                        gs_tr_agents_cum[2, 0]
                    )

                    fig_te_agents_cum = plt.figure(figsize=(15, 15), dpi=100)
                    gs_te_agents_cum = GridSpec.GridSpec(3, 1)

                    ax_total_steps_te_agents_cum = fig_te_agents_cum.add_subplot(
                        gs_te_agents_cum[0, 0]
                    )
                    ax_count_enters_te_agents_cum = fig_te_agents_cum.add_subplot(
                        gs_te_agents_cum[1, 0]
                    )
                    ax_total_rewards_te_agents_cum = fig_te_agents_cum.add_subplot(
                        gs_te_agents_cum[2, 0]
                    )

                    fig_te2_agents_cum = plt.figure(figsize=(15, 15), dpi=100)
                    gs_te2_agents_cum = GridSpec.GridSpec(3, 1)

                    ax_total_steps_te2_agents_cum = fig_te2_agents_cum.add_subplot(
                        gs_te2_agents_cum[0, 0]
                    )
                    ax_count_enters_te2_agents_cum = fig_te2_agents_cum.add_subplot(
                        gs_te2_agents_cum[1, 0]
                    )
                    ax_total_rewards_te2_agents_cum = fig_te2_agents_cum.add_subplot(
                        gs_te2_agents_cum[2, 0]
                    )

                    plot_objects.update({
                        'fig_tr_agents': fig_tr_agents,
                        'ax_total_steps_tr_agents': ax_total_steps_tr_agents,
                        'ax_count_enters_tr_agents': ax_count_enters_tr_agents,
                        'ax_total_rewards_tr_agents': ax_total_rewards_tr_agents,

                        'fig_te_agents': fig_te_agents,
                        'ax_total_steps_te_agents': ax_total_steps_te_agents,
                        'ax_count_enters_te_agents': ax_count_enters_te_agents,
                        'ax_total_rewards_te_agents': ax_total_rewards_te_agents,

                        'fig_te2_agents': fig_te2_agents,
                        'ax_total_steps_te2_agents': ax_total_steps_te2_agents,
                        'ax_count_enters_te2_agents': ax_count_enters_te2_agents,
                        'ax_total_rewards_te2_agents': ax_total_rewards_te2_agents,

                        'fig_tr_agents_cum': fig_tr_agents_cum,
                        'ax_total_steps_tr_agents_cum': ax_total_steps_tr_agents_cum,
                        'ax_count_enters_tr_agents_cum': ax_count_enters_tr_agents_cum,
                        'ax_total_rewards_tr_agents_cum': ax_total_rewards_tr_agents_cum,

                        'fig_te_agents_cum': fig_te_agents_cum,
                        'ax_total_steps_te_agents_cum': ax_total_steps_te_agents_cum,
                        'ax_count_enters_te_agents_cum': ax_count_enters_te_agents_cum,
                        'ax_total_rewards_te_agents_cum': ax_total_rewards_te_agents_cum,

                        'fig_te2_agents_cum': fig_te2_agents_cum,
                        'ax_total_steps_te2_agents_cum': ax_total_steps_te2_agents_cum,
                        'ax_count_enters_te2_agents_cum': ax_count_enters_te2_agents_cum,
                        'ax_total_rewards_te2_agents_cum': ax_total_rewards_te2_agents_cum,
                    })

                # ------------------------------------------------------------
                # Original sequential loop
                # ------------------------------------------------------------

                for agent in range(n_agents):
                    run_single_agent(
                        agent=agent,
                        config=config,
                        count=count,
                        last_count=last_count,
                        plot_objects=plot_objects
                    )

                    count += 1


def run_single_agent(agent: int,
                     config: dict,
                     count: int = 0,
                     last_count: int = 0,
                     plot_objects: dict = None,
                     window_size: int = 100,
                     window_overlap: float = 0.

):

    # Unpack configuration
    protocol = config['protocol']
    protocol_name = config['protocol_name']
    n_agents = config['n_agents']

    learning_rate = config['learning_rate']
    ent_coef = config['ent_coef']

    sight_line_length = config['sight_line_length']
    include_distance_to_wall = config['include_distance_to_wall']
    distinguish_wall_from_arc = config['distinguish_wall_from_arc']
    distinguish_arc_inside_outside = config['distinguish_arc_inside_outside']
    distinguish_wall_from_wall = config['distinguish_wall_from_wall']

    stochastic_reward = config['stochastic_reward']
    stochastic_reward_each_n_steps = config['stochastic_reward_each_n_steps']
    novelty_reward = config['novelty_reward']
    curiosity_reward = config['curiosity_reward']

    new_tank = config['new_tank']
    simple_tank = config['simple_tank']
    introduce_pot_at_rollout = config['introduce_pot_at_rollout']
    fixed_agent_reset_location = config['fixed_agent_reset_location']

    reset_training_each_n_rollouts = config['reset_training_each_n_rollouts']
    reset_after_n_consecutive_rewards = config['reset_after_n_consecutive_rewards']
    reset_after_max_n_steps_since_last_reset = config['reset_after_max_n_steps_since_last_reset']
    reset_testing_each_n_rollouts = config['reset_testing_each_n_rollouts']

    n_steps_per_rollout = config['n_steps_per_rollout']
    n_rollouts_train = config['n_rollouts_train']
    n_rollouts_test = config['n_rollouts_test']

    plot_trajectories = config['plot_trajectories']
    plot_metrics = config['plot_metrics']
    plot_training_trajectories = config['plot_training_trajectories']
    plot_testing_trajectories = config['plot_testing_trajectories']
    plot_trajectories_for_first_agent_only = config['plot_trajectories_for_first_agent_only']

    test_pots = config['test_pots']
    test_2_tubes = config['test_2_tubes']
    train = config['train']
    test_reg = config['test_reg']
    two_pot_test = config['two_pot_test']

    obstacles = config['obstacles']
    new_tank_arcs = config['new_tank_arcs']
    simple_tank_arcs = config['simple_tank_arcs']
    old_tank_arcs = config['old_tank_arcs']

    save_trajectories = config['save_trajectories']

    multiagent = n_agents > 1

    # ------------------------------------------------------------
    # Plotting objects
    #
    # In parallel mode plot_objects is None.
    # In sequential mode it contains the original matplotlib
    # figures/axes.
    # ------------------------------------------------------------

    if plot_objects is None:
        plot_objects = {}

    # ------------------------------------------------------------
    # Directories
    # ------------------------------------------------------------

    if multiagent:
        save_model_to = (
            f'models/{protocol_name}/'
            f'agent_{learning_rate}_{n_rollouts_train}_{ent_coef}/'
            f'agent_{agent + 1}'
        )

        logs_main = (
            f'logs/{protocol_name}/'
            f'agent_{learning_rate}_{n_rollouts_train}_{ent_coef}/'
            f'agent_{agent + 1}'
        )

        results_dir = (
            f'agents/{protocol_name}/'
            f'agent_{learning_rate}_{n_rollouts_train}_{ent_coef}/'
            f'agent_{agent + 1}'
        )

    else:
        save_model_to = (
            f'models/{protocol_name}/'
            f'agent_{learning_rate}_{n_rollouts_train}_{ent_coef}'
        )

        logs_main = (
            f'logs/{protocol_name}/'
            f'agent_{learning_rate}_{n_rollouts_train}_{ent_coef}'
        )

        results_dir = (
            f'agents/{protocol_name}/'
            f'agent_{learning_rate}_{n_rollouts_train}_{ent_coef}'
        )

    # =================================================================
    # TRAIN
    # =================================================================

    if train:

        net = Network(
            n_steps_per_rollout=n_steps_per_rollout,
            n_rollouts=n_rollouts_train,
            learning_rate=learning_rate,
            ent_coef=ent_coef,
            sight_line_length=sight_line_length,
            log_dir=f'{logs_main}/train/',
            fixed_agent_reset_location=fixed_agent_reset_location,
            include_distance_to_wall=include_distance_to_wall,
            introduce_pot_at_rollout=introduce_pot_at_rollout,
            distinguish_wall_from_arc=distinguish_wall_from_arc,
            distinguish_arc_inside_outside=distinguish_arc_inside_outside,
            distinguish_wall_from_wall=distinguish_wall_from_wall,
            reset_after_n_steps=(
                n_steps_per_rollout * reset_training_each_n_rollouts
                if protocol == "days"
                else None
            ),
            reset_after_n_consecutive_rewards=(
                reset_after_n_consecutive_rewards
                if protocol == "consecutive_reward"
                else None
            ),
            reset_after_max_n_steps_since_last_reset=(
                reset_after_max_n_steps_since_last_reset
                if stochastic_reward
                else None
            ),
            stochastic_reward=stochastic_reward,
            stochastic_reward_each_n_steps=stochastic_reward_each_n_steps,
            novelty_reward=novelty_reward,
            curiosity_reward=curiosity_reward,
            arcs=(
                new_tank_arcs
                if new_tank
                else simple_tank_arcs
                if simple_tank
                else old_tank_arcs
                if introduce_pot_at_rollout is None
                else None
            ),
            obstacles=obstacles if new_tank else None,
            render=False
        )

        net.train(save_model_to=save_model_to)

        if save_trajectories:
            training_results_dir = f'{results_dir}/train'
            if not os.path.exists(training_results_dir):
                os.makedirs(training_results_dir)
            trajectory_df = pd.DataFrame(data=net.env.positions, columns=['X', 'Y'])
            trajectory_df.to_csv(f'{training_results_dir}/trajectory.csv', index=False)

        # -------------------------------------------------------------
        # Individual training plots
        #
        # In parallel mode plot_trajectories and plot_metrics are False,
        # and all plotting is skipped.
        # -------------------------------------------------------------

        if plot_trajectories and plot_training_trajectories:

            environment_plotter = EnvironmentPlotter(net)

            training_results_dir = f'{results_dir}/train'

            if multiagent and agent > 0 and plot_trajectories_for_first_agent_only:
                pass
            else:
                environment_plotter.plot_episode_grid(
                    save_dir=training_results_dir,
                    show=False
                )

        if net.env.unwrapped.arcs is not None:

            if plot_trajectories or plot_metrics:

                environment_plotter = EnvironmentPlotter(net)
                training_results_dir = f'{results_dir}/train'

                environment_plotter.plot_tube_metrics(
                    save_dir=training_results_dir,
                    show=False
                )

                environment_plotter.plot_cumulative_tube_metrics(
                    save_dir=training_results_dir,
                    show=False
                )

                environment_plotter.plot_learning_curve(
                    save_dir=training_results_dir,
                    show=False
                )

                environment_plotter.plot_reward_over_time(
                    save_dir=training_results_dir,
                    show=False
                )

        else:

            if plot_trajectories or plot_metrics:

                environment_plotter = EnvironmentPlotter(net)
                training_results_dir = f'{results_dir}/train'

                environment_plotter.plot_learning_curve(
                    save_dir=training_results_dir,
                    show=False
                )

                environment_plotter.plot_reward_over_time(
                    save_dir=training_results_dir,
                    show=False
                )

        # -------------------------------------------------------------
        # Shared plot_metrics machinery
        #
        # It only executes when plot_metrics=True.
        # -------------------------------------------------------------

        if net.env.unwrapped.arcs is not None:

            if plot_metrics:

                if not multiagent:

                    environment_plotter.plot_cumulative_tube_metrics(
                        label_by_ent_coef=True,
                        run_count=count,
                        last_run_count=last_count,
                        fig=plot_objects['fig_tr'],
                        ax_total_steps=plot_objects['ax_total_steps_tr'],
                        ax_count_enters=plot_objects['ax_count_enters_tr'],
                        ax_total_rewards=plot_objects['ax_total_rewards_tr'],
                        save=False if count != last_count else True,
                        save_dir=f'agents/{protocol_name}/train',
                        show=False
                    )

                else:

                    environment_plotter.plot_tube_metrics(
                        label_by_agent=True,
                        run_count=agent,
                        last_run_count=n_agents - 1,
                        fig=plot_objects['fig_tr_agents'],
                        ax_total_steps=plot_objects['ax_total_steps_tr_agents'],
                        ax_count_enters=plot_objects['ax_count_enters_tr_agents'],
                        ax_total_rewards=plot_objects['ax_total_rewards_tr_agents'],
                        save=False if agent != (n_agents - 1) else True,
                        save_dir=(
                            f'agents/{protocol_name}/'
                            f'agent_{learning_rate}_{n_rollouts_train}_{ent_coef}/train'
                        ),
                        show=False
                    )

                    environment_plotter.plot_cumulative_tube_metrics(
                        label_by_agent=True,
                        run_count=agent,
                        last_run_count=n_agents - 1,
                        fig=plot_objects['fig_tr_agents_cum'],
                        ax_total_steps=plot_objects['ax_total_steps_tr_agents_cum'],
                        ax_count_enters=plot_objects['ax_count_enters_tr_agents_cum'],
                        ax_total_rewards=plot_objects['ax_total_rewards_tr_agents_cum'],
                        save=False if agent != (n_agents - 1) else True,
                        save_dir=(
                            f'agents/{protocol_name}/'
                            f'agent_{learning_rate}_{n_rollouts_train}_{ent_coef}/train'
                        ),
                        show=False
                    )

    # =================================================================
    # TEST REGULAR
    # =================================================================

    if test_reg:

        test_net = Network(
            n_steps_per_rollout=n_steps_per_rollout,
            n_rollouts=n_rollouts_test,
            learning_rate=learning_rate,
            ent_coef=ent_coef,
            reset_after_n_steps=(
                n_steps_per_rollout * reset_testing_each_n_rollouts
            ),
            reset_after_max_n_steps_since_last_reset=(
                reset_after_max_n_steps_since_last_reset
                if stochastic_reward
                else None
            ),
            stochastic_reward=stochastic_reward,
            include_distance_to_wall=include_distance_to_wall,
            distinguish_wall_from_arc=distinguish_wall_from_arc,
            distinguish_arc_inside_outside=distinguish_arc_inside_outside,
            distinguish_wall_from_wall=distinguish_wall_from_wall,
            sight_line_length=sight_line_length,
            novelty_reward=novelty_reward,
            curiosity_reward=curiosity_reward,
            arcs=new_tank_arcs if new_tank else old_tank_arcs,
            obstacles=obstacles if new_tank else None,
            render=False,
            testing=True
        )

        test_net.test(
            save_model_to,
            deterministic=False
        )

        testing_results_dir = f'{results_dir}/test'

        # -------------------------------------------------------------
        # Testing plots
        # -------------------------------------------------------------

        if plot_trajectories and plot_testing_trajectories:

            environment_plotter_test = EnvironmentPlotter(test_net)

            if multiagent and agent > 0 and plot_trajectories_for_first_agent_only:
                pass
            else:
                environment_plotter_test.plot_episode_grid(
                    save_dir=testing_results_dir,
                    show=False
                )

        if plot_metrics:

            environment_plotter_test = EnvironmentPlotter(test_net)

            environment_plotter_test.plot_tube_metrics(
                save_dir=testing_results_dir,
                show=False
            )

            environment_plotter_test.plot_cumulative_tube_metrics(
                save_dir=testing_results_dir,
                show=False
            )

            if not multiagent:

                environment_plotter_test.plot_cumulative_tube_metrics(
                    label_by_ent_coef=True,
                    run_count=count,
                    last_run_count=last_count,
                    fig=plot_objects['fig_te'],
                    ax_total_steps=plot_objects['ax_total_steps_te'],
                    ax_count_enters=plot_objects['ax_count_enters_te'],
                    ax_total_rewards=plot_objects['ax_total_rewards_te'],
                    save=False if count != last_count else True,
                    save_dir=f'agents/{protocol_name}/test',
                    show=False
                )

            else:

                environment_plotter_test.plot_tube_metrics(
                    label_by_agent=True,
                    run_count=agent,
                    last_run_count=n_agents - 1,
                    fig=plot_objects['fig_te_agents'],
                    ax_total_steps=plot_objects['ax_total_steps_te_agents'],
                    ax_count_enters=plot_objects['ax_count_enters_te_agents'],
                    ax_total_rewards=plot_objects['ax_total_rewards_te_agents'],
                    save=False if agent != (n_agents - 1) else True,
                    save_dir=(
                        f'agents/{protocol_name}/'
                        f'agent_{learning_rate}_{n_rollouts_train}_{ent_coef}/test'
                    ),
                    show=False
                )

                environment_plotter_test.plot_cumulative_tube_metrics(
                    label_by_agent=True,
                    run_count=agent,
                    last_run_count=n_agents - 1,
                    fig=plot_objects['fig_te_agents_cum'],
                    ax_total_steps=plot_objects['ax_total_steps_te_agents_cum'],
                    ax_count_enters=plot_objects['ax_count_enters_te_agents_cum'],
                    ax_total_rewards=plot_objects['ax_total_rewards_te_agents_cum'],
                    save=False if agent != (n_agents - 1) else True,
                    save_dir=(
                        f'agents/{protocol_name}/'
                        f'agent_{learning_rate}_{n_rollouts_train}_{ent_coef}/test'
                    ),
                    show=False
                )

    # =================================================================
    # TEST 2 TUBES
    # =================================================================

    if test_2_tubes:

        test_net_2_tubes = Network(
            n_steps_per_rollout=n_steps_per_rollout,
            n_rollouts=n_rollouts_test,
            learning_rate=learning_rate,
            ent_coef=ent_coef,
            reset_after_n_steps=(
                n_steps_per_rollout * reset_testing_each_n_rollouts
            ),
            arcs=(
                ((60., 360.), (100., 100.), 40.),
                ((0., 300.), (100., 100.), 60.)
            ),
            include_distance_to_wall=include_distance_to_wall,
            distinguish_wall_from_arc=distinguish_wall_from_arc,
            distinguish_arc_inside_outside=distinguish_arc_inside_outside,
            distinguish_wall_from_wall=distinguish_wall_from_wall,
            sight_line_length=sight_line_length,
            reset_after_max_n_steps_since_last_reset=(
                reset_after_max_n_steps_since_last_reset
                if stochastic_reward
                else None
            ),
            stochastic_reward=stochastic_reward,
            novelty_reward=novelty_reward,
            curiosity_reward=curiosity_reward,
            render=False,
            testing=True
        )

        test_net_2_tubes.test(
            save_model_to,
            deterministic=False
        )

        testing_results_dir_2_tubes = f'{results_dir}/test_2_tubes'

        if plot_trajectories and plot_testing_trajectories:

            environment_plotter_test_2_tubes = (
                EnvironmentPlotter(test_net_2_tubes)
            )

            if multiagent and agent > 0 and plot_trajectories_for_first_agent_only:
                pass
            else:
                environment_plotter_test_2_tubes.plot_episode_grid(
                    save_dir=testing_results_dir_2_tubes,
                    show=False
                )

        if plot_metrics:

            environment_plotter_test_2_tubes = (
                EnvironmentPlotter(test_net_2_tubes)
            )

            environment_plotter_test_2_tubes.plot_tube_metrics(
                save_dir=testing_results_dir_2_tubes,
                show=False
            )

            environment_plotter_test_2_tubes.plot_cumulative_tube_metrics(
                save_dir=testing_results_dir_2_tubes,
                show=False
            )

            if not multiagent:

                environment_plotter_test_2_tubes.plot_cumulative_tube_metrics(
                    label_by_ent_coef=True,
                    run_count=count,
                    last_run_count=last_count,
                    fig=plot_objects['fig_te2'],
                    ax_total_steps=plot_objects['ax_total_steps_te2'],
                    ax_count_enters=plot_objects['ax_count_enters_te2'],
                    ax_total_rewards=plot_objects['ax_total_rewards_te2'],
                    save=False if count != last_count else True,
                    save_dir=f'agents/{protocol_name}/test_2_tubes',
                    show=False
                )

            else:

                environment_plotter_test_2_tubes.plot_tube_metrics(
                    label_by_agent=True,
                    run_count=agent,
                    last_run_count=n_agents - 1,
                    fig=plot_objects['fig_te2_agents'],
                    ax_total_steps=plot_objects['ax_total_steps_te2_agents'],
                    ax_count_enters=plot_objects['ax_count_enters_te2_agents'],
                    ax_total_rewards=plot_objects['ax_total_rewards_te2_agents'],
                    save=False if agent != (n_agents - 1) else True,
                    save_dir=(
                        f'agents/{protocol_name}/'
                        f'agent_{learning_rate}_{n_rollouts_train}_{ent_coef}/'
                        f'test_2_tubes'
                    ),
                    show=False
                )

                environment_plotter_test_2_tubes.plot_cumulative_tube_metrics(
                    label_by_agent=True,
                    run_count=agent,
                    last_run_count=n_agents - 1,
                    fig=plot_objects['fig_te2_agents_cum'],
                    ax_total_steps=plot_objects['ax_total_steps_te2_agents_cum'],
                    ax_count_enters=plot_objects['ax_count_enters_te2_agents_cum'],
                    ax_total_rewards=plot_objects['ax_total_rewards_te2_agents_cum'],
                    save=False if agent != (n_agents - 1) else True,
                    save_dir=(
                        f'agents/{protocol_name}/'
                        f'agent_{learning_rate}_{n_rollouts_train}_{ent_coef}/'
                        f'test_2_tubes'
                    ),
                    show=False
                )

    # =================================================================
    # TEST POTS
    # =================================================================

    if test_pots:

        test_net_pots = Network(
            n_steps_per_rollout=n_steps_per_rollout,
            n_rollouts=n_rollouts_test,
            learning_rate=learning_rate,
            ent_coef=ent_coef,
            reset_after_n_steps=(
                n_steps_per_rollout * reset_testing_each_n_rollouts
            ),
            arcs=(
                (
                    ((0., 360.), (100., 100.), 40.),
                    ((0., 360), (50., 200.), 20.),
                    ((0., 360.), (300., 50.), 30.),
                    ((0., 360.), (200., 200.), 50.)
                )
                if not two_pot_test
                else (
                    ((0., 360.), (200., 200.), 50.),
                    ((0., 360), (50., 200.), 20.)
                )
            ),
            include_distance_to_wall=include_distance_to_wall,
            distinguish_wall_from_arc=distinguish_wall_from_arc,
            distinguish_arc_inside_outside=distinguish_arc_inside_outside,
            distinguish_wall_from_wall=distinguish_wall_from_wall,
            novelty_reward=novelty_reward,
            curiosity_reward=curiosity_reward,
            sight_line_length=sight_line_length,
            render=False,
            testing=True,
            log_dir=f'{logs_main}/test_pots/'
        )

        test_net_pots.test(
            save_model_to,
            deterministic=False
        )

        if save_trajectories:
            test_results_dir = f'{results_dir}/test_pots/'
            if not os.path.exists(test_results_dir):
                os.makedirs(test_results_dir)
            trajectory_df = pd.DataFrame(data=test_net_pots.env.positions, columns=['X', 'Y'])
            trajectory_df.to_csv(f'{test_results_dir}/trajectory.csv', index=False)

        n = n_steps_per_rollout * reset_testing_each_n_rollouts

        angular_speed_means = utils.summarize_every_n(
            test_net_pots.env.unwrapped.angular_speeds[1:],
            n=n,
            func=np.nanmean
        )

        angular_speed_stds = utils.summarize_every_n(
            test_net_pots.env.unwrapped.angular_speeds[1:],
            n=n,
            func=np.nanstd
        )

        time_spent_near_arcs = [
            utils.summarize_every_n(
                time_spent_near_arc[1:],
                n=n,
                func=np.sum
            )
            for time_spent_near_arc
            in test_net_pots.env.unwrapped.time_spent_near_arcs
        ]

        n_visits_near_arcs = [
            utils.summarize_every_n(
                n_visits_near_arc[1:],
                n=n,
                func=np.sum
            )
            for n_visits_near_arc
            in test_net_pots.env.unwrapped.n_visits_near_arcs
        ]

        n_exits_away_from_arcs = [
            utils.summarize_every_n(
                n_exits_away_from_arc[1:],
                n=n,
                func=np.sum
            )
            for n_exits_away_from_arc
            in test_net_pots.env.unwrapped.n_exits_away_from_arcs
        ]

        time_spent_near_walls = utils.summarize_every_n(
            test_net_pots.env.unwrapped.time_spent_near_walls[1:],
            n=n,
            func=np.sum
        )

        n_visits_near_walls = utils.summarize_every_n(
            test_net_pots.env.unwrapped.n_visits_near_walls[1:],
            n=n,
            func=np.sum
        )

        n_exits_away_from_walls = utils.summarize_every_n(
            test_net_pots.env.unwrapped.n_exits_away_from_walls[1:],
            n=n,
            func=np.sum
        )

        occ_map_args = {
            'boundary': (
                shapely.polygonize(
                    test_net_pots.env.unwrapped.segments
                ).geoms[0]
            ),
            'closed_obstacles': (
                test_net_pots.env.unwrapped.arc_polygons
            )
        }

        normalized_spatial_entropy = utils.summarize_every_n(
            test_net_pots.env.unwrapped.positions[1:],
            n=n,
            func=utils.create_occupancy_map,
            args=occ_map_args
        )

        # Create dataframe
        df = pd.DataFrame({
            "angular_speed_mean": angular_speed_means,
            "angular_speed_std": angular_speed_stds,
            "time_spent_near_walls": time_spent_near_walls,
            "n_visits_near_walls": n_visits_near_walls,
            "n_exits_away_from_walls": n_exits_away_from_walls,
            "normalized_spatial_entropy": normalized_spatial_entropy
        })

        # Add arc-specific measures
        for i, values in enumerate(time_spent_near_arcs):
            df[f"time_spent_near_arc_{i}"] = values

        for i, values in enumerate(n_visits_near_arcs):
            df[f"n_visits_near_arc_{i}"] = values

        for i, values in enumerate(n_exits_away_from_arcs):
            df[f"n_exits_away_from_arc_{i}"] = values

        # Save
        save_dir = f'{results_dir}/test_pots'

        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        df.to_csv(
            f'{save_dir}/metrics.csv',
            index=False
        )

        # ==================================================
        # Summarize using overlapping windows
        # ==================================================
        print(len(test_net_pots.env.unwrapped.angular_speeds[1:]), n)
        angular_speed_means_windowed, trial_ids, n_observations_windowed = (
            utils.summarize_overlapping_trials(
                test_net_pots.env.unwrapped.angular_speeds[1:],
                trial_size=n,
                window_size=window_size,
                overlap=window_overlap,
                func=np.nanmean,
                return_trial_ids=True,
                return_n_observations=True
            )
        )

        angular_speed_stds_windowed = utils.summarize_overlapping_trials(
            test_net_pots.env.unwrapped.angular_speeds[1:],
            trial_size=n,
            window_size=window_size,
            overlap=window_overlap,
            func=np.nanstd
        )

        time_spent_near_arcs_windowed = [
            utils.summarize_overlapping_trials(
                values[1:],
                trial_size=n,
                window_size=window_size,
                overlap=window_overlap,
                func=np.nansum
            )
            for values in test_net_pots.env.unwrapped.time_spent_near_arcs
        ]

        n_visits_near_arcs_windowed = [
            utils.summarize_overlapping_trials(
                values[1:],
                trial_size=n,
                window_size=window_size,
                overlap=window_overlap,
                func=np.nansum
            )
            for values in test_net_pots.env.unwrapped.n_visits_near_arcs
        ]

        n_exits_away_from_arcs_windowed = [
            utils.summarize_overlapping_trials(
                values[1:],
                trial_size=n,
                window_size=window_size,
                overlap=window_overlap,
                func=np.nansum
            )
            for values in test_net_pots.env.unwrapped.n_exits_away_from_arcs
        ]

        time_spent_near_walls_windowed = utils.summarize_overlapping_trials(
            test_net_pots.env.unwrapped.time_spent_near_walls[1:],
            trial_size=n,
            window_size=window_size,
            overlap=window_overlap,
            func=np.nansum
        )

        n_visits_near_walls_windowed = utils.summarize_overlapping_trials(
            test_net_pots.env.unwrapped.n_visits_near_walls[1:],
            trial_size=n,
            window_size=window_size,
            overlap=window_overlap,
            func=np.nansum
        )

        n_exits_away_from_walls_windowed = utils.summarize_overlapping_trials(
            test_net_pots.env.unwrapped.n_exits_away_from_walls[1:],
            trial_size=n,
            window_size=window_size,
            overlap=window_overlap,
            func=np.nansum
        )

        normalized_spatial_entropy_windowed = utils.summarize_overlapping_trials(
            test_net_pots.env.unwrapped.positions[1:],
            trial_size=n,
            window_size=window_size,
            overlap=window_overlap,
            func=utils.create_occupancy_map,
            args=occ_map_args
        )

        # ==================================================
        # Create dataframe
        # ==================================================

        df_windowed = pd.DataFrame({
            "trial": trial_ids,
            "n_observations": n_observations_windowed,
            "angular_speed_mean": angular_speed_means_windowed,
            "angular_speed_std": angular_speed_stds_windowed,
            "time_spent_near_walls": time_spent_near_walls_windowed,
            "n_visits_near_walls": n_visits_near_walls_windowed,
            "n_exits_away_from_walls": n_exits_away_from_walls_windowed,
            "normalized_spatial_entropy": normalized_spatial_entropy_windowed
        })

        # Add arc-specific measures
        for i, values in enumerate(time_spent_near_arcs_windowed):
            df_windowed[f"time_spent_near_arc_{i}"] = values

        for i, values in enumerate(n_visits_near_arcs_windowed):
            df_windowed[f"n_visits_near_arc_{i}"] = values

        for i, values in enumerate(n_exits_away_from_arcs_windowed):
            df_windowed[f"n_exits_away_from_arc_{i}"] = values

        # ==================================================
        # Save
        # ==================================================

        save_dir = f"{results_dir}/test_pots"

        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        df_windowed.to_csv(
            f"{save_dir}/metrics_windowed.csv",
            index=False
        )

        # -------------------------------------------------------------
        # This is the only plotting part of test_pots.
        # It is skipped completely in parallel mode.
        # -------------------------------------------------------------

        if plot_trajectories and plot_testing_trajectories:

            environment_plotter_test_pots = (
                EnvironmentPlotter(test_net_pots)
            )

            if multiagent and agent > 0 and plot_trajectories_for_first_agent_only:
                pass
            else:
                environment_plotter_test_pots.plot_episode_grid(
                    plot_target=False,
                    save_dir=save_dir,
                    show=False
                )

    return agent


def multiprotocol_testing_metrics(stochastic_reward: bool = False,
                                  novelty_reward: bool = False,
                                  curiosity_reward: bool = False,
                                  sight_line_length: float = 1000.,
                                  include_distance_to_wall: bool = False,
                                  distinguish_wall_from_arc: bool = False,
                                  distinguish_arc_inside_outside: bool = False,
                                  distinguish_wall_from_wall: List[int] = None,
                                  reset_after_max_n_steps_since_last_reset: int = None,
                                  reset_testing_each_n_rollouts: int = 4,
                                  n_steps_per_rollout: int = 2048,
                                  n_rollouts_test: int = 16*2,
                                  n_rollouts_train: int = 16*65,
                                  test_reg: bool = True, test_2_tubes: bool = True,
                                  ent_coef: float = 0.01, learning_rate: float = 3e-4,):

    protocols = ['consecutive_reward', 'continuous', 'days']

    fig_te = plt.figure(figsize=(15, 15), dpi=100)
    gs_te = GridSpec.GridSpec(3, 1)

    ax_total_steps_te = fig_te.add_subplot(gs_te[0, 0])
    ax_count_enters_te = fig_te.add_subplot(gs_te[1, 0])
    ax_total_rewards_te = fig_te.add_subplot(gs_te[2, 0])

    fig_te2 = plt.figure(figsize=(15, 15), dpi=100)
    gs_te2 = GridSpec.GridSpec(3, 1)

    ax_total_steps_te2 = fig_te2.add_subplot(gs_te2[0, 0])
    ax_count_enters_te2 = fig_te2.add_subplot(gs_te2[1, 0])
    ax_total_rewards_te2 = fig_te2.add_subplot(gs_te2[2, 0])

    fig_te_cum = plt.figure(figsize=(15, 15), dpi=100)
    gs_te_cum = GridSpec.GridSpec(3, 1)

    ax_total_steps_te_cum = fig_te_cum.add_subplot(gs_te_cum[0, 0])
    ax_count_enters_te_cum = fig_te_cum.add_subplot(gs_te_cum[1, 0])
    ax_total_rewards_te_cum = fig_te_cum.add_subplot(gs_te_cum[2, 0])

    fig_te2_cum = plt.figure(figsize=(15, 15), dpi=100)
    gs_te2_cum = GridSpec.GridSpec(3, 1)

    ax_total_steps_te2_cum = fig_te2_cum.add_subplot(gs_te2_cum[0, 0])
    ax_count_enters_te2_cum = fig_te2_cum.add_subplot(gs_te2_cum[1, 0])
    ax_total_rewards_te2_cum = fig_te2_cum.add_subplot(gs_te2_cum[2, 0])

    for i, protocol in enumerate(protocols):

        protocol_name = protocol
        if stochastic_reward:
            protocol_name += "_stochastic_reward"
        if novelty_reward:
            protocol_name += "_novelty_reward"
        if curiosity_reward:
            protocol_name += "_curiosity_reward"
        if "consecutive_reward" in protocol:
            protocol_name += "_fixed_reset"
        if include_distance_to_wall:
            protocol_name += "_dtw"
        if sight_line_length < 1000.:
            protocol_name += "_ray_limited"
        if distinguish_wall_from_wall is not None or distinguish_wall_from_arc or distinguish_arc_inside_outside:
            protocol_name += f"_{(len(np.unique(distinguish_wall_from_wall)) if distinguish_wall_from_wall is not None else 1) + (2 if distinguish_wall_from_arc else 1) + (1 if distinguish_arc_inside_outside else 0)}c"

        save_model_to = f'models/{protocol_name}/agent_{learning_rate}_{n_rollouts_train}_{ent_coef}'
        results_dir = f'agents/combined{"_stochastic" if stochastic_reward else ""}/agent_{learning_rate}_{n_rollouts_train}_{ent_coef}'

        if test_reg:
            # test normal
            test_net = Network(n_steps_per_rollout=n_steps_per_rollout, n_rollouts=n_rollouts_test,
                               learning_rate=learning_rate, ent_coef=ent_coef,
                               reset_after_n_steps=n_steps_per_rollout * reset_testing_each_n_rollouts,
                               reset_after_max_n_steps_since_last_reset=reset_after_max_n_steps_since_last_reset if stochastic_reward else None,
                               stochastic_reward=stochastic_reward,
                               novelty_reward=novelty_reward,
                               curiosity_reward=curiosity_reward,
                               include_distance_to_wall=include_distance_to_wall,
                               distinguish_wall_from_arc=distinguish_wall_from_arc,
                               distinguish_arc_inside_outside=distinguish_arc_inside_outside,
                               distinguish_wall_from_wall=distinguish_wall_from_wall,
                               sight_line_length=sight_line_length,
                               render=False)
            test_net.test(save_model_to, deterministic=False)

            testing_results_dir = f'{results_dir}/test'
            environment_plotter_test = EnvironmentPlotter(test_net)
            environment_plotter_test.plot_tube_metrics(label_by_protocol=True,
                                                       protocol='default' if protocol == 'consecutive_reward_fixed_reset' else protocol,
                                                       run_count=i,
                                                       last_run_count=len(protocols) - 1,
                                                       fig=fig_te,
                                                       ax_total_steps=ax_total_steps_te,
                                                       ax_count_enters=ax_count_enters_te,
                                                       ax_total_rewards=ax_total_rewards_te,
                                                       save=False if i != len(protocols) - 1 else True,
                                                       save_dir=testing_results_dir, show=False)
            environment_plotter_test.plot_cumulative_tube_metrics(label_by_protocol=True,
                                                                  protocol='default' if protocol == 'consecutive_reward_fixed_reset' else protocol,
                                                                  run_count=i,
                                                                  last_run_count=len(protocols) - 1,
                                                                  fig=fig_te_cum,
                                                                  ax_total_steps=ax_total_steps_te_cum,
                                                                  ax_count_enters=ax_count_enters_te_cum,
                                                                  ax_total_rewards=ax_total_rewards_te_cum,
                                                                  save=False if i != len(protocols) - 1 else True,
                                                                  save_dir=testing_results_dir, show=False)

        if test_2_tubes:
            # test 2 tubes
            test_net_2_tubes = Network(n_steps_per_rollout=n_steps_per_rollout, n_rollouts=n_rollouts_test,
                                       learning_rate=learning_rate, ent_coef=ent_coef,
                                       reset_after_n_steps=n_steps_per_rollout * reset_testing_each_n_rollouts,
                                       arcs=(((60., 360.), (100., 100.), 40.),
                                             ((0., 300.), (100., 100.), 60.)),
                                       include_distance_to_wall=include_distance_to_wall,
                                       distinguish_wall_from_arc=distinguish_wall_from_arc,
                                       distinguish_arc_inside_outside=distinguish_arc_inside_outside,
                                       distinguish_wall_from_wall=distinguish_wall_from_wall,
                                       sight_line_length=sight_line_length,
                                       reset_after_max_n_steps_since_last_reset=reset_after_max_n_steps_since_last_reset if stochastic_reward else None,
                                       stochastic_reward=stochastic_reward,
                                       novelty_reward=novelty_reward,
                                       curiosity_reward=curiosity_reward,
                                       render=False)
            test_net_2_tubes.test(save_model_to, deterministic=False)

            testing_results_dir_2_tubes = f'{results_dir}/test_2_tubes'
            environment_plotter_test_2_tubes = EnvironmentPlotter(test_net_2_tubes)
            environment_plotter_test_2_tubes.plot_tube_metrics(label_by_protocol=True,
                                                               protocol='default' if protocol == 'consecutive_reward_fixed_reset' else protocol,
                                                               run_count=i,
                                                               last_run_count=len(protocols) - 1,
                                                               fig=fig_te2,
                                                               ax_total_steps=ax_total_steps_te2,
                                                               ax_count_enters=ax_count_enters_te2,
                                                               ax_total_rewards=ax_total_rewards_te2,
                                                               save=False if i != len(protocols) - 1 else True,
                                                               save_dir=testing_results_dir_2_tubes, show=False)
            environment_plotter_test_2_tubes.plot_cumulative_tube_metrics(label_by_protocol=True,
                                                                          protocol='default' if protocol == 'consecutive_reward_fixed_reset' else protocol,
                                                                          run_count=i,
                                                                          last_run_count=len(protocols) - 1,
                                                                          fig=fig_te2_cum,
                                                                          ax_total_steps=ax_total_steps_te2_cum,
                                                                          ax_count_enters=ax_count_enters_te2_cum,
                                                                          ax_total_rewards=ax_total_rewards_te2_cum,
                                                                          save=False if i != len(protocols) - 1 else True,
                                                                          save_dir=testing_results_dir_2_tubes, show=False)


if __name__ == '__main__':
    n_steps_per_rollout = 2048
    learning_rates = [3e-6]
    ent_coefs = [0., 0.01]
    n_rollouts_train = 16 * 2
    n_rollouts_test = 16

    run_network(ent_coefs=ent_coefs, learning_rates=learning_rates, protocol='days',
                n_steps_per_rollout=n_steps_per_rollout, n_rollouts_train=n_rollouts_train, n_rollouts_test=n_rollouts_test)