#!/usr/bin/env python3

import argparse
import sys

import yaml
from dvclive import Live
from pydantic import ValidationError

from convergence import IsMeasureStable
from dynamics import GlauberStepper, MetropolisHastingsStepper
from measures import Energy, Magnetization
from model import IsingSystem
from parameters import load_params, log_params
from simulation import Simulation


def parse_args() -> argparse.Namespace:
    '''Parse command line arguments.
    
    Returns
    -------
    argparse.Namespace
      parsed command line arguments
    '''
    parser = argparse.ArgumentParser(description='Run an Ising simulation.')
    parser.add_argument('params', type=str, help='YAML file with simulation parameters')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        params = load_params(args.params)
    except OSError as error:
        sys.exit(f'Error reading configuration {args.params!r}: {error}')
    except (UnicodeError, yaml.YAMLError) as error:
        sys.exit(f'Error parsing YAML configuration {args.params!r}: {error}')
    except ValidationError as error:
        sys.exit(f'Invalid parameters in {args.params!r}:\n{error}')

    with Live(report='html') as live:
        # Log parameters
        log_params(live, params)

        # Initialize Ising system
        ising = IsingSystem(
            nr_rows=params.ising.nr_rows,
            nr_cols=params.ising.nr_cols,
            J=params.ising.J,
            h=params.ising.h,
            seed=params.ising.seed,
        )

        # Initialize dynamics stepper
        if params.dynamics.type == 'glauber':
            stepper = GlauberStepper(
                temperature=params.dynamics.temperature, ising=ising
            )
        else:
            stepper = MetropolisHastingsStepper(temperature=params.dynamics.temperature)

        # Initialize convergence criterion
        measures = {
            'magnetization': Magnetization(),
            'energy': Energy(),
        }
        is_converged = IsMeasureStable(
            measure=measures.pop(params.convergence.measure),
            nr_measurement_steps=params.convergence.nr_measurement_steps,
            delta=params.convergence.delta,
        )

        # Create simulation instance
        simulation = Simulation(ising=ising, stepper=stepper, is_converged=is_converged)

        # Add measures
        simulation.add_measures(*measures.values())

        # Run the simulation
        simulation.run(
            max_steps=params.simulation.max_steps,
            measure_interval=params.simulation.measure_interval,
            live=live,
        )


if __name__ == '__main__':
    main()
