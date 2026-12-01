from __future__ import annotations

import copy
from collections.abc import Iterator
from numbers import Real
from typing import TYPE_CHECKING

from convergence import AbstractIsConverged
from dynamics import AbstractStepper
from measures import AbstractMeasure
from model import IsingSystem

if TYPE_CHECKING:
    from dvclive import Live


class Simulation:
    '''Class to run simulations with a given initial Ising system, dynamics
    and stop criterion.
    '''

    def __init__(
        self,
        *,
        ising: IsingSystem,
        stepper: AbstractStepper,
        is_converged: AbstractIsConverged,
        sep: str = ' ',
    ) -> None:
        '''Initializes the simulation.

        Parameters
        ----------
        ising: IsingSystem
          instance of an initialized Ising system
        stepper: AbstractStepper
          stepper implementation to update the Ising system
        is_converged: Callable
          callable that returns `True` when the dynamics has converged, `False`
          ottherwise
        sep: str
          separator to use for output, defaults to ' '
        '''
        self._ising = ising
        self._stepper = stepper
        self._is_converged = is_converged
        self._sep = sep
        self._measures: list[AbstractMeasure] = []
        self._measure_steps: list[int] = []
        self.add_measures(self._is_converged.measure)

    def add_measures(self, *measures: AbstractMeasure) -> None:
        '''Add measures to the simulation.
        
        Parameters
        ----------
        measures: *AbstractMeasure
          one or more measures to add to the simulation
        '''
        # ensure the separator is propagated to each measure, this only
        # matters for non-scalar measures
        for measure in measures:
            measure.sep = self._sep
        self._measures.extend(measures)

    def _compute_measures(self, step_nr: int, live: Live | None = None) -> None:
        '''Computes the measures for the simulation.

        Parameters
        ----------
        step_nr: int
          current step number
        '''
        self._measure_steps.append(step_nr)
        values = [str(step_nr)]
        for measure in self._measures:
            measure(self._ising)
            current_value = measure.current_value
            values.append(self._sep.join(map(str, current_value)))
            if live is not None:
                if len(current_value) != 1 or not isinstance(current_value[0], Real):
                    raise ValueError(
                        f'Live logging requires a numeric scalar for {measure.name!r}'
                    )
                live.log_metric(measure.name, float(current_value[0]))
        print(self._sep.join(values))

    @property
    def measures(self) -> Iterator[AbstractMeasure]:
        '''Returns an iterable over the measures of the simulation.  The
        actual values are deep copies of the original measures.

        Returns
        -------
        Iterable[AbstractMeasure]
          iterable to deep copies of the measures
        '''
        return (copy.deepcopy(measure) for measure in self._measures)

    @property
    def measure_steps(self) -> list[int]:
        '''Returns the step numbers at which measurements where computed during the run
        of the simulation.

        Returns
        -------
        list[int]
          deep copy of the list of steps at which measures were computed
        '''
        return self._measure_steps.copy()

    def run(
        self, *, max_steps: int, measure_interval: int = 1, live: Live | None = None
    ) -> None:
        ''' Simulates to convergence, or a maximum number of steps.

        Parameters
        ----------
        max_steps: int
          maximum number of simulation steps to perform
        measure_interval: int
          number of steps between the computation and display of measurements
        live: dvclive.Live | None
          DVC Live instance to log the simulation progress, defaults to None
        '''
        headers = ['step', *(measure.headers for measure in self._measures)]
        print(self._sep.join(headers))
        first_live_step = live.step if live is not None else 0
        for step_nr in range(max_steps + 1):
            if step_nr > 0:
                self._stepper.update(self._ising)
            if step_nr % measure_interval == 0 or step_nr == max_steps:
                if live is not None:
                    live.step = first_live_step + step_nr
                self._compute_measures(step_nr, live=live)
                if live is not None:
                    live.next_step()
                if self._is_converged():
                    break
