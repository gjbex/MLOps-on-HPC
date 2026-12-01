import abc
import itertools
from math import exp

from model import IsingSystem


class AbstractStepper(abc.ABC):
    '''Abstract base class for steppers.  Derived classes should
    implement the `update` method.
    '''

    def __init__(self, temperature: float) -> None:
        '''Initializes the stepper.
        
        Parameters
        ----------
        temperature: float
          temperature to use in the dynamics
        '''
        self._temperature = temperature

    @property
    def T(self) -> float:
        '''Returns the temperature for the dynamics

        Returns
        -------
        float
          temperature of the dynamics
        '''
        return self._temperature

    @staticmethod
    def _compute_delta_h(ising: IsingSystem, i: int, j: int) -> float:
        '''Computes the energy difference of the Hamiltonian if a spin
        were flipped (without actually flipping it).

        Parameters
        ----------
        ising: IsingSystem
          Ising system to compute the difference for
        i: int
          candiate spin's row index
        j: int
          candiate spin's column index

        Returns
        -------
        float
          difference for the Hamiltonian value if the given spin were flipped
        '''
        neighbors = 0
        # A periodic bond to the spin itself keeps the same energy after a flip.
        if ising.nr_rows > 1:
            neighbors += int(ising[i - 1, j] + ising[i + 1, j])
        if ising.nr_cols > 1:
            neighbors += int(ising[i, j - 1] + ising[i, j + 1])
        return 2 * int(ising[i, j]) * (ising.J * neighbors + ising.h)

    @abc.abstractmethod
    def update(self, ising: IsingSystem, nr_steps: int | None = None) -> None:
        '''Abstract method that updates the Ising system according to the dynamics
        specified by the derived classes.

        Parameters
        ----------
        ising: IsingSystem
          Ising system to update
        nr_steps: int
          number of update steps to take, defaults to 1
        '''
        ...


class GlauberStepper(AbstractStepper):
    '''Class that implements a stepper for the Glauber dynamics.
    '''

    def __init__(self, temperature: float, ising: IsingSystem) -> None:
        '''Initializes the stepper.
        
        Parameters
        ----------
        temperature: float
          temperature to use in the dynamics
        ising: IsingSystem
          Ising system to update
        '''
        super().__init__(temperature)
        self._nr_rows = ising.nr_rows
        self._nr_cols = ising.nr_cols

    def update(self, ising: IsingSystem, nr_steps: int | None = None) -> None:
        '''Updates the Ising system according to the Glauber dynamics.

        Parameters
        ----------
        ising: IsingSystem
          Ising system to update
        nr_steps: int
          number of update steps to take, defaults to the number of spins
          in the system
        '''
        if nr_steps is None:
            nr_steps = ising.N
        rng = ising.rng
        for _ in range(nr_steps):
            i = int(rng.integers(self._nr_rows))
            j = int(rng.integers(self._nr_cols))
            delta_e = self._compute_delta_h(ising, i, j) / self._temperature
            weight = exp(-abs(delta_e))
            flip_probability = (weight if delta_e >= 0 else 1.0) / (1.0 + weight)
            if rng.random() < flip_probability:
                ising[i, j] = -ising[i, j]


class MetropolisHastingsStepper(AbstractStepper):
    '''Class that implements a stepper for the Metropolis-Hastings dynamics.
    '''

    def __init__(self, temperature: float) -> None:
        '''Initializes the stepper.
        
        Parameters
        ----------
        temperature: float
          temperature to use in the dynamics
        '''
        super().__init__(temperature)

    def update(self, ising: IsingSystem, nr_steps: int | None = None) -> None:
        '''Updates the Ising system according to the Metropolis-Hastings dynamics.

        Parameters
        ----------
        ising: IsingSystem
          Ising system to update
        nr_steps: int
          number of update steps to take, defaults to the number of spins
          in the system
        '''
        if nr_steps is None:
            nr_steps = 1
        rng = ising.rng
        for _ in range(nr_steps):
            for i, j in itertools.product(range(ising.nr_rows), range(ising.nr_cols)):
                delta_e = self._compute_delta_h(ising, i, j)
                if delta_e <= 0.0 or rng.random() < exp(-delta_e / self._temperature):
                    ising[i, j] = -ising[i, j]
