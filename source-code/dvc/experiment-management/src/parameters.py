from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, Literal

import yaml
from pydantic import BaseModel, Field, FiniteFloat, NonNegativeInt, PositiveInt

if TYPE_CHECKING:
    from dvclive import Live


class IsingConfig(BaseModel):
    nr_rows: PositiveInt
    nr_cols: PositiveInt
    J: FiniteFloat
    h: FiniteFloat
    seed: NonNegativeInt


class DynamicsConfig(BaseModel):
    temperature: FiniteFloat = Field(gt=0)
    type: Literal['glauber', 'metropolis_hastings']


class ConvergenceConfig(BaseModel):
    measure: Literal['magnetization', 'energy']
    nr_measurement_steps: PositiveInt
    delta: FiniteFloat = Field(ge=0)


class SimulationConfig(BaseModel):
    max_steps: NonNegativeInt
    measure_interval: PositiveInt


class Params(BaseModel):
    ising: IsingConfig
    dynamics: DynamicsConfig
    convergence: ConvergenceConfig
    simulation: SimulationConfig


def load_params(file_name: str) -> Params:
    '''Load simulation parameters from a YAML file.
    
    Parameters
    ----------
    file_name: str
      path to the YAML file with simulation parameters
    
    Returns
    -------
    Params
      pydantic object with simulation parameters
    Raises
    ------
    FileNotFoundError
      if the YAML file does not exist
    yaml.YAMLError
      if there is an error parsing the YAML file
    ValidationError
      if the YAML file does not conform to the expected schema
    '''
    with open(file_name, encoding='utf-8') as config:
        return Params.model_validate(yaml.safe_load(config))


def walk_model(model: BaseModel, prefix: str = '') -> Iterator[tuple[str, Any]]:
    for field_name in type(model).model_fields:
        value = getattr(model, field_name)
        full_name = f'{prefix}.{field_name}' if prefix else field_name

        if isinstance(value, BaseModel):
            yield from walk_model(value, prefix=full_name)
        else:
            yield full_name, value


def log_params(live: Live, params: Params) -> None:
    '''Log simulation parameters using dvclive.
    
    Parameters
    ----------
    live: dvclive.Live
      instance of dvclive to log parameters
    params: Params
      Pydantic object with simulation parameters
    '''
    for name, value in walk_model(params):
        live.log_param(name, value)
