from typing import Callable, Dict, Union
from utils import normal_distribution, uniform_distribution


class Distribution:

    def __init__(self,
                 distribution: Union[Callable, str],
                 args: Dict,
                 n_samples: int = None,) -> None:
        self.n_samples = n_samples

        if isinstance(distribution, str):
            if distribution == 'normal':
                distribution = normal_distribution
            elif distribution == 'uniform':
                distribution = uniform_distribution
            else:
                raise ValueError(f'Distribution type {distribution} not supported')
        self.distribution = distribution
        self.args = args

    def generator(self):
        if self.n_samples is not None:
            for _ in range(self.n_samples):
                yield self.distribution(1, **self.args)[0]
        else:
            while True:
                yield self.distribution(1, **self.args)[0]
