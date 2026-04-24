from functools import partial
from typing import Union, NamedTuple, Callable

import jax
import jax.numpy as jnp
import numpy as np
import optax

import bayex.acq as boacq
from bayex.gp import GPParams, posterior_fit
from bayex.domain import ParamSpace


class OptimizerState(NamedTuple):
    """
    Container for the state of the Bayesian optimizer.

    Attributes:
        params (dict): Dictionary mapping parameter names to their
            corresponding padded JAX arrays of observed values.
        ys (jax.Array or np.ndarray): Array of objective values associated
            with the observed parameters. Includes padding.
        best_score (float): Best observed objective value so far.
        best_params (dict): Parameter configuration corresponding to
            the best_score.
        mask (jax.Array): Boolean array indicating which entries in
            `params` and `ys` are valid (i.e., not padding).
        gp_params (GPParams): Parameters of the Gaussian Process
            fitted to the observations.
    """
    params: dict
    ys: Union[jax.Array, np.ndarray]
    best_score: float
    best_params: dict
    mask: jax.Array
    gp_params: GPParams


def _optimize_suggestion(params: dict, fun: Callable, max_iter: int = 10):
    """
    Applies local optimization (L-BFGS) to a given starting point.

    This function refines candidate points proposed by the acquisition
    function by performing a fixed number of gradient-based optimization
    steps using Optax's L-BFGS optimizer.

    Args:
        params (jax.Array): Initial point in input space to optimize.
        fun (Callable): Objective function to maximize. It must return a
            scalar value and support automatic differentiation.
        max_iter (int): Maximum number of L-BFGS steps to apply.

    Returns:
        jax.Array: The optimized point after `max_iter` iterations.
    """
    pass


class Optimizer:
    """
    Bayesian optimizer using Gaussian Processes and acquisition functions.

    This class manages the optimization loop for expensive black-box functions
    by modeling them with a Gaussian Process and selecting samples via
    acquisition functions such as EI, PI, UCB, or LCB.
    """

    def __init__(self, domain: dict, acq: str = 'EI', maximize: bool = False):
        """
        Initializes the optimizer.

        Args:
            domain: A dict mapping parameter names to domain objects (e.g., Real, Integer).
            acq: Acquisition function ('EI', 'PI', 'UCB', 'LCB').
            maximize: Whether to maximize or minimize the objective.
        """
        self.domain = domain
        self.sign = 1 if maximize else -1
        self.param_space = ParamSpace(domain)

        if acq == 'EI':
            self.acq = jax.jit(boacq.expected_improvement)
        elif acq == 'PI':
            self.acq = jax.jit(boacq.probability_improvement)
        elif acq == 'UCB':
            self.acq = jax.jit(boacq.upper_confidence_bounds)
        elif acq == 'LCB':
            self.acq = jax.jit(boacq.lower_confidence_bounds)
        else:
            raise ValueError(f"Acquisition function {acq} is not implemented")

    def init(self, ys: jax.Array, params: dict, noise_scale: float = -8.0):
        """
        Initializes the optimizer state from initial data.

        Args:
            ys: Objective values for the initial parameters.
            params: Dict of parameter arrays (same keys as domain).

        Returns:
            Initialized OptimizerState.
        """
        # Create a padded jax array for each parameter and each score.
        # In order to keep jax compilations at a bay.
        num_entries = len(ys)
        pad_value = int(np.ceil(len(ys) / 10) * 10)

        # Convert to jax arrays if they are not already
        ys = jnp.asarray(ys)
        ys = self.sign * ys
        params = jax.tree.map(lambda x: jnp.asarray(x), params)

        # Define padded arrays for the inputs and the outputs
        mask = jnp.zeros(shape=(pad_value,), dtype=jnp.bool_).at[:num_entries].set(True)
        ys = jnp.zeros(shape=(pad_value,), dtype=ys.dtype).at[:num_entries].set(ys)

        _params = {}
        for key, entries in params.items():
            # Assert that the parameter is in the domain dictionary
            assert key in self.domain, f"Parameter {key} is not in the domain"

            # Get dytpe from the domain and create a padded array
            dtype = self.domain[key].dtype
            values = jnp.zeros(shape=(pad_value,), dtype=dtype).at[:num_entries].set(entries)
            _params[key] = values

        # From the given observation, find the better one (either maxima or minima) and return the
        # initial optizer state.
        best_score = float(jnp.max(ys[mask]))
        best_params_idx = jnp.argmax(ys[mask])
        best_params = jax.tree.map(lambda x: x[mask][best_params_idx], _params)

        # Initialize the gaussian processes state
        gp_params = GPParams(
            noise=jnp.full((1, 1), 1. * noise_scale),
            amplitude=jnp.zeros((1, 1)),
            lengthscale=jnp.zeros((1, len(_params)))
        )

        # Fit to the current observations
        xs = jnp.stack([self.domain[key].transform(_params[key]) for key in _params], axis=1)
        gp_params = posterior_fit(ys, xs, mask=mask, params=gp_params)

        ys = self.sign * ys
        best_score = self.sign * best_score
        opt_state = OptimizerState(params=_params, ys=ys, best_score=best_score,
                                   best_params=best_params, mask=mask, gp_params=gp_params)

        return opt_state

    @partial(jax.jit, static_argnames=('self', 'size'))
    def sample(self, key, state, size=10_000):
        """
        Samples new parameters using the acquisition function.

        Args:
            key: JAX PseudoRandom key for random sampling.
            opt_state: Current optimizer state.
            size: Number of samples to draw.
            has_prior: If True, also return GP predictions.

        Returns:
            Sampled parameters (dict), and optionally (xs_samples, means, stds).
        """
        pass


    def expand(self, opt_state: OptimizerState):
        """
        Expands internal buffers if no space is available.

        Args:
            opt_state: Current optimizer state.

        Returns:
            OptimizerState with expanded storage.
        """
        pass


    def fit(self, opt_state, y, new_params):
        """
        Updates optimizer state with a new observation.

        Args:
            opt_state: Current optimizer state.
            y: New objective value.
            new_params: Parameters that produced y.

        Returns:
            Updated OptimizerState.
        """
        pass



