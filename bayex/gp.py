from collections import namedtuple
from functools import partial
from typing import Any, Optional

import jax
import jax.numpy as jnp
from jax.scipy.linalg import cholesky, solve_triangular
import optax

MASK_VARIANCE = 1e12 # High variance for masked points to not affect the process.

GPParams = namedtuple("GPParams", ["noise", "amplitude", "lengthscale"])
GPState = namedtuple("GPState", ["params", "momentums", "scales"])









marginal_likelihood = partial(gaussian_process, compute_ml=True)
grad_fun = jax.jit(jax.grad(marginal_likelihood))
predict = jax.jit(partial(gaussian_process, compute_ml=False))



def posterior_fit(
    y: jax.Array,
    x: jax.Array,
    mask: jax.Array,
    params: GPParams,
    lr: float = 1e-3,
    trainsteps: int = 100,
) -> GPState:

    optimizer = optax.chain(optax.clip_by_global_norm(10.0), optax.adamw(lr))
    opt_state = optimizer.init(params)


    (params, _), __ = jax.lax.scan(train_step, (params, opt_state), None, length=trainsteps)
    return params
