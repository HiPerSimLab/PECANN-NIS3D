"""PECANN-CAPU: Augmented Lagrangian with Constraint-Adaptive Penalty Update,
with an L-BFGS inner solve. JAX/optax port of the torch ``pecann_capu.py``.

The structural claim this file rests on: ``optax.lbfgs`` is an *incremental*
GradientTransformation, exactly like ``optax.adam`` -- not a closed-form
black-box solver. One ``opt.update`` call is one L-BFGS iteration, so the ALM
duals stay under our control and simply ride along as traced arrays. Changing
Lambda/Mu every epoch therefore triggers no recompilation.

Epoch structure, matching ``torch.optim.LBFGS.step(closure)`` semantics:

    while_loop (<= max_iter L-BFGS iterations, duals FROZEN)
      -> post-step re-evaluation at the OLD duals
      -> CAPU dual update
      -> entropy artificial-viscosity update

The whole thing is pure and jittable, so the trainer can either call it once
per epoch (fidelity mode) or wrap it in lax.scan over a chunk of epochs
(fused mode) with no change to the numerics.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import optax
from optax import tree_utils as otu


# ---------------------------------------------------------------- ALM state --

@dataclass(frozen=True)
class PECANNState:
    """Lambda/Mu/Bar_v: (num_lambda, 1). previous_loss: scalar."""
    Lambda: jnp.ndarray
    Mu: jnp.ndarray
    Bar_v: jnp.ndarray
    previous_loss: jnp.ndarray


jax.tree_util.register_pytree_node(
    PECANNState,
    lambda s: ([s.Lambda, s.Mu, s.Bar_v, s.previous_loss], None),
    lambda _, children: PECANNState(*children),
)


def init_pecann_state(num_lambda: int, dtype=jnp.float64) -> PECANNState:
    """Matches the torch initialisation: Lambda=1, Mu=1, Bar_v=0, prev=inf."""
    return PECANNState(
        Lambda=jnp.ones((num_lambda, 1), dtype=dtype),
        Mu=jnp.ones((num_lambda, 1), dtype=dtype),
        Bar_v=jnp.zeros((num_lambda, 1), dtype=dtype),
        previous_loss=jnp.array(jnp.inf, dtype=dtype),
    )


def augmented_lagrangian(objective, constr, state: PECANNState):
    """L = J + sum(lambda * c) + 0.5 * sum(mu * c^2)."""
    return (objective
            + (state.Lambda * constr).sum()
            + 0.5 * (state.Mu * constr ** 2).sum())


# ---------------------------------------------------------------- optimizer --

def make_optimizer(cfg):
    """optax.lbfgs configured to match torch.optim.LBFGS defaults.

    torch: max_iter=20, history_size=100, tolerance_grad=1e-7,
    tolerance_change=1e-9, line_search_fn='strong_wolfe'.

    optax's default memory_size is 10, not 100 -- it must be set explicitly or
    the two optimizers build different curvature approximations. The line
    searches are not identical (torch uses a cubic-interpolation strong-Wolfe
    bracket; optax uses the Nocedal-Wright zoom) but share c1=1e-4, c2=0.9, so
    they accept comparable steps rather than the same ones.
    """
    return optax.lbfgs(
        memory_size=cfg.lbfgs_memory,
        linesearch=optax.scale_by_zoom_linesearch(
            max_linesearch_steps=cfg.lbfgs_linesearch_steps,
            initial_guess_strategy=cfg.lbfgs_initial_guess,
            approx_dec_rtol=cfg.lbfgs_approx_dec_rtol,
        ),
    )


# ----------------------------------------------------- CAPU / AV updates --
# Factored out of epoch_body so the state machine can be tested without running
# an optimizer: a short training run rarely drives the loss into stagnation.

def capu_dual_update(state: PECANNState, constr, loss, eta,
                     omega: float, zeta: float, eps: float) -> PECANNState:
    """Lambda/Mu advance only when the loss has stagnated (loss >= omega*prev).
    Bar_v (the EMA of squared violation) advances every step regardless."""
    Bar_v = zeta * state.Bar_v + (1.0 - zeta) * constr ** 2
    stagnant = loss >= omega * state.previous_loss
    Lambda = jnp.where(stagnant, state.Lambda + state.Mu * constr, state.Lambda)
    Mu = jnp.where(stagnant, jnp.maximum(eta / jnp.sqrt(Bar_v + eps), state.Mu), state.Mu)
    return PECANNState(Lambda=Lambda, Mu=Mu, Bar_v=Bar_v, previous_loss=loss)


def entropy_av_update(av, kappa, entropy_linf, epoch, zeta: float, nu):
    """Entropy-viscosity adaptation. `av` is monotone non-increasing and latches
    to zero once it drops below 0.25*nu (min() then keeps it there)."""
    kappa = zeta * kappa + (1.0 - zeta) * entropy_linf ** 2
    av = jnp.minimum(jnp.sqrt(kappa) / (1.0 - zeta ** epoch) * entropy_linf, av)
    av = jnp.where(av < 0.25 * nu, jnp.zeros_like(av), av)
    return av, kappa


# --------------------------------------------------------------- epoch step --

def make_epoch_step(eval_fn, opt, eta, cfg, nu):
    """Build the pure per-epoch transition.

    eval_fn(params, av) -> (objective_scalar, constr (num_lambda,1), entropy_linf)

    Returns epoch_body(carry, epoch) -> (carry, logs), where
        carry = (params, opt_state, alm_state, av, kappa)
        logs  = dict of per-epoch diagnostics, logged in torch's order
                (Mu/Lambda/Bar_v/av are the values *entering* this epoch).
    """
    zeta, omega, eps = cfg.zeta, cfg.omega, cfg.epsilon
    max_iter = cfg.lbfgs_max_iter
    tol_grad, tol_change = cfg.lbfgs_tol_grad, cfg.lbfgs_tol_change
    max_eval = cfg.lbfgs_max_eval if cfg.lbfgs_max_eval is not None else 1 << 30

    reset_each_epoch = getattr(cfg, "lbfgs_reset_each_epoch", False)

    def inner_lbfgs(params, opt_state, alm_state, av):
        """<= max_iter L-BFGS iterations on the Lagrangian with frozen duals.
        The analogue of a single torch ``optim.step(closure)``."""

        def loss_fn(p):
            obj, c, _ = eval_fn(p, av)
            return augmented_lagrangian(obj, c, alm_state)

        value_and_grad = optax.value_and_grad_from_state(loss_fn)

        # torch's LBFGS.step() evaluates the closure once on entry, checks the
        # optimality condition, and returns having done ZERO iterations if it
        # already holds. Seeding the state cache with that evaluation gives the
        # same semantics without paying for it twice: the first loop iteration
        # reuses it via value_and_grad_from_state (which only recomputes when
        # the cached value is inf).
        value0, grad0 = jax.value_and_grad(loss_fn)(params)
        opt_state = otu.tree_set(opt_state, value=value0, grad=grad0)
        gmax0 = otu.tree_max(jax.tree.map(jnp.abs, grad0))

        # torch breaks on five conditions; all five are mirrored here:
        #   n_iter == max_iter            -> i < max_iter
        #   current_evals >= max_eval     -> nev < max_eval
        #   opt_cond (|g|_inf <= tol_grad)-> gmax > tol_grad
        #   |d*t|_inf <= tolerance_change -> dmax > tol_change
        #   |loss - prev_loss| < tol_chg  -> dloss > tol_change
        def cond(carry):
            _, _, i, gmax, dmax, dloss, nev = carry
            return ((i < max_iter) & (nev < max_eval) & (gmax > tol_grad)
                    & (dmax > tol_change) & (dloss > tol_change))

        def body(carry):
            p, st, i, _, _, _, nev = carry
            value, grad = value_and_grad(p, state=st)
            updates, st = opt.update(grad, st, p, value=value, grad=grad,
                                     value_fn=loss_fn)
            new_p = optax.apply_updates(p, updates)
            new_value = otu.tree_get(st, "value")
            ls_steps = otu.tree_get(st, "num_linesearch_steps")
            return (new_p, st, i + 1,
                    otu.tree_max(jax.tree.map(jnp.abs, grad)),
                    otu.tree_max(jax.tree.map(jnp.abs, updates)),
                    jnp.abs(new_value - value),
                    # Function-evaluation accounting, matching torch:
                    #   current_evals = 1            (the entry evaluation)
                    #   current_evals += ls_func_evals   (line search only)
                    # value_and_grad_from_state reuses the value/grad the line
                    # search already cached and only recomputes when the cached
                    # value is inf -- which never happens after the epoch-start
                    # seeding above. So the iteration itself costs no extra
                    # evaluation and only ls_steps is charged.
                    nev + ls_steps)

        inf = jnp.asarray(jnp.inf, dtype=jnp.float64)
        init = (params, opt_state, jnp.asarray(0), gmax0, inf, inf,
                jnp.asarray(1, dtype=jnp.int64))   # entry eval, as in torch
        params, opt_state, n_iter, _, _, _, n_eval = jax.lax.while_loop(
            cond, body, init)
        # Accepted stepsize, surfaced so a line-search collapse is visible in
        # the logs instead of silently freezing training.
        stepsize = otu.tree_get(opt_state, "learning_rate")
        return params, opt_state, n_iter, stepsize, n_eval

    def epoch_body(carry, epoch):
        params, opt_state, alm_state, av, kappa = carry

        if reset_each_epoch:
            opt_state = opt.init(params)
        params, opt_state, n_iter, stepsize, n_eval = inner_lbfgs(
            params, opt_state, alm_state, av)

        # Post-step evaluation at the OLD duals -- matches the torch engine,
        # which re-runs loss_fn(model, training=False) after optim.step().
        objective, constr, entropy_linf = eval_fn(params, av)
        loss = augmented_lagrangian(objective, constr, alm_state)

        logs = {
            "epoch": epoch, "loss": loss, "objective": objective,
            "constr": constr, "Mu": alm_state.Mu, "Lambda": alm_state.Lambda,
            "Bar_v": alm_state.Bar_v, "av": av, "n_iter": n_iter,
            "stepsize": stepsize, "n_eval": n_eval,
        }

        alm_state = capu_dual_update(alm_state, constr, loss, eta, omega, zeta, eps)
        av, kappa = entropy_av_update(av, kappa, entropy_linf, epoch, zeta, nu)

        return (params, opt_state, alm_state, av, kappa), logs

    return epoch_body
