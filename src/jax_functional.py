"""Pure functional JAX numerical primitives (zero NumPy, zero SciPy, zero imperative array mutation)."""

import math

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp


def jnp_effective_rank(mat, tol: float = 1e-3) -> float:
    """Numerical effective rank via pure-JAX SVD singular value count above tol * sigma_0."""
    m = jnp.asarray(mat, dtype=jnp.float64)
    s = jnp.linalg.svd(m, compute_uv=False)
    s0 = jnp.maximum(s[0], 1e-30) if int(s.shape[0]) > 0 else jnp.asarray(1.0, dtype=jnp.float64)
    return float(jnp.sum(s > float(tol) * s0))


def jnp_cond(mat) -> float:
    """Matrix 2-norm condition number via pure-JAX SVD."""
    m = jnp.asarray(mat, dtype=jnp.float64)
    s = jnp.linalg.svd(m, compute_uv=False)
    if int(s.shape[0]) == 0:
        return float("inf")
    denom = float(jnp.maximum(s[-1], 1e-30))
    return float(s[0]) / denom


def jnp_gauss_legendre(n: int):
    """Golub-Welsch Gauss-Legendre nodes & weights on [-1, 1] in pure JAX float64."""
    idx = jnp.arange(1, int(n), dtype=jnp.float64)
    beta = idx / jnp.sqrt(4.0 * idx * idx - 1.0)
    jacobi = jnp.diag(beta, k=1) + jnp.diag(beta, k=-1)
    nodes, vecs = jnp.linalg.eigh(jacobi)
    weights = 2.0 * jnp.square(vecs[0, :])
    return nodes, weights


def jnp_cheb_basis_and_derivs(t_vals, max_deg: int):
    """Evaluate T_k(t), T_k'(t), T_k''(t) for k=0..max_deg via pure functional lax.scan."""
    t = jnp.asarray(t_vals, dtype=jnp.float64)
    npts = int(t.shape[0])
    t0 = jnp.ones((npts,), dtype=jnp.float64)
    t1 = t
    d0 = jnp.zeros((npts,), dtype=jnp.float64)
    d1 = jnp.ones((npts,), dtype=jnp.float64)
    dd0 = jnp.zeros((npts,), dtype=jnp.float64)
    dd1 = jnp.zeros((npts,), dtype=jnp.float64)

    if max_deg == 0:
        return t0[:, None], d0[:, None], dd0[:, None]
    if max_deg == 1:
        return jnp.stack([t0, t1], axis=1), jnp.stack([d0, d1], axis=1), jnp.stack([dd0, dd1], axis=1)

    def _step(carry, _):
        tm2, tm1, dm2, dm1, ddm2, ddm1 = carry
        tk = 2.0 * t * tm1 - tm2
        dk = 2.0 * tm1 + 2.0 * t * dm1 - dm2
        ddk = 4.0 * dm1 + 2.0 * t * ddm1 - ddm2
        return (tm1, tk, dm1, dk, ddm1, ddk), (tk, dk, ddk)

    init = (t0, t1, d0, d1, dd0, dd1)
    _, (ts, ds, dds) = jax.lax.scan(_step, init, None, length=max_deg - 1)
    # ts has shape (max_deg-1, npts) -> transpose to (npts, max_deg-1)
    P = jnp.concatenate([t0[:, None], t1[:, None], ts.T], axis=1)
    dP = jnp.concatenate([d0[:, None], d1[:, None], ds.T], axis=1)
    ddP = jnp.concatenate([dd0[:, None], dd1[:, None], dds.T], axis=1)
    return P, dP, ddP


def jnp_trapz(y, x) -> jnp.ndarray:
    """1D trapezoidal quadrature in pure JAX float64."""
    yv = jnp.asarray(y, dtype=jnp.float64)
    xv = jnp.asarray(x, dtype=jnp.float64)
    return jnp.sum(0.5 * (yv[1:] + yv[:-1]) * (xv[1:] - xv[:-1]))


def jnp_flat_unit_grad(g_unit: dict) -> jnp.ndarray:
    """Flatten a linear unit gradient dict {'w', 'b'} to a 1D JAX float64 vector."""
    return jnp.concatenate([
        jnp.ravel(jnp.asarray(g_unit["w"], dtype=jnp.float64)),
        jnp.ravel(jnp.asarray(g_unit["b"], dtype=jnp.float64)),
    ])


def jnp_grad_window_stats(seq_vecs):
    """Compute window gradient signal norm, noise RMS, and sign-flip rate in pure JAX."""
    seq = jnp.stack([jnp.asarray(v, dtype=jnp.float64) for v in seq_vecs], axis=0)
    mean_v = jnp.mean(seq, axis=0)
    sig = float(jnp.linalg.norm(mean_v))
    noise = float(jnp.sqrt(jnp.mean(jnp.sum(jnp.square(seq - mean_v), axis=1))))
    flips = float(jnp.mean((seq[1:] * seq[:-1]) < 0.0)) if int(seq.shape[0]) >= 2 else 0.5
    return sig, noise, flips


def select_ucb_regime(
    ema_gain,
    last_win,
    r_cnt,
    regimes,
    win_idx: int,
    coef_gain: float = 0.5,
    coef_stale: float = 0.05,
    coef_ucb: float = 0.08,
    ema_util=None,
    coef_util: float = 0.0,
) -> int:
    """Pure functional UCB+staleness regime selector for multi-regime optimizers."""
    best_i, best_s = 0, -1e300
    for mi, (_, mu_) in enumerate(regimes):
        n_u = float(max(1, len(mu_)))
        stale = sum(math.sqrt(max(0, win_idx - int(last_win[u]))) for u in mu_) / n_u
        ucb = math.sqrt(math.log(win_idx + 2.0) / (r_cnt[mi] + 1.0))
        util = (sum(float(ema_util[u]) for u in mu_) / n_u) if (ema_util is not None and coef_util != 0.0) else 0.0
        sc = float(coef_util) * util + float(coef_gain) * float(ema_gain[mi]) + float(coef_stale) * stale + float(coef_ucb) * ucb
        if sc > best_s:
            best_s, best_i = sc, mi
    return best_i


def _strong_wolfe_line_search(val_and_grad_fn, x, f, g, p, dg, init_alpha=1.0, c1=1e-4, c2=0.9, max_ls=36):
    """Pure functional Strong-Wolfe line search with safeguarded Armijo fallback."""

    def _eval(a):
        fn, gn = val_and_grad_fn(x + a * p)
        ok = jnp.logical_and(jnp.isfinite(fn), jnp.all(jnp.isfinite(gn)))
        fn_s = jnp.where(ok, fn, jnp.asarray(1e30, dtype=jnp.float64))
        gn_s = jnp.where(ok, gn, jnp.zeros_like(gn))
        return fn_s, gn_s, jnp.dot(gn_s, p), ok

    def _zoom(alo, ahi, flo, dlo, fhi, f_best, g_best, a_best):
        # State: (k, alo, ahi, flo, dlo, fhi, done, a_star, f_star, g_star)
        init_z = (jnp.int32(0), alo, ahi, flo, dlo, fhi, jnp.asarray(False), a_best, f_best, g_best)

        def _zcond(st):
            return jnp.logical_and(st[0] < jnp.int32(20), jnp.logical_not(st[6]))

        def _zbody(st):
            k, alo_c, ahi_c, flo_c, dlo_c, fhi_c, _, ab_c, fb_c, gb_c = st
            aj = 0.5 * (alo_c + ahi_c)
            fj, gj, dj, okj = _eval(aj)
            better_arm = jnp.logical_and(okj, fj <= f + c1 * aj * dg)
            ab_n = jnp.where(jnp.logical_and(better_arm, fj < fb_c), aj, ab_c)
            fb_n = jnp.where(jnp.logical_and(better_arm, fj < fb_c), fj, fb_c)
            gb_n = jnp.where(jnp.logical_and(better_arm, fj < fb_c), gj, gb_c)

            cond_hi = jnp.logical_or(jnp.logical_not(okj), jnp.logical_or(fj > f + c1 * aj * dg, fj >= flo_c))
            wolfe_ok = jnp.logical_and(jnp.logical_not(cond_hi), jnp.abs(dj) <= -c2 * dg)

            # Update bracket if not wolfe_ok
            flip = jnp.logical_and(jnp.logical_not(cond_hi), dj * (ahi_c - alo_c) >= 0.0)
            ahi_n = jnp.where(cond_hi, aj, jnp.where(flip, alo_c, ahi_c))
            fhi_n = jnp.where(cond_hi, fj, jnp.where(flip, flo_c, fhi_c))
            alo_n = jnp.where(cond_hi, alo_c, aj)
            flo_n = jnp.where(cond_hi, flo_c, fj)
            dlo_n = jnp.where(cond_hi, dlo_c, dj)

            a_out = jnp.where(wolfe_ok, aj, ab_n)
            f_out = jnp.where(wolfe_ok, fj, fb_n)
            g_out = jnp.where(wolfe_ok, gj, gb_n)
            return (k + jnp.int32(1), alo_n, ahi_n, flo_n, dlo_n, fhi_n, wolfe_ok, a_out, f_out, g_out)

        res_z = jax.lax.while_loop(_zcond, _zbody, init_z)
        return res_z[7], res_z[8], res_z[9]

    # Bracket phase: (k, a_prev, f_prev, d_prev, a_cur, done, a_star, f_star, g_star)
    a0 = jnp.asarray(init_alpha, dtype=jnp.float64)
    init_b = (jnp.int32(0), jnp.asarray(0.0, dtype=jnp.float64), f, dg, a0, jnp.asarray(False), jnp.asarray(0.0, dtype=jnp.float64), f, g)

    def _bcond(st):
        return jnp.logical_and(st[0] < jnp.int32(max_ls), jnp.logical_not(st[5]))

    def _bbody(st):
        k, ap, fp, dp, ac, _, ab, fb, gb = st
        fc, gc, dc, okc = _eval(ac)
        better_arm = jnp.logical_and(okc, fc <= f + c1 * ac * dg)
        ab_n = jnp.where(jnp.logical_and(better_arm, fc < fb), ac, ab)
        fb_n = jnp.where(jnp.logical_and(better_arm, fc < fb), fc, fb)
        gb_n = jnp.where(jnp.logical_and(better_arm, fc < fb), gc, gb)

        too_high = jnp.logical_or(jnp.logical_not(okc), jnp.logical_or(fc > f + c1 * ac * dg, jnp.logical_and(k > 0, fc >= fp)))
        wolfe_hit = jnp.logical_and(jnp.logical_not(too_high), jnp.abs(dc) <= -c2 * dg)
        neg_curv = jnp.logical_and(jnp.logical_not(too_high), jnp.logical_and(jnp.logical_not(wolfe_hit), dc >= 0.0))

        def _do_zoom_hi(_):
            return _zoom(ap, ac, fp, dp, fc, fb_n, gb_n, ab_n)

        def _do_zoom_rev(_):
            return _zoom(ac, ap, fc, dc, fp, fb_n, gb_n, ab_n)

        a_z, f_z, g_z = jax.lax.cond(
            too_high,
            _do_zoom_hi,
            lambda _: jax.lax.cond(neg_curv, _do_zoom_rev, lambda __: (ab_n, fb_n, gb_n), None),
            None,
        )
        done = jnp.logical_or(too_high, jnp.logical_or(wolfe_hit, neg_curv))
        a_out = jnp.where(wolfe_hit, ac, jnp.where(done, a_z, ab_n))
        f_out = jnp.where(wolfe_hit, fc, jnp.where(done, f_z, fb_n))
        g_out = jnp.where(wolfe_hit, gc, jnp.where(done, g_z, gb_n))
        next_ac = jnp.minimum(ac * 3.0, 1e6)
        return (k + jnp.int32(1), ac, fc, dc, next_ac, done, a_out, f_out, g_out)

    res_b = jax.lax.while_loop(_bcond, _bbody, init_b)
    a_fin, f_fin, g_fin = res_b[6], res_b[7], res_b[8]
    # Pure Armijo backtracking fallback if bracket/zoom returned a=0
    def _armijo_fallback(_):
        def _fb_cond(st):
            return jnp.logical_and(st[0] < jnp.int32(32), jnp.logical_not(st[2]))

        def _fb_body(st):
            k, a, _ = st
            fn, gn, _, ok = _eval(a)
            good = jnp.logical_and(ok, fn < f + c1 * a * dg)
            return (k + jnp.int32(1), jnp.where(good, a, 0.5 * a), good)

        _, a_b, ok_b = jax.lax.while_loop(_fb_cond, _fb_body, (jnp.int32(0), a0, jnp.asarray(False)))
        a_use = jnp.where(ok_b, a_b, jnp.asarray(0.0, dtype=jnp.float64))
        f_use, g_use, _, _ = _eval(a_use)
        return jnp.where(ok_b, a_use, 0.0), jnp.where(ok_b, f_use, f), jnp.where(ok_b, g_use, g)

    return jax.lax.cond(a_fin > 0.0, lambda _: (a_fin, f_fin, g_fin), _armijo_fallback, None)


def pure_jax_lbfgs(
    val_and_grad_fn,
    x0,
    maxiter: int = 1000,
    maxcor: int = 50,
    ftol: float = 1e-14,
    gtol: float = 1e-11,
    callback=None,
    callback_every: int = 25,
):
    """Pure functional JIT-compiled L-BFGS optimizer (zero SciPy, zero NumPy)."""
    x0_j = jnp.asarray(x0, dtype=jnp.float64)
    dim = int(x0_j.shape[0])
    m = max(1, int(maxcor))
    max_it = max(1, int(maxiter))
    cb_ev = max(1, int(callback_every)) if callback is not None else max_it

    f0, g0 = jax.jit(val_and_grad_fn)(x0_j)
    S0 = jnp.zeros((m, dim), dtype=jnp.float64)
    Y0 = jnp.zeros((m, dim), dtype=jnp.float64)
    r0 = jnp.zeros((m,), dtype=jnp.float64)

    @jax.jit
    def _run_chunk(state, n_steps):
        # state = (x, f, g, S, Y, rhos, ptr, hlen, H0, nit, status)
        def _cond(st):
            x_c, f_c, g_c, S_c, Y_c, rh_c, ptr_c, hl_c, H0_c, nit_c, status_c, loc_it = st
            return jnp.logical_and(loc_it < n_steps, status_c < 0)

        def _body(st):
            x_c, f_c, g_c, S_c, Y_c, rh_c, ptr_c, hl_c, H0_c, nit_c, _, loc_it = st
            gnorm = jnp.linalg.norm(g_c)
            grad_done = gnorm <= float(gtol)

            # Two-loop L-BFGS recursion
            def _l1_body(i, carry):
                q_c, al_c = carry
                active = i < hl_c
                idx = (ptr_c - 1 - i) % m
                s_i = S_c[idx]
                y_i = Y_c[idx]
                a_i = jnp.where(active, rh_c[idx] * jnp.dot(s_i, q_c), 0.0)
                q_n = jnp.where(active, q_c - a_i * y_i, q_c)
                return q_n, al_c.at[i].set(a_i)

            q_mid, alphas = jax.lax.fori_loop(0, m, _l1_body, (g_c, jnp.zeros((m,), dtype=jnp.float64)))
            r_init = H0_c * q_mid

            def _l2_body(i, r_c):
                j = m - 1 - i
                active = j < hl_c
                idx = (ptr_c - 1 - j) % m
                s_j = S_c[idx]
                y_j = Y_c[idx]
                b_j = rh_c[idx] * jnp.dot(y_j, r_c)
                return jnp.where(active, r_c + s_j * (alphas[j] - b_j), r_c)

            r_fin = jax.lax.fori_loop(0, m, _l2_body, r_init)
            p_cand = -r_fin
            dg_cand = jnp.dot(g_c, p_cand)
            use_steep = jnp.logical_or(jnp.logical_not(jnp.all(jnp.isfinite(p_cand))), dg_cand >= 0.0)
            p_dir = jnp.where(use_steep, -g_c, p_cand)
            dg = jnp.dot(g_c, p_dir)
            init_a = jnp.where(hl_c == 0, jnp.minimum(1.0, 1.0 / jnp.maximum(gnorm, 1.0)), 1.0)

            a_star, f_new, g_new = _strong_wolfe_line_search(val_and_grad_fn, x_c, f_c, g_c, p_dir, dg, init_alpha=init_a)
            ls_failed = a_star <= 0.0
            x_new = x_c + a_star * p_dir
            s_vec = x_new - x_c
            y_vec = g_new - g_c
            ys = jnp.dot(y_vec, s_vec)
            yy = jnp.dot(y_vec, y_vec)
            sn = jnp.linalg.norm(s_vec)
            yn = jnp.linalg.norm(y_vec)
            curv_ok = jnp.logical_and(jnp.logical_not(ls_failed), ys > 1e-14 * sn * yn)

            S_n = jnp.where(curv_ok, S_c.at[ptr_c].set(s_vec), S_c)
            Y_n = jnp.where(curv_ok, Y_c.at[ptr_c].set(y_vec), Y_c)
            rh_n = jnp.where(curv_ok, rh_c.at[ptr_c].set(1.0 / jnp.maximum(ys, 1e-30)), rh_c)
            ptr_n = jnp.where(curv_ok, (ptr_c + jnp.int32(1)) % jnp.int32(m), ptr_c)
            hl_n = jnp.where(curv_ok, jnp.minimum(hl_c + jnp.int32(1), jnp.int32(m)), hl_c)
            H0_n = jnp.where(curv_ok, jnp.clip(ys / jnp.maximum(yy, 1e-30), 1e-12, 1e12), H0_c)

            f_rel_drop = jnp.abs(f_c - f_new) / jnp.maximum(jnp.maximum(jnp.abs(f_c), jnp.abs(f_new)), 1.0)
            ftol_done = jnp.logical_and(jnp.logical_not(ls_failed), f_rel_drop <= float(ftol))

            st_out = jnp.where(
                grad_done, jnp.int32(0),
                jnp.where(ls_failed, jnp.int32(2), jnp.where(ftol_done, jnp.int32(0), jnp.int32(-1))),
            )
            x_out = jnp.where(grad_done, x_c, x_new)
            f_out = jnp.where(grad_done, f_c, f_new)
            g_out = jnp.where(grad_done, g_c, g_new)
            nit_n = jnp.where(jnp.logical_or(grad_done, ls_failed), nit_c, nit_c + jnp.int32(1))
            return (x_out, f_out, g_out, S_n, Y_n, rh_n, ptr_n, hl_n, H0_n, nit_n, st_out, loc_it + jnp.int32(1))

        st0 = state + (jnp.int32(0),)
        res_st = jax.lax.while_loop(_cond, _body, st0)
        return res_st[:-1]

    state = (
        x0_j, f0, g0, S0, Y0, r0,
        jnp.int32(0),
        jnp.int32(0),
        jnp.asarray(1.0, dtype=jnp.float64),
        jnp.int32(0),
        jnp.int32(-1),
    )

    done = 0
    while done < max_it and int(state[10]) < 0:
        step_blk = min(cb_ev, max_it - done)
        state = _run_chunk(state, step_blk)
        done += step_blk
        if callback is not None:
            callback(state[0], float(state[1]), int(state[9]))

    status_val = int(state[10])
    if status_val < 0:
        status_val = 1  # maxiter reached (matches scipy convention)
    return {
        "x": state[0],
        "fun": float(state[1]),
        "nit": int(state[9]),
        "status": status_val,
    }
