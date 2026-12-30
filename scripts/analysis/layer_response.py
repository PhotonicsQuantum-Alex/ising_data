"""Classical estimators for zero-field pair interactions. Signed couplings allowed."""
from collections import deque
import numpy as np


def layers(n, u, v, marks):
    """BFS on the nonzero support. Keep the first source maximizing odd cuts."""
    adj = [[] for _ in range(n)]
    for i, j in zip(u, v):
        adj[i].append(j)
        adj[j].append(i)
    best = None
    if not marks or len(marks) % 2 or len(set(marks)) != len(marks):
        raise ValueError("expected distinct even terminals")
    for s in sorted(marks):
        dist = np.full(n, n)
        dist[s] = 0
        todo = deque([s])
        while todo:
            i = todo.popleft()
            for j in adj[i]:
                if dist[j] == n:
                    dist[j] = dist[i] + 1
                    todo.append(j)
        d = max(dist[marks])
        if d == n:
            raise ValueError("separate disconnected components first")
        r = np.minimum(dist, d)
        odd = (np.bincount(r[marks], minlength=d+1)[::-1].cumsum()[::-1][1:] % 2).astype(bool)
        if best is None or odd.sum() > best[1].sum():
            best = r, odd
    return best


def path_sum(n, u, v, j, r, marks):
    """Shortest-path sum. Last layer may include more distant vertices."""
    s, t = sorted(marks)
    a = np.zeros(n)
    a[s] = 1.
    for k in range(r[t]):
        for x, y, weight in zip(u, v, j):
            if r[x] == k and r[y] == k+1:
                a[y] += a[x]*weight
            if r[y] == k and r[x] == k+1:
                a[x] += a[y]*weight
    return a[t]


def estimate(z, u, v, J, marks, beta, normalized=True):
    n = z.shape[1]
    r, odd = layers(n, u, v, marks)
    cuts = np.where(r[u] == r[v], 0, np.maximum(r[u], r[v]))
    # Sum over flips inside the expectation, before subtracting any weights.
    terms = (beta*J[:, None])*(z[:, u]*z[:, v]).T
    h = terms.sum(0)
    obs = z[:, marks].prod(1)
    w0 = np.exp(h)
    internal = terms[cuts == 0].sum(0)
    fields = np.array([terms[cuts == i+1].sum(0) for i in range(len(odd))])
    w = np.exp(internal)*np.cosh(fields).prod(0)
    numerator = w*obs*np.tanh(fields[odd]).prod(0)
    def norm(a):
        return a.mean() if normalized else 1.
    result = dict(raw=(obs*w0).mean()/norm(w0), layer=numerator.mean()/norm(w),
                  ess=w.sum()**2/(w@w), cuts=int(odd.sum()))
    if len(marks) == 2:
        a = path_sum(n, u, v, beta*J, r, marks)
        result['leading'] = a
        result['paths'] = path_sum(n, u, v, np.tanh(beta*J), r, marks)
        # wY minus the degree-d term, retaining precision for weak cuts.
        x = np.abs(fields)
        small = x < .001
        t = x[small]**2
        ls = np.empty_like(x)
        ls[small] = t/6-t*t/180+t**3/2835
        ls[~small] = np.log(np.sinh(x[~small])/x[~small])
        resid = obs*fields.prod(0)*np.expm1(internal+ls.sum(0))
        result['control'] = (a+resid.mean())/norm(w)
        if not np.any(np.isin(u, marks) & np.isin(v, marks)):
            f = np.array([terms[(u == i) | (v == i)].sum(0) for i in marks])
            we = np.exp(h-f.sum(0))*np.cosh(f).prod(0)
            result['ends'] = (we*obs*np.tanh(f).prod(0)).mean()/norm(we)
    else:
        result['control'] = result['layer']
    if not np.isfinite(list(result.values())).all():
        raise ArithmeticError(result)
    return result


def grid(L, signed, seed):
    edges = [(i,i+k) for i in range(L*L) for k in [1,L]
             if i+k < L*L and (k == L or i % L != L-1)]
    u, v = np.array(edges).T
    rng = np.random.default_rng(seed)
    J = rng.uniform(.5,1.5,len(u))
    if signed:
        J *= rng.choice([-1,1],len(u))
    return u, v, J


def transfer(L, u, v, J, beta):
    """Even-subgraph expansion with an L-bit moving boundary. No subtraction of sector masses."""
    n = L*L
    weights = dict(zip(zip(u,v), np.tanh(beta*J.astype(np.longdouble))))
    idx = np.arange(1 << L)
    dp = np.zeros((2,1 << L), dtype=np.longdouble)
    dp[:,0] = 1
    for i in range(n):
        # Carry all unmatched parities at i,...,i+L-1.
        if i % L < L-1:
            dp = dp + weights[i,i+1]*dp[:,idx ^ 3]
        if i in (0,n-1):
            dp[1] = dp[1,idx ^ 1]
        prev = dp
        dp = np.zeros_like(prev)
        dp[:,:1 << (L-1)] = prev[:,::2]
        if i+L < n:
            dp[:,1 << (L-1):] = weights[i,i+L]*prev[:,1::2]
    return float(dp[1,0]/dp[0,0])
