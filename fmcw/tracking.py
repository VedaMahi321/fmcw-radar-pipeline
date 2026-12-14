"""Point clustering and a constant-velocity Kalman tracker in x-y.

State s = [x, y, vx, vy],  s_k = F s_{k-1} + w,  z = H s + n
F = [[I, dt I], [0, I]],  Q from white-acceleration model, H = [I 0].
Association: nearest track within a Mahalanobis gate (chi-square, 2 dof).
"""
import numpy as np


def cluster_points(pts, eps=1.5):
    """Greedy single-link clustering in x-y; returns cluster centroids."""
    left = list(range(len(pts)))
    out = []
    while left:
        group = [left.pop(0)]
        changed = True
        while changed:
            changed = False
            for i in left[:]:
                if any(np.hypot(pts[i]["x"] - pts[j]["x"], pts[i]["y"] - pts[j]["y"]) < eps
                       for j in group):
                    group.append(i); left.remove(i); changed = True
        xs = np.array([[pts[i]["x"], pts[i]["y"]] for i in group])
        out.append(xs.mean(axis=0))
    return out


class Tracker:
    def __init__(self, dt, q=1.0, r=0.5, gate=9.21, confirm=3, max_miss=3):
        self.dt, self.gate, self.confirm, self.max_miss = dt, gate, confirm, max_miss
        self.F = np.eye(4); self.F[0, 2] = self.F[1, 3] = dt
        G = np.array([[dt ** 2 / 2, 0], [0, dt ** 2 / 2], [dt, 0], [0, dt]])
        self.Q = q * G @ G.T
        self.H = np.hstack([np.eye(2), np.zeros((2, 2))])
        self.R = r ** 2 * np.eye(2)
        self.tracks = []
        self._next = 0

    def step(self, zs):
        for t in self.tracks:
            t["s"] = self.F @ t["s"]; t["P"] = self.F @ t["P"] @ self.F.T + self.Q
        used = set()
        for t in self.tracks:
            S = self.H @ t["P"] @ self.H.T + self.R
            Si = np.linalg.inv(S)
            best, bd = None, self.gate
            for i, z in enumerate(zs):
                if i in used:
                    continue
                y = z - self.H @ t["s"]
                d = y @ Si @ y
                if d < bd:
                    best, bd = i, d
            if best is None:
                t["miss"] += 1
                continue
            used.add(best)
            y = zs[best] - self.H @ t["s"]
            K = t["P"] @ self.H.T @ Si
            t["s"] = t["s"] + K @ y
            t["P"] = (np.eye(4) - K @ self.H) @ t["P"]
            t["hits"] += 1; t["miss"] = 0
        self.tracks = [t for t in self.tracks if t["miss"] <= self.max_miss]
        for i, z in enumerate(zs):
            if i not in used:
                P = np.diag([self.R[0, 0], self.R[1, 1], 25.0, 25.0])
                self.tracks.append(dict(id=self._next, s=np.r_[z, 0, 0], P=P, hits=1, miss=0))
                self._next += 1
        return [t for t in self.tracks if t["hits"] >= self.confirm]
