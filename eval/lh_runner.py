"""Execute lemke_howson(A, B) dans un PROCESSUS separe, avec un delai maximal.
Un thread ne peut pas etre arrete (il continue a tourner et ralentit tout) ; un processus, si :
au-dela du delai on le tue et on en relance un propre."""
import multiprocessing as mp


def _worker(conn):
    from solvers.lemke_howson import lemke_howson as lh
    conn.send("ready")
    while True:
        msg = conn.recv()
        if msg is None:
            break
        A, B = msg
        try:
            r = lh(A, B)
        except Exception:
            r = None
        conn.send(r)


class LHRunner:
    def __init__(self, timeout=3.0, ctx=None):
        self.timeout = timeout
        self.ctx = ctx or mp.get_context()
        self._start()

    def _start(self):
        self.conn, child = self.ctx.Pipe()
        self.proc = self.ctx.Process(target=_worker, args=(child,), daemon=True)
        self.proc.start()
        if self.conn.poll(120):          # attend que le processus ait fini ses imports
            self.conn.recv()

    def solve(self, A, B):
        """-> (resultat (x, y) ou None, delai_depasse)"""
        self.conn.send((A, B))
        if self.conn.poll(self.timeout):
            return self.conn.recv(), False
        self.proc.terminate(); self.proc.join()
        self._start()
        return None, True

    def close(self):
        try:
            self.conn.send(None)
        except Exception:
            pass
        self.proc.join(2)
        if self.proc.is_alive():
            self.proc.terminate()