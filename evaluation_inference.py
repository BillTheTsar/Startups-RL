"""Serve frozen neural models from the coordinator's GPU during parallel games."""

from collections import defaultdict
from multiprocessing.connection import wait
from threading import Event, Thread


class InferenceService:
    """One connection per game worker, with at most one outstanding decision each."""

    def __init__(self, context, workers, networks):
        self.networks = networks
        pipes = [context.Pipe() for _ in range(workers)]
        self.servers, self.clients = zip(*pipes)
        self.next_client = context.Value("i", 0)
        self.stopping = Event()
        self.thread = Thread(target=self._serve, name="evaluation-inference", daemon=True)

    def __enter__(self):
        self.thread.start()
        return self.clients, self.next_client

    def __exit__(self, *_):
        self.stopping.set()
        self.thread.join()
        for connection in (*self.servers, *self.clients):
            connection.close()

    def _serve(self):
        import torch

        try:
            with torch.inference_mode():
                while not self.stopping.is_set():
                    groups = defaultdict(list)
                    for conn in wait(self.servers, timeout=0.05):
                        key, encoded = conn.recv()
                        groups[key].append((conn, encoded))
                    for key, requests in groups.items():
                        try:
                            model = self.networks[key]
                            parameter = next(model.parameters())
                            batch = torch.tensor([obs for _, obs in requests],
                                                 device=parameter.device, dtype=parameter.dtype)
                            predictions = model(batch).cpu().tolist()
                        except Exception as error:
                            for conn, _ in requests:
                                conn.send((False, f"{type(error).__name__}: {error}"))
                        else:
                            for (conn, _), values in zip(requests, predictions):
                                conn.send((True, values))
        finally:
            # A failed service must also release workers blocked on recv().
            for conn in self.servers:
                conn.close()
