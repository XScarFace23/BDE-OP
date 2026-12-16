"""Run the compiler in a subprocess with a per-model timeout."""
import multiprocessing as mp
import time


class IsolatedWorker:
    def __init__(self, config, stage, target):
        self.ctx = mp.get_context('spawn')
        self.config, self.stage, self.target = config, stage, target
        self.process = self.pipe = None

    def close(self):
        if self.process is not None:
            if self.process.is_alive():
                self.process.terminate()
            self.process.join(timeout=5)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(timeout=5)
            self.process.close()
            self.pipe.close()
            self.process = self.pipe = None

    def receive(self, timeout, heartbeat):
        start = time.monotonic()
        while time.monotonic() - start < timeout:
            if self.pipe.poll(min(.5, max(.001, timeout - (time.monotonic() - start)))):
                try:
                    return self.pipe.recv()
                except EOFError:
                    return 'crashed', 'Worker closed the pipe'
            if not self.process.is_alive():
                return 'crashed', f'Worker exit code {self.process.exitcode}'
            heartbeat(time.monotonic() - start)
        self.close()
        return 'timeout', f'Exceeded {timeout} seconds; worker terminated'

    def run(self, task, timeout, heartbeat=lambda elapsed: None):
        if self.process is None:
            self.pipe, child = self.ctx.Pipe()
            self.process = self.ctx.Process(target=self.target, args=(child, self.config, self.stage))
            self.process.start()
            child.close()
            status, detail = self.receive(180, heartbeat)
            if status != 'ready':
                self.close()
                raise RuntimeError('Worker startup failed: ' + str(detail))
        try:
            self.pipe.send(task)
        except (OSError, EOFError) as exc:
            self.close()
            return 'crashed', repr(exc)
        status, detail = self.receive(timeout, heartbeat)
        if status in {'timeout', 'crashed'}:
            self.close()
        return status, detail
