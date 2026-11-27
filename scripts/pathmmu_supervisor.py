"""Keep the existing Tiny Test protocol running and recover its last complete row."""
import argparse
from contextlib import contextmanager
import ctypes
from datetime import datetime, timezone
from hashlib import sha256
import json
import msvcrt
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

import psutil

from scripts import evaluate_pathmmu

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output' / 'pathmmu' / 'test_tiny'
PREDICTIONS = OUT / 'predictions.jsonl'
CODE_FILES = ('backend/pipeline.py', 'method/PathCoT_prompt.py', 'scripts/model_server.py',
              'app_server.py', 'scripts/evaluate.py', 'scripts/evaluate_pathmmu.py')
EXPECTED = evaluate_pathmmu.EXPECTED['test_tiny']
VALID_IDS = {f'{subset}:{i}' for subset, n in EXPECTED.items() for i in range(n)}
PORTS = {'model': 8001, 'web': 5000}
COMMANDS = {
    'model': ('-m', 'scripts.cached_model_server', '--model', 'models/llava-1.5-7b-hf', '--quantization', '4bit'),
    'web': ('app_server.py',),
    'evaluator': ('-m', 'scripts.pathmmu_supervisor', '--evaluate-once'),
}
POLL_SECONDS = 3


def verify_protocol():
    protocol = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))
    code = sha256()
    for name in CODE_FILES:
        code.update((ROOT / name).read_bytes())
    labels = sha256((ROOT / 'data' / 'data.json').read_bytes()).hexdigest()
    expected = ('test_tiny', labels, code.hexdigest(), 'models/llava-1.5-7b-hf', '4bit')
    fields = ('split', 'annotations_sha256', 'code_sha256', 'model', 'quantization')
    if tuple(protocol[key] for key in fields) != expected:
        raise ValueError('The checkpoint protocol differs from the current evaluator, data or model.')


def checkpoint(path=PREDICTIONS, *, repair=False):
    raw = path.read_bytes()
    lines = raw.split(b'\n')
    tail = lines.pop()
    incomplete = False
    if tail:
        try:
            json.loads(tail)
        except (UnicodeError, ValueError):
            incomplete = True
        else:
            lines.append(tail)
    ids = [json.loads(line)['id'] for line in lines if line.strip()]
    if len(ids) != len(set(ids)) or not set(ids).issubset(VALID_IDS):
        raise ValueError('Checkpoint contains duplicate or invalid IDs.')
    if tail and repair:
        # Only repair the final fragment, after confirming the committed rows are valid.
        with path.open('r+b') as stream:
            if incomplete:
                stream.truncate(len(raw)-len(tail))
            else:
                stream.seek(0, os.SEEK_END)
                stream.write(b'\n')
                stream.flush()
            os.fsync(stream.fileno())
    return len(ids), (ids[-1] if ids else None)


class DurableStream:
    def __init__(self, stream):
        self.stream = stream

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stream.close()

    def write(self, text):
        return self.stream.write(text)

    def flush(self):
        self.stream.flush()
        os.fsync(self.stream.fileno())


class DurablePath(type(Path())):
    def open(self, mode='r', *args, **kwargs):
        stream = super().open(mode, *args, **kwargs)
        if mode == 'a' and self == PREDICTIONS:
            return DurableStream(stream)
        return stream


def evaluate_once():
    # Use the unmodified scorer and protocol; only make its prediction flush durable.
    evaluate_pathmmu.ROOT = DurablePath(ROOT)
    sys.argv = ['evaluate_pathmmu', str(ROOT / 'data'), '--split', 'test_tiny']
    evaluate_pathmmu.main()


@contextmanager
def supervisor_lock():
    with (OUT / 'supervisor.lock').open('a+b') as handle:
        if handle.tell() == 0:
            handle.write(b'\0')
            handle.flush()
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError('A Tiny Test supervisor is already running.') from exc
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


@contextmanager
def keep_awake():
    set_state = ctypes.windll.kernel32.SetThreadExecutionState
    set_state.argtypes = (ctypes.c_ulong,)
    set_state.restype = ctypes.c_ulong
    continuous = 0x80000000
    held = bool(set_state(continuous | 1))
    try:
        yield held
    finally:
        if held:
            set_state(continuous)


def alive(process):
    return process is not None and process.is_running()


def adopt_processes(args):
    pids = {'model': args.adopt_model, 'web': args.adopt_web, 'evaluator': args.adopt_evaluator}
    if all(pid is None for pid in pids.values()):
        return {}
    if any(pid is None for pid in pids.values()) or len(set(pids.values())) != len(pids):
        raise ValueError('Adoption requires all three distinct PIDs.')
    result = {}
    for role, pid in pids.items():
        process = psutil.Process(pid)
        args = process.cmdline()
        markers = {'model': 'scripts.cached_model_server', 'web': 'app_server.py',
                   'evaluator': 'scripts.evaluate_pathmmu'}
        if (Path(process.cwd()).resolve() != ROOT or Path(process.exe()) != Path(sys.executable)
                or (role == 'web' and not any(Path(arg).name == markers[role] for arg in args))
                or (role != 'web' and markers[role] not in args)
                or (role == 'evaluator' and ('test_tiny' not in args or '--subset' in args))):
            raise ValueError(f'PID {pid} is not the expected local {role} process.')
        result[role] = process
    return result


def read_health(role):
    endpoint = '/health' if role == 'model' else '/api/health'
    with urlopen(f'http://127.0.0.1:{PORTS[role]}{endpoint}', timeout=2) as response:
        return json.load(response)


def require_free_ports():
    for port in PORTS.values():
        try:
            with socket.create_connection(('127.0.0.1', port), timeout=.5):
                raise RuntimeError(f'Port {port} is occupied. Stop the old service or adopt its PID.')
        except ConnectionRefusedError:
            pass


def sync_checkpoint():
    # An adopted evaluator already has its own handle open. This only flushes it to disk.
    with PREDICTIONS.open('rb+') as handle:
        os.fsync(handle.fileno())


class Supervisor:
    def __init__(self, processes, awake):
        self.processes = processes
        self.children = []
        self.awake = awake
        self.restarts = 0
        self.flushed = -1

    def state(self, status, count, last, detail=None):
        data = {'status': status, 'updated_at': datetime.now(timezone.utc).isoformat(),
                'completed': count, 'expected': len(VALID_IDS), 'last': last,
                'sleep_prevention_active': self.awake, 'restarts': self.restarts,
                'supervisor_pid': os.getpid(),
                'process_ids': {role: p.pid for role, p in self.processes.items() if alive(p)}}
        if detail:
            data['detail'] = str(detail)
        scratch = OUT / 'supervisor.tmp'
        scratch.write_text(json.dumps(data, indent=2)+'\n', encoding='utf-8')
        for attempt in range(4):
            try:
                scratch.replace(OUT / 'supervisor.json')
                break
            except PermissionError:
                if attempt == 3:
                    print('Supervisor status file is busy; evaluation continues.', flush=True)
                else:
                    time.sleep(.1)

    def launch(self, role):
        env = {**os.environ, 'PYTHONUTF8': '1', 'PORT': '5000',
               'PATHCOT_MODEL_URL': 'http://127.0.0.1:8001'}
        with (OUT / f'{role}.log').open('ab') as log:
            process = subprocess.Popen([sys.executable, '-u', *COMMANDS[role]], cwd=ROOT,
                                       stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                       env=env, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        self.children.append(process)
        self.processes[role] = psutil.Process(process.pid)

    def start_stack(self):
        require_free_ports()
        self.launch('model')
        self.launch('web')
        deadline = time.monotonic()+240
        while time.monotonic()<deadline:
            if not all(alive(self.processes.get(role)) for role in PORTS):
                raise RuntimeError('A service exited during startup. Check model.log and web.log.')
            try:
                model = read_health('model')
                if str(model.get('status')).startswith('load_failed'):
                    raise RuntimeError(model['status'])
                if model.get('ready') and read_health('web').get('model_ready'):
                    self.launch('evaluator')
                    return
            except (URLError, TimeoutError):
                pass
            time.sleep(POLL_SECONDS)
        raise RuntimeError('The local model and API did not become ready within four minutes.')

    def stop_stack(self):
        processes = [self.processes.get(role) for role in ('evaluator', 'web', 'model')]
        running = []
        for process in processes:
            if alive(process):
                try:
                    process.terminate()
                    running.append(process)
                except psutil.NoSuchProcess:
                    pass
        _, waiting = psutil.wait_procs(running, timeout=5)
        for process in waiting:
            if alive(process):
                process.kill()
        psutil.wait_procs(waiting, timeout=5)
        for child in self.children:
            child.poll()
        self.processes.clear()
        self.children.clear()

    def run(self):
        failure_count = 0
        last_failure = -1
        while True:
            count, last = checkpoint(repair=not alive(self.processes.get('evaluator')))
            if count == len(VALID_IDS) and not alive(self.processes.get('evaluator')):
                self.state('complete', count, last)
                print(f'Tiny Test complete: {count}/{len(VALID_IDS)}', flush=True)
                return

            reason = None
            if not self.processes:
                self.state('starting', count, last)
                try:
                    self.start_stack()
                except (OSError, RuntimeError) as exc:
                    reason = f'Startup failed: {exc}'
            if reason is None:
                while all(alive(self.processes.get(role)) for role in COMMANDS):
                    count, last = checkpoint()
                    if count != self.flushed:
                        try:
                            sync_checkpoint()
                        except PermissionError:
                            # Retry a transient sharing violation without interrupting the evaluator.
                            pass
                        else:
                            self.flushed = count
                            self.state('running', count, last)
                    time.sleep(POLL_SECONDS)
                dead = ', '.join(role for role in COMMANDS if not alive(self.processes.get(role)))
                reason = f'Exited: {dead}'

            self.stop_stack()
            count, last = checkpoint(repair=True)
            if count == len(VALID_IDS):
                continue
            failure_count = (failure_count+1) if count == last_failure else 1
            last_failure = count
            self.restarts += 1
            self.state('recovering', count, last, reason)
            print(f'{reason}. Resuming from {count} saved rows.', flush=True)
            if failure_count >= 3:
                raise RuntimeError('Three failures at the same checkpoint. Check evaluator.log, web.log and model.log.')
            time.sleep(POLL_SECONDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluate-once', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--adopt-model', type=int)
    parser.add_argument('--adopt-web', type=int)
    parser.add_argument('--adopt-evaluator', type=int)
    args = parser.parse_args()
    if args.evaluate_once:
        evaluate_once()
        return
    verify_protocol()
    with supervisor_lock(), keep_awake() as awake:
        processes = adopt_processes(args)
        if not processes:
            require_free_ports()
        supervisor = Supervisor(processes, awake)
        print('Tiny Test recovery active; sleep prevention:', awake, flush=True)
        try:
            supervisor.run()
        except KeyboardInterrupt:
            supervisor.stop_stack()
            count, last = checkpoint(repair=True)
            supervisor.state('stopped', count, last)
            print(f'Stopped by user at {count} saved rows.', flush=True)
        except Exception as exc:
            supervisor.stop_stack()
            try:
                count, last = checkpoint(repair=True)
                supervisor.state('error', count, last, exc)
            finally:
                raise


if __name__ == '__main__':
    main()
