"""Keep PathMMU evaluation running with only the model worker, and recover its last complete row."""
import argparse
from collections import Counter
from contextlib import contextmanager
import ctypes
from datetime import datetime, timezone
from hashlib import sha256
import json
import msvcrt
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

import psutil

from backend.pipeline import FAST_EVAL_LIMITS
from scripts import evaluate_pathmmu

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output' / 'pathmmu' / 'test_tiny'
PREDICTIONS = OUT / 'predictions.jsonl'
EXPECTED = evaluate_pathmmu.EXPECTED['test_tiny']
SAMPLE_IDS = [f'{subset}:{i}' for subset, n in EXPECTED.items() for i in range(n)]
VALID_IDS = set(SAMPLE_IDS)
MODEL_PORT = 18001
MODEL_URL = f'http://127.0.0.1:{MODEL_PORT}'
COMMANDS = {
    'model': ('-m', 'scripts.cached_model_server', '--model', 'models/llava-1.5-7b-hf', '--port', str(MODEL_PORT)),
    'evaluator': ('-m', 'scripts.evaluate_pathmmu', 'data'),
}
POLL_SECONDS = 3


def verify_protocol(split, review, fast, quantization):
    protocol_path = OUT / 'protocol.json'
    if not protocol_path.is_file():
        if PREDICTIONS.exists():
            raise ValueError('Existing predictions lack a protocol record. Choose another --output.')
        return
    protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
    labels = sha256((ROOT / 'data' / 'data.json').read_bytes()).hexdigest()
    model = {'model': 'models/llava-1.5-7b-hf', 'quantization': quantization, 'max_tokens': 384}
    expected = evaluate_pathmmu.build_protocol(split, labels, model, FAST_EVAL_LIMITS if fast else {}, review)
    expected['selected'] = EXPECTED
    expected['sample_ids_sha256'] = sha256('\n'.join(SAMPLE_IDS).encode()).hexdigest()
    if protocol != expected:
        raise ValueError('The checkpoint protocol differs from this code, data or settings. Choose another --output.')


def checkpoint(path=None, *, repair=False):
    path = PREDICTIONS if path is None else path
    if not path.is_file():
        return 0, None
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
            raise RuntimeError('An evaluation supervisor is already running.') from exc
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
    pids = {'model': args.adopt_model, 'evaluator': args.adopt_evaluator}
    if all(pid is None for pid in pids.values()):
        return {}
    if any(pid is None for pid in pids.values()) or len(set(pids.values())) != len(pids):
        raise ValueError('Adoption requires both distinct PIDs.')
    result = {}
    for role, pid in pids.items():
        process = psutil.Process(pid)
        argv = process.cmdline()
        def option(name, default=None):
            return argv[argv.index(name) + 1] if name in argv else default

        if (Path(process.cwd()).resolve() != ROOT or Path(process.exe()) != Path(sys.executable)
                or COMMANDS[role][1] not in argv):
            raise ValueError(f'PID {pid} is not the expected local {role} process.')
        if role == 'model' and (option('--port') != str(MODEL_PORT)
                or option('--quantization', '4bit') != args.quantization):
            raise ValueError(f'PID {pid} has different model settings.')
        if role == 'evaluator' and (option('--split') != args.split
                or (ROOT / option('--output', '.')).resolve() != OUT or '--subset' in argv
                or ('--fast' in argv) != args.fast or option('--review', 'candidate') != args.review):
            raise ValueError(f'PID {pid} has different evaluation settings.')
        result[role] = process
    return result


def read_health():
    with urlopen(f'{MODEL_URL}/health', timeout=2) as response:
        return json.load(response)


def require_free_port():
    if any(connection.status == psutil.CONN_LISTEN and connection.laddr.port == MODEL_PORT
           for connection in psutil.net_connections(kind='tcp') if connection.laddr):
        raise RuntimeError(f'Worker port {MODEL_PORT} is occupied. Use the direct evaluation command with the running worker.')


def sync_checkpoint():
    # An adopted evaluator already has its own handle open. This only flushes it to disk.
    with PREDICTIONS.open('rb+') as handle:
        os.fsync(handle.fileno())


class Supervisor:
    def __init__(self, processes, awake, split, review, fast, quantization):
        self.processes = processes
        self.fast, self.split, self.review = fast, split, review
        self.quantization = quantization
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
        env = {**os.environ, 'PYTHONUTF8': '1'}
        command = [sys.executable, '-u', *COMMANDS[role]]
        if role == 'model':
            command += ['--quantization', self.quantization]
        if role == 'evaluator':
            command += ['--split', self.split, '--review', self.review, '--url', MODEL_URL, '--output', str(OUT)]
            if self.fast:
                command.append('--fast')
        with (OUT / f'{role}.log').open('ab') as log:
            process = subprocess.Popen(command, cwd=ROOT,
                                       stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                       env=env, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW)
        self.children.append(process)
        self.processes[role] = psutil.Process(process.pid)

    def start_stack(self):
        require_free_port()
        self.launch('model')
        deadline = time.monotonic()+240
        while time.monotonic()<deadline:
            if not alive(self.processes.get('model')):
                raise RuntimeError('The worker exited during startup. Check model.log.')
            try:
                model = read_health()
                if str(model.get('status')).startswith('load_failed'):
                    raise RuntimeError(model['status'])
                if model.get('ready'):
                    self.launch('evaluator')
                    return
            except (URLError, TimeoutError):
                pass
            time.sleep(POLL_SECONDS)
        raise RuntimeError('The local model worker did not become ready within four minutes.')

    def stop_stack(self):
        processes = [self.processes.get(role) for role in ('evaluator', 'model')]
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
                print(f'{self.split} complete: {count}/{len(VALID_IDS)}', flush=True)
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
                            if count:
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
                raise RuntimeError(f'Three failures at the same checkpoint. Last failure: {reason}')
            time.sleep(POLL_SECONDS)


def main():
    global OUT, PREDICTIONS, EXPECTED, SAMPLE_IDS, VALID_IDS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='Directory for this run and its checkpoint.')
    parser.add_argument('--split', choices=evaluate_pathmmu.EXPECTED, default='test_tiny')
    parser.add_argument('--review', choices=evaluate_pathmmu.ALL_REVIEWS, default='candidate')
    parser.add_argument('--fast', action='store_true', help='Use shorter text generation for multiple-choice evidence and review.')
    parser.add_argument('--quantization', choices=('4bit', '8bit'), default='4bit')
    parser.add_argument('--adopt-model', type=int)
    parser.add_argument('--adopt-evaluator', type=int)
    args = parser.parse_args()
    OUT = (args.output or ROOT / 'output' / 'pathmmu' / args.split).resolve()
    PREDICTIONS = OUT / 'predictions.jsonl'
    if args.split == 'val':
        samples, _ = evaluate_pathmmu.load_dataset(ROOT / 'data', 'val')
        samples = evaluate_pathmmu.development_sample(ROOT / 'data', samples, 24)
        EXPECTED = dict(Counter(sample['subset'] for sample in samples))
        SAMPLE_IDS = [sample['id'] for sample in samples]
    else:
        EXPECTED = evaluate_pathmmu.EXPECTED[args.split]
        SAMPLE_IDS = [f'{subset}:{i}' for subset, n in EXPECTED.items() for i in range(n)]
    VALID_IDS = set(SAMPLE_IDS)
    OUT.mkdir(parents=True, exist_ok=True)
    with supervisor_lock(), keep_awake() as awake:
        verify_protocol(args.split, args.review, args.fast, args.quantization)
        processes = adopt_processes(args)
        if not processes:
            require_free_port()
        supervisor = Supervisor(processes, awake, args.split, args.review, args.fast, args.quantization)
        print(f'{args.split} recovery active; sleep prevention: {awake}', flush=True)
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
