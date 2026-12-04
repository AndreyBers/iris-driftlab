"""Установка зависимостей и управление сервисами."""
import argparse
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'runtime'
WINDOWS = os.name == 'nt'
BIN = 'Scripts' if WINDOWS else 'bin'
EXE = '.exe' if WINDOWS else ''
ML = ROOT / '.venv' / BIN
AF = ROOT / '.venv-airflow' / BIN
PYTHON = ML / ('python' + EXE)
AIRFLOW = AF / ('airflow' + EXE)
LOGS = BASE / 'logs'
DAG = 'iris_drift_retraining'
COMMANDS = ('install', 'start', 'trigger', 'replay', 'finish', 'export', 'logs', 'test', 'evaluate',
            'install-airflow', 'start-airflow', 'trigger-airflow', 'password')


def environment():
    return dict(os.environ, IRIS_RUNTIME=str(BASE), IRIS_PROJECT=str(ROOT),
                AIRFLOW_HOME=str(BASE / 'airflow'), IRIS_ML_PYTHON=str(PYTHON),
                AIRFLOW__CORE__DAGS_FOLDER=str(ROOT / 'dags'),
                AIRFLOW__CORE__LOAD_EXAMPLES='False', AIRFLOW__CORE__EXECUTOR='SequentialExecutor',
                AIRFLOW__WEBSERVER__WEB_SERVER_HOST='127.0.0.1',
                AIRFLOW__WEBSERVER__WEB_SERVER_PORT='8080',
                AIRFLOW__CORE__DAGS_ARE_PAUSED_AT_CREATION='True',
                PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1',
                OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')


def run(*args):
    subprocess.run([str(x) for x in args], cwd=ROOT, env=environment(), check=True)


def prepare_dirs():
    for folder in (BASE, LOGS, BASE / 'artifacts'):
        folder.mkdir(parents=True, exist_ok=True)


def need_install():
    if not PYTHON.is_file():
        raise RuntimeError('Run: python scripts/manage.py install')


def python_version():
    if sys.version_info[:2] not in ((3, 10), (3, 11)):
        raise RuntimeError('Python 3.10 or 3.11 is required for PyCaret 3.3.2')
    return f'{sys.version_info.major}.{sys.version_info.minor}'


def install():
    # Устанавливаем зависимости в окружение проекта.
    python_version()
    run(sys.executable, '-m', 'venv', ROOT / '.venv')
    run(PYTHON, '-m', 'pip', 'install', '--upgrade', 'pip', 'setuptools<81', 'wheel')
    run(PYTHON, '-m', 'pip', 'install', '-r', 'requirements.txt')
    run(PYTHON, '-m', 'pip', 'check')
    run(PYTHON, '-c', 'from pycaret.classification import ClassificationExperiment; import mlflow, flask; print("Imports OK")')
    if not (ROOT / '.env').exists():
        shutil.copyfile(ROOT / '.env.example', ROOT / '.env')
    print('Installation complete. Run: python scripts/manage.py start')


def airflow_supported():
    if WINDOWS:
        raise RuntimeError('Apache Airflow requires a supported POSIX platform. Use trigger for local execution.')


def need_airflow():
    airflow_supported()
    need_install()
    if not AIRFLOW.is_file():
        raise RuntimeError('Run: python scripts/manage.py install-airflow')


def install_airflow():
    airflow_supported()
    need_install()
    version = python_version()
    constraints = f'https://raw.githubusercontent.com/apache/airflow/constraints-2.10.5/constraints-{version}.txt'
    run(sys.executable, '-m', 'venv', ROOT / '.venv-airflow')
    af_python = AF / ('python' + EXE)
    run(af_python, '-m', 'pip', 'install', 'apache-airflow==2.10.5', '--constraint', constraints)
    run(af_python, '-m', 'pip', 'check')
    run(AIRFLOW, 'db', 'migrate')


def occupied(port):
    with socket.socket() as sock:
        sock.settimeout(1)
        return sock.connect_ex(('127.0.0.1', port)) == 0


def service_commands():
    mlflow = ML / ('mlflow' + EXE)
    server = [mlflow, 'server', '--backend-store-uri', f'sqlite:///{(BASE / "mlflow.sqlite").as_posix()}',
              '--artifacts-destination', (BASE / 'artifacts').as_uri(), '--serve-artifacts', '--host', '127.0.0.1', '--port', '5000']
    if not WINDOWS:
        server += ['--workers', '1']
    return {'mlflow': server, 'flask': [PYTHON, 'app.py']}


def stop_services(children):
    # Завершаем сервисы и их дочерние процессы.
    for proc in reversed(list(children.values())):
        if WINDOWS:
            if proc.poll() is None:
                subprocess.run(['taskkill', '/PID', str(proc.pid), '/T', '/F'],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        else:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    for proc in children.values():
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            if WINDOWS:
                proc.kill()
            else:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            proc.wait()


def initialize_production(children):
    # Ждем готовности MLflow перед регистрацией модели.
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if children['mlflow'].poll() is not None:
            raise RuntimeError(f'MLflow stopped; see {LOGS / "mlflow.log"}')
        try:
            with urlopen('http://127.0.0.1:5000/health', timeout=2) as response:
                if response.status == 200:
                    break
        except OSError:
            pass
        time.sleep(1)
    else:
        raise RuntimeError(f'MLflow is not ready; see {LOGS / "mlflow.log"}')
    print('Initializing Production model...', flush=True)
    ml_command('pipeline.py', 'bootstrap')


def supervise(commands, ports, before_start=None):
    for port in ports:
        if occupied(port):
            raise RuntimeError(f'Port {port} already occupied')
    children = {}
    options = {'creationflags': subprocess.CREATE_NEW_PROCESS_GROUP} if WINDOWS else {'start_new_session': True}
    try:
        for name, args in commands.items():
            if before_start is not None:
                before_start(name, children)
            with (LOGS / f'{name}.log').open('wb') as log:
                children[name] = subprocess.Popen([str(x) for x in args], cwd=ROOT, env=environment(),
                                                  stdout=log, stderr=subprocess.STDOUT, **options)
        print(f'Logs: {LOGS}\nCtrl+C to stop services.', flush=True)
        while True:
            for name, proc in children.items():
                if proc.poll() is not None:
                    raise RuntimeError(f'{name} stopped (exit {proc.returncode}); see {LOGS / (name + ".log")}')
            time.sleep(1)
    finally:
        stop_services(children)


def prepare_service(name, children):
    if name == 'flask':
        initialize_production(children)


def start():
    need_install()
    print('Iris DriftLab: http://localhost:8000\nMLflow: http://localhost:5000', flush=True)
    supervise(service_commands(), (5000, 8000), before_start=prepare_service)


def start_airflow():
    need_airflow()
    print('Airflow: http://localhost:8080 (admin)', flush=True)
    supervise({'airflow': [AIRFLOW, 'standalone']}, (8080,))


def trigger():
    ml_command('pipeline.py', 'run')


def trigger_airflow():
    need_airflow()
    run(AIRFLOW, 'dags', 'unpause', DAG)
    run(AIRFLOW, 'dags', 'trigger', DAG)


def password():
    need_airflow()
    path = BASE / 'airflow' / 'standalone_admin_password.txt'
    if not path.is_file():
        raise RuntimeError('Airflow has not generated the standalone password yet')
    print(path.read_text(encoding='utf-8').strip())


def logs():
    for path in sorted(LOGS.glob('*.log')):
        print(path)
        print('\n'.join(path.read_text(encoding='utf-8', errors='replace').splitlines()[-40:]))


def ml_command(*args):
    need_install()
    run(PYTHON, *args)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=COMMANDS)
    args = parser.parse_args(argv)
    prepare_dirs()
    commands = {'install': install, 'start': start, 'trigger': trigger,
                'replay': lambda: ml_command('scripts/replay.py'), 'finish': lambda: ml_command('pipeline.py', 'finish'),
                'export': lambda: ml_command('scripts/export_report.py'), 'logs': logs,
                'test': lambda: ml_command('-m', 'pytest', '-q'),
                'evaluate': lambda: ml_command('scripts/evaluate.py'),
                'install-airflow': install_airflow, 'start-airflow': start_airflow,
                'trigger-airflow': trigger_airflow, 'password': password}
    try:
        commands[args.command]()
        return 0
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
