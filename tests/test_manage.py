"""Проверки команд и управления процессами."""
import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest
from pipeline import run_pipeline

spec = importlib.util.spec_from_file_location('iris_manage', Path(__file__).resolve().parents[1] / 'scripts/manage.py')
manage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(manage)


def test_shared_environment():
    env = manage.environment()
    assert env['IRIS_PROJECT'] == str(manage.ROOT)
    assert env['IRIS_RUNTIME'] == str(manage.BASE)
    assert env['AIRFLOW_HOME'] == str(manage.BASE / 'airflow')
    assert env['IRIS_ML_PYTHON'] == str(manage.PYTHON)
    assert env['AIRFLOW__CORE__DAGS_FOLDER'] == str(manage.ROOT / 'dags')


def test_trigger_and_ml_commands(monkeypatch):
    calls = []
    monkeypatch.setattr(manage, 'need_install', lambda: None)
    monkeypatch.setattr(manage, 'run', lambda *args: calls.append(args))
    manage.trigger()
    manage.ml_command('scripts/replay.py')
    assert calls == [(manage.PYTHON, 'pipeline.py', 'run'), (manage.PYTHON, 'scripts/replay.py')]


def test_airflow_commands(monkeypatch):
    calls = []
    monkeypatch.setattr(manage, 'need_airflow', lambda: None)
    monkeypatch.setattr(manage, 'run', lambda *args: calls.append(args))
    manage.trigger_airflow()
    assert calls == [(manage.AIRFLOW, 'dags', 'unpause', manage.DAG),
                     (manage.AIRFLOW, 'dags', 'trigger', manage.DAG)]


def test_service_commands():
    cmds = manage.service_commands()
    assert set(cmds) == {'mlflow', 'flask'}
    assert cmds['flask'] == [manage.PYTHON, 'app.py']
    assert cmds['mlflow'][0] == manage.ML / ('mlflow' + manage.EXE)
    assert f'sqlite:///{(manage.BASE / "mlflow.sqlite").as_posix()}' in cmds['mlflow']
    assert '--serve-artifacts' in cmds['mlflow']
    assert cmds['mlflow'][cmds['mlflow'].index('--artifacts-destination') + 1] == (manage.BASE / 'artifacts').as_uri()


def test_subprocess_preserves_paths(monkeypatch, tmp_path):
    root = tmp_path / 'folder with spaces'
    monkeypatch.setattr(manage, 'ROOT', root)
    def fake_run(args, **kwargs):
        assert args == [str(root/'python'), 'app.py']
        assert kwargs['cwd'] == root
        assert kwargs['env']['IRIS_PROJECT'] == str(root)
        assert kwargs['check'] is True
    monkeypatch.setattr(manage.subprocess, 'run', fake_run)
    manage.run(root/'python', 'app.py')


def test_native_pipeline():
    calls = []
    def monitor(eligible):
        calls.append('monitor')
        return {'eligible': eligible}
    run_pipeline(lambda: monitor(False), lambda: calls.append('train'), lambda: calls.append('register'))
    assert calls == ['monitor']
    calls.clear()
    run_pipeline(lambda: monitor(True), lambda: calls.append('train'), lambda: calls.append('register'))
    assert calls == ['monitor', 'train', 'register']


def test_windows_without_airflow(monkeypatch):
    monkeypatch.setattr(manage, 'WINDOWS', True)
    assert 'airflow' not in manage.service_commands()
    assert '--workers' not in manage.service_commands()['mlflow']
    with pytest.raises(RuntimeError, match='POSIX'):
        manage.airflow_supported()


@pytest.mark.skipif(sys.platform == 'win32', reason='Проверка POSIX-группы процессов')
def test_stop_service_process():
    proc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True)
    try:
        manage.stop_services({'test': proc})
        assert proc.poll() is not None
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_install_only_python(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(manage, 'ROOT', tmp_path)
    monkeypatch.setattr(manage, 'python_version', lambda: '3.10')
    monkeypatch.setattr(manage, 'run', lambda *args: calls.append(args))
    (tmp_path / '.env.example').write_text('TEST=1', encoding='utf-8')
    manage.install()
    assert calls[0] == (sys.executable, '-m', 'venv', tmp_path / '.venv')
    assert all(call[0] in (sys.executable, manage.PYTHON) for call in calls)
    assert (manage.PYTHON, '-m', 'pip', 'install', '-r', 'requirements.txt') in calls
    assert (tmp_path / '.env').read_text(encoding='utf-8') == 'TEST=1'


def test_windows_stop_process_tree(monkeypatch):
    from unittest.mock import Mock
    proc = Mock(pid=1234)
    proc.poll.return_value = None
    calls = []
    monkeypatch.setattr(manage, 'WINDOWS', True)
    monkeypatch.setattr(manage.subprocess, 'run', lambda args, **kwargs: calls.append(args))
    manage.stop_services({'test': proc})
    assert calls == [['taskkill', '/PID', '1234', '/T', '/F']]
    proc.wait.assert_called_once_with(timeout=10)


def test_production_waits_for_mlflow(monkeypatch):
    from unittest.mock import Mock, MagicMock
    proc = Mock()
    proc.poll.return_value = None
    response = MagicMock()
    response.__enter__.return_value.status = 200
    request = Mock(side_effect=[OSError('not ready'), response])
    calls = []
    monkeypatch.setattr(manage, 'urlopen', request)
    monkeypatch.setattr(manage.time, 'sleep', lambda delay: None)
    monkeypatch.setattr(manage, 'ml_command', lambda *args: calls.append(args))
    manage.initialize_production({'mlflow': proc})
    assert request.call_count == 2
    assert calls == [('pipeline.py', 'bootstrap')]


def test_failed_mlflow_does_not_initialize(monkeypatch):
    from unittest.mock import Mock
    proc = Mock()
    proc.poll.return_value = 1
    command = Mock()
    monkeypatch.setattr(manage, 'ml_command', command)
    with pytest.raises(RuntimeError, match='MLflow stopped'):
        manage.initialize_production({'mlflow': proc})
    command.assert_not_called()


def test_start_initializes_before_flask(monkeypatch, tmp_path):
    from unittest.mock import Mock
    calls = []
    monkeypatch.setattr(manage, 'LOGS', tmp_path)
    monkeypatch.setattr(manage, 'need_install', lambda: None)
    monkeypatch.setattr(manage, 'occupied', lambda port: False)
    monkeypatch.setattr(manage, 'initialize_production', lambda children: calls.append(('bootstrap', tuple(children))))
    monkeypatch.setattr(manage, 'service_commands', lambda: {'mlflow': ['mlflow'], 'flask': ['flask']})
    def launch(args, **kwargs):
        calls.append(tuple(args))
        proc = Mock()
        proc.poll.return_value = None
        return proc
    monkeypatch.setattr(manage.subprocess, 'Popen', launch)
    monkeypatch.setattr(manage, 'stop_services', lambda children: calls.append(('stop', tuple(children))))
    def interrupt(delay):
        raise KeyboardInterrupt
    monkeypatch.setattr(manage.time, 'sleep', interrupt)
    with pytest.raises(KeyboardInterrupt):
        manage.start()
    assert calls == [('mlflow',), ('bootstrap', ('mlflow',)), ('flask',), ('stop', ('mlflow', 'flask'))]


def test_single_requirements():
    assert sorted(p.name for p in manage.ROOT.glob('requirements*.txt')) == ['requirements.txt']
    requirements = (manage.ROOT / 'requirements.txt').read_text(encoding='utf-8').lower()
    for name in ('pycaret', 'mlflow', 'flask', 'pytest', 'python-pptx', 'matplotlib', 'pillow'):
        assert name in requirements
    assert '-r ' not in requirements


def test_windows_artifact_uri(monkeypatch):
    from pathlib import PureWindowsPath
    monkeypatch.setattr(manage, 'WINDOWS', True)
    monkeypatch.setattr(manage, 'BASE', PureWindowsPath('D:/Projects/iris driftlab/runtime'))
    cmd = manage.service_commands()['mlflow']
    assert cmd[cmd.index('--artifacts-destination') + 1] == 'file:///D:/Projects/iris%20driftlab/runtime/artifacts'
