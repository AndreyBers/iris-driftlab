"""Проверка начальной модели в локальном реестре."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_bootstrap_real_registry(tmp_path):
    pytest.importorskip('mlflow')
    root = Path(__file__).resolve().parents[1]
    uri = f'sqlite:///{(tmp_path / "registry.sqlite").as_posix()}'
    env = dict(os.environ, PYTHONPATH=str(root), IRIS_RUNTIME=str(tmp_path / 'runtime'),
               MLFLOW_TRACKING_URI=uri, MLFLOW_REGISTRY_URI=uri,
               IRIS_MODEL_NAME='iris-test-bootstrap')
    code = '''
from config import LOCK, state
from iris_ml.registry import bootstrap, stage, load_model, client, NAME
from iris_ml.data import data_splits, FEATURES
with LOCK:
    first = bootstrap()
    second = bootstrap()
assert first == second == str(stage('Production').version)
assert len(client.search_model_versions(f"name='{NAME}'")) == 1
assert state()['production'] == first
model = load_model(first)
assert len(model.predict(data_splits()['validation'][FEATURES])) == 24
'''
    subprocess.run([sys.executable, '-c', code], cwd=tmp_path, env=env, check=True, timeout=180)
