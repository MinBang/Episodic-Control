import pytest


@pytest.fixture(autouse=True)
def isolated_user_data(tmp_path, monkeypatch):
    """Tests never read or write the real runs, models or settings."""
    monkeypatch.setenv('EPISODIC_RUNS_ROOT', str(tmp_path / 'runs_root'))
    monkeypatch.setenv('EPISODIC_MODELS_ROOT', str(tmp_path / 'models_root'))
    monkeypatch.setenv('EPISODIC_SETTINGS_DIR', str(tmp_path / 'settings'))
