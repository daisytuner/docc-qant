from docc.qant import toolkit_version


def test_toolkit_version():
    version = toolkit_version()
    assert version >= (2, 3)


def test_toolkit_version_env_override(monkeypatch):
    monkeypatch.setenv("DOCC_QANT_TOOLKIT_VERSION", "2.3.1")
    assert toolkit_version() == (2, 3)
