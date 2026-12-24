from docc.qant import toolkit_version


def test_toolkit_version():
    version = toolkit_version()
    assert version is not None
    assert version >= (2, 3)
