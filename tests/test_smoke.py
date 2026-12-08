import veil


def test_package_imports():
    # If this passes, the project is installed correctly and `import veil` works.
    assert veil.__version__ == "0.1.0"
