from pathlib import Path

from setuptools import find_packages, setup

source = "depthml" if any(path.name == "depthml" for path in Path("src").iterdir()) else "DepthML"
packages = find_packages(where="src", include=[source, f"{source}.*"])

setup(
    packages=[package.replace(source, "depthml", 1) for package in packages],
    package_dir={"depthml": f"src/{source}"},
)
