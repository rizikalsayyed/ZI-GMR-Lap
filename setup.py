"""Editable-install setup for the zi_gmr package."""
from setuptools import setup, find_packages

setup(
    name="zi_gmr",
    version="1.0.0",
    description=(
        "Zero-Inflated Gaussian Mixture with Graph-Laplacian Regularization "
        "for Telecommunications Behavioral Data Clustering"
    ),
    author="Rizik Al-Sayyed",
    author_email="r.alsayyed@ju.edu.jo",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.23",
        "pandas>=1.5",
        "scipy>=1.9",
        "scikit-learn>=1.2",
        "pyyaml>=6.0",
        "joblib>=1.2",
    ],
)
