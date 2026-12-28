#!/usr/bin/env python
# Created by "Thieu" at 13:24, 25/05/2022 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

from pathlib import Path

from setuptools import find_packages, setup

ROOT = Path(__file__).parent


setup(
    name="deforce",
    version="1.1.0",
    author="Thieu",
    author_email="nguyenthieu2102@gmail.com",
    description="deforce: Derivative-Free Algorithms for Optimizing Cascade Forward Neural Networks",
    long_description=(ROOT / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    keywords=[
        "cascade forward neural networks",
        "derivative-free optimization",
        "deep learning",
        "classification",
        "regression",
        "MEALPY",
        "PyTorch",
        "scikit-learn",
    ],
    url="https://github.com/thieu1995/deforce",
    project_urls={
        "Documentation": "https://deforce.readthedocs.io/",
        "Source Code": "https://github.com/thieu1995/deforce",
        "Bug Tracker": "https://github.com/thieu1995/deforce/issues",
        "Change Log": "https://github.com/thieu1995/deforce/blob/main/ChangeLog.md",
        "Forum": "https://t.me/+fRVCJGuGJg1mNDg1",
    },
    packages=find_packages(exclude=["tests*", "examples*"]),
    include_package_data=True,
    license="GPL-3.0-only",
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Developers",
        "Intended Audience :: Education",
        "Intended Audience :: Information Technology",
        "Intended Audience :: Science/Research",
        "Natural Language :: English",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Programming Language :: Python :: 3.14",
        "Programming Language :: Python :: 3.15",
        "Topic :: System :: Benchmark",
        "Topic :: Scientific/Engineering",
        "Topic :: Scientific/Engineering :: Mathematics",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Information Analysis",
        "Topic :: Scientific/Engineering :: Visualization",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
        "Topic :: Software Development :: Build Tools",
        "Topic :: Software Development :: Libraries",
        "Topic :: Software Development :: Libraries :: Python Modules",
        "Topic :: Utilities",
    ],
    install_requires=[
        "numpy>=1.24.4",
        "scipy>=1.10.1",
        "scikit-learn>=1.2.0",
        "pandas>=1.3.5",
        "mealpy>=3.1.0",
        "permetrics>=2.2.0",
        "torch>=2.0.0",
    ],
    extras_require={
        "dev": ["pytest>=7.0", "pytest-cov>=5", "ruff>=0.9"],
    },
    python_requires=">=3.8",
)
