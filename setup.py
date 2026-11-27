import setuptools

with open("README.md", "r") as fh:
    long_description = fh.read()

setuptools.setup(
    name="multistate_design",
    version="0.1.0",
    author="Martin Floor",
    author_email="martinfloor@gmail.com",
    description="Multi-objective protein sequence optimisation using a genetic algorithm.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    license="GPL-3.0-only",
    url="https://github.com/Martin-Floor/multistate-design",
    packages=setuptools.find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: GNU General Public License v3 (GPLv3)",
        "Operating System :: OS Independent",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
    ],
    # See docs/INSTALL.md for tested Python environments.
    python_requires=">=3.8",
    install_requires=[
        # Imported at package import time; see docs/INSTALL.md for the full survey.
        "numpy",
        "pandas",
        "scipy",
        "biopython",
    ],
    extras_require={
        # Software-test dependencies.
        "tests": ["pytest"],
    },
)
