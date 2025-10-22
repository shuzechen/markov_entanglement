"""Setup file for markov_entanglement package."""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="markov_entanglement",
    version="0.1.0",
    author="shuzechen",
    description="A tool for estimating Markov entanglement",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/shuzechen/markov_entanglement",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.6",
)
