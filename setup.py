"""Setup configuration for OpenCrunch."""

from setuptools import setup, find_packages

setup(
    name="opencrunch",
    version="0.1.0",
    description="Context compression toolkit for LLM conversations",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    author="OpenCrunch Contributors",
    license="MIT",
    packages=find_packages(exclude=["tests", "benchmarks"]),
    python_requires=">=3.10",
    install_requires=[],
    extras_require={
        "openai": ["openai>=1.0.0"],
        "anthropic": ["anthropic>=0.20.0"],
        "all": ["openai>=1.0.0", "anthropic>=0.20.0"],
        "dev": ["pytest>=7.0.0"],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Software Development :: Libraries",
    ],
)
