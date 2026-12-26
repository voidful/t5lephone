from setuptools import setup, find_packages

with open('requirements.txt') as f:
    required = f.read().splitlines()

setup(
    name='telephone',
    version='0.0.5',
    description='English phoneme conversion and T5 span-corruption examples',
    url='https://github.com/voidful/t5lephone',
    author='Voidful',
    author_email='voidful.stack@gmail.com',
    long_description=open("README.md", encoding="utf8").read(),
    long_description_content_type="text/markdown",
    classifiers=[
        'Development Status :: 4 - Beta',
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: Apache Software License",
        'Programming Language :: Python :: 3'
    ],
    license="",
    keywords='',
    packages=find_packages(),
    install_requires=required,
    extras_require={
        "speech": ["torch>=2.6", "transformers>=4.50,<6"],
        "train": ["torch>=2.6", "transformers>=4.50,<6", "accelerate>=1.3,<2"],
    },
    python_requires=">=3.9",
    zip_safe=False,
)
