from setuptools import setup, find_packages

setup(
    name='ensembleai',
    version='1.4.0',
    description='A Python package for AI-MultiModal MultiAgents methods and tools.',
    long_description=open('README.md', encoding='utf-8').read(),
    long_description_content_type='text/markdown',
    url='https://github.com/BlankHead2004/EnsembleAI',
    author='Shreyas Jain, Prakhar Jain, Kushagra Jain',
    author_email='shreyasjain.feb@gmail.com, prakharjain2004@gmail.com, kushagrajain.feb@gmail.com',
    license='MIT',
    packages=find_packages(exclude=['tests', 'tests.*']),
    install_requires=[
        'groq>=0.9,<2',
        'wikipedia-api>=0.6,<1',
        'youtube_transcript_api>=1.0,<2',
        'pypdf>=4,<7',
        'faiss-cpu>=1.7,<2',
        'langchain-community>=0.3,<1',
        'langchain-huggingface>=0.1,<2',
        'langchain-text-splitters>=0.3,<2',
        'requests>=2.28,<3',
        'beautifulsoup4>=4.11,<5',
        'pandas>=1.5',
        'google-api-python-client>=2,<3',
        'sentence-transformers>=2.2,<7'
    ],
    classifiers=[
        'Development Status :: 3 - Alpha',
        'Intended Audience :: Developers',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'Programming Language :: Python :: 3.12',
        'Programming Language :: Python :: 3.13',
    ],
    python_requires='>=3.10',
    entry_points={
        'console_scripts': [
            'ensembleai=ensembleai.cli:console_main',
        ],
    },
)
