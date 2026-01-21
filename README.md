Build set of agent to help with SDLC

1. Create environment

conda env create -f environment.yml
conda activate aiagentcoworkers
copy .env.example .env
python llm.py
