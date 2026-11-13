jf1T5baGRArMI7Zq

# Candidate Fit Ranking

Ranks candidates by how well they fit a role, and re-ranks them each time a reviewer stars one.

## Background

A talent sourcing company finds candidates for technology clients and searches for each role by keywords. For this dataset, the keywords are "aspiring human resources" or "seeking human resources".

Reviewers check the ranked list by hand and can star a candidate to mark them as ideal for the role. The list is then re-ranked each time a candidate is starred.

The project also covers:

- How to show that the ranking improves with each star
- How to filter out candidates who should not be in the list
- Whether one cut-off point can work for other roles without losing strong candidates
- How to automate the process to prevent human bias

## Data

The data was provided by Apziva and is not included in this repository. Personal details were removed. Each row has:

- `id`: unique identifier for each candidate
- `job_title`: job title
- `location`: geographic location
- `connection`: number of connections, with anything over 500 recorded as "500+"
- `fit`: how well the candidate fits the role, as a probability from 0 to 1 (the target to predict)

## Setup

```bash
conda env create -f environment.yml
conda activate candidate-fit-ranking
python -m pip install -e .
```

Then add the dataset as described in [data/raw/README.md](data/raw/README.md).
