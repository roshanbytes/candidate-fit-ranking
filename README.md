jf1T5baGRArMI7Zq

# Candidate Fit Ranking

Ranks candidates by how well their job titles match a role's keywords, and re-ranks them after a recruiter stars one.

## Background

A talent sourcing company finds candidates for technology clients and searches for each role by keywords. For this dataset, the keywords are "aspiring human resources" or "seeking human resources".

Recruiters check the ranked list by hand and can star a candidate to mark them as ideal for the role. The list is then re-ranked each time a candidate is starred.

## Data

The data was provided by Apziva and is not included in this repository. Personal details were removed. Each row has:

- `id`: unique identifier for each candidate
- `job_title`: job title
- `location`: geographic location
- `connection`: number of connections, with anything over 500 recorded as "500+"
- `fit`: how well the candidate fits the role, as a probability from 0 to 1 (the target to predict), empty in this dataset

## Notebooks

1. `01_eda.ipynb` explores the data and sets what the rankers use: the 52 profiles left after removing repeated rows and a job advertisement, their job titles only, and each keyword as given.
2. `02_tfidf.ipynb` ranks the candidates for each keyword with TF-IDF, which matches the words in each title with the words in the keyword.
3. `03_sbert.ipynb` ranks them with SBERT (all-mpnet-base-v2), which compares each title with the keyword by meaning.
4. `04_rocchio.ipynb` stars the 7th candidate in each SBERT list and re-ranks the list with Rocchio relevance feedback.
5. `05_ranknet.ipynb` re-ranks the same lists with RankNet, trained on pairs that say the star should score higher than each of the 6 candidates above it, and compares the result with Rocchio.

## Results

- With TF-IDF, 21 candidates score 0 for "aspiring human resources" and 20 for "seeking human resources", because their titles share no word with the keyword. Ids 8, 12, and 83, whose titles say "HR" or "CHRO", score 0 for both.
- With SBERT, every candidate scores above 0. The SBERT and TF-IDF lists share 17 of 20 candidates for "aspiring human resources" and 18 of 20 for "seeking human resources". In the SBERT seeking list, 8 of the 20 places go to people who, from reading their titles, already work in HR.
- Starring the 7th candidate moves it to 1st with both Rocchio and RankNet. The aspiring list keeps 19 of its 20 candidates. The seeking list, whose starred title is "Aspiring Human Resources Professional", takes in 7 new candidates, 6 of them with "aspiring" titles. Of the 8 people already working in HR, 5 leave it.
- RankNet learns a star weight, which sets how much a candidate's similarity to the starred title adds to its score: 0.516 in the aspiring list and 0.712 in the seeking list. Rocchio's star weight is 0.75. In both lists, the two methods move the same candidates into and out of the top 20 and differ only in the order inside it.

## Setup

```bash
conda env create -f environment.yml
conda activate candidate-fit-ranking
python -m pip install -e .
```

Then add the dataset as described in [data/raw/README.md](data/raw/README.md), and run the notebooks in `notebooks/` in order. The first SBERT notebook to run downloads the model from Hugging Face.
