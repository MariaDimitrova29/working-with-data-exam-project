# Movie Ratings Analysis

Cross-source analysis of movie ratings, financial scale (budget & ROI), vote volume, release decades, directors/actors, and plot overviews across **IMDb**, **MovieLens**, and **TMDb**.

## Research Hypotheses

- **H1 (Cross-Source Consistency):** IMDb and MovieLens average ratings correlate strongly, though movies with low vote counts exhibit systematic divergence.
- **H2 (Budget & Scale):** The relationship between production budget (`log_budget`) and audience rating is weak and non-linear—higher budgets drive box-office reach and ROI variance, not necessarily critical acclaim.
- **H3 (Genre Effects):** Non-fiction and biographical genres (`News`, `Documentary`, `Biography`) maintain higher median ratings than mainstream commercial genres.
- **H4 (Engagement / Review Volume):** Higher vote counts (`log_numVotes`) are associated with more stable, higher average ratings (visibility/survivorship effect).
- **H5 (Cast & Crew Effects):** Established directors and actors with substantial filmographies exhibit distinct, measurable rating distributions once minimum credit thresholds are enforced.

## Methodology & Workflow

1. **Data Ingestion:** Load IMDb TSV files in chunks filtered to feature films (`titleType == "movie"`), along with MovieLens ratings/links and TMDb metadata.
2. **Cleaning & Integration (`movies_master`):** Filter invalid IDs (`tt0000000`), deduplicate TMDb records, aggregate MovieLens ratings via vote-weighted averages, join to IMDb with cardinality assertions, and engineer `log10` financial/vote features and `roi`.
3. **Data Quality Audit:** Measure coverage and three-source overlap across IMDb, MovieLens, and TMDb to document selection bias.
4. **Exploratory Data Analysis (EDA):** Visualize genres (H3), cross-source agreement (H1), budget quartiles & ROI (H2), decade trends, vote volume & rating divergence (H4), and top directors/actors by cumulative MovieLens ratings (H5).
5. **Statistical Checks & NLP Baseline:** Run Pearson $r$ and Spearman $\rho$ tests for H1, H2, and H4, and build a baseline TF-IDF matrix from plot overviews.
6. **Conclusions & Limitations:** Synthesize evidence-backed takeaways, document selection/temporal biases, and outline leakage-safe next steps for predictive modeling.

## Project Structure

```text
.
├── data/
│   ├── imdb/
│   │   ├── title.basics.tsv
│   │   ├── title.ratings.tsv
│   │   ├── title.principals.tsv
│   │   └── name.basics.tsv
│   ├── movielens/
│   │   ├── links.csv
│   │   └── ratings.csv
│   └── tmdb/
│       └── TMDB_movie_dataset_v11.csv
├── movie_ratings_analysis.ipynb
└── README.md
```

## Requirements

- Python 3.10+ (tested with ipykernel / Jupyter)
- Core packages: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scipy`, `scikit-learn`, `ipython`

Install them directly in your environment:

```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn ipykernel
```

## Data Sources (Kaggle)

Raw datasets are not stored in this repository. Download them from Kaggle and place the files under the paths shown above:

- **IMDb datasets** (`title.basics.tsv`, `title.ratings.tsv`, `title.principals.tsv`, `name.basics.tsv`): https://www.kaggle.com/datasets/moshesham/imdb-non-commercial-datasets
- **MovieLens** (`links.csv`, `ratings.csv`): https://www.kaggle.com/datasets/nabilaryamuzakki/movielens-latest-2026
- **TMDb** (`TMDB_movie_dataset_v11.csv`): https://www.kaggle.com/datasets/asaniczka/tmdb-movies-dataset-2023-930k-movies


## Setup & Reproduction

1. Create a Python environment and install the packages listed under **Requirements**.
2. Place the Kaggle files under `data/imdb`, `data/movielens`, and `data/tmdb`.
3. Open `movie_ratings_analysis.ipynb` and run all cells from top to bottom.

## Data Notes & Cleaning Rules

- **Universe:** IMDb feature films (`titleType == "movie"`), integrated into `movies_master` at `1 row = 1 movie` (`tconst`) via left joins with cardinality assertions.
- **ID & Deduplication:** Filters out placeholder IDs (`tt0000000`) and deduplicates TMDb records by completeness (`vote_count`, `popularity`, `revenue`, `budget`).
- **Financials:** Zero budgets/revenues are mapped to `NaN` before `log10` scaling and ROI calculation.
- **Cast & Crew:** `title.principals.tsv` (filtered to `director`, `actor`, `actress`) and `name.basics.tsv` are joined separately for `H5` to avoid inflating `movies_master`.

## Key Findings

- **Coverage (H1 context):** `67,758` / `702,559` IMDb movies (`9.64%`) overlap all three sources, primarily bounded by MovieLens coverage (`9.66%`).
- **H1 (Cross-Source Consistency):** `r = 0.5562`, `ρ = 0.6060` (`n = 67,797`); median `|IMDb − MovieLens×2| = 0.52`, mean signed gap `-0.10`.
- **H2 (Budget & ROI):** `r = 0.0408`, `ρ = 0.0364` (`n = 23,265`); medians are `6.20` across `Q1–Q3` and `6.40` in `Q4`. In the trimmed ROI subset (`n = 9,719`), `65.7%` are profitable (median ROI `0.79`).
- **H3 (Genres):** Among `24` genres (`n ≥ 500`), `Documentary` (`7.30`), `News` (`7.30`), and `Biography` (`7.00`) lead; `Thriller` (`5.60`), `Sci-Fi` (`5.40`), and `Horror` (`5.00`) trail.
- **H4 (Engagement / Vote Volume):** Median `|IMDb − MovieLens×2|` drops from `1.05` (`Q1`) to `0.24` (`Q4`), while `log_numVotes` correlates slightly negatively with `averageRating` (`r = -0.0733`, `ρ = -0.1238`, `n = 323,244`).
- **H5 (Cast & Crew, `n ≥ 5` films by MovieLens volume):** Top director is **Steven Spielberg** (`0.70M`, `40` films, median `7.35`); top actor is **Tom Hanks** (`0.77M`, `66` films, median `6.80`).
- **NLP Baseline:** TF-IDF matrix of `248,599` documents × `5,000` features (unigrams + bigrams).

## Limitations & Next Steps

- Raw review text is not included; `numVotes` is used as an engagement proxy.
- Keep popularity and vote counts out of features if building pre-release rating predictors (leakage risk).
- Next step: combine TF-IDF features with leakage-safe genre, financial, and cast/crew encodings in regularized regression models (`Ridge` / `ElasticNet`).