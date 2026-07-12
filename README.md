# Enterprise Document Intelligence — Vol.1 notebooks

Runnable, **code-only** companions to the *Enterprise Document Intelligence*
article series on Towards Data Science. Each notebook runs one article's pipeline
end to end. The explanations, the diagrams and the *why* live in the article;
here you just run the code.

**Read the series:** [all articles by Angela Shi](https://towardsdatascience.com/author/angela-shi/)

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows
source .venv/bin/activate     # macOS / Linux
pip install -e .
cp .env.example .env          # then fill in API_KEY / BASE_URL / MODEL_CHAT
```

The notebooks import the bundled `lib/` package (a slice of the production code)
and read sample documents from `data/`. Open any notebook and run all cells.

## Notebooks

- `notebooks/02_2_rerankers.ipynb`
- `notebooks/05_5_easyocr_parsing.ipynb`
- `notebooks/06_A_thesis.ipynb`
- `notebooks/06_B_extraction.ipynb`
- `notebooks/06_C_dispatch.ipynb`
- `notebooks/06_question_parsing.ipynb`
- `notebooks/07_A_filtering.ipynb`
- `notebooks/07_B_detection.ipynb`
- `notebooks/07_C_arbiter.ipynb`
- `notebooks/07_retrieval.ipynb`
- `notebooks/08_A_contract.ipynb`
- `notebooks/08_B_prompt.ipynb`
- `notebooks/08_C_validation.ipynb`
- `notebooks/08_generation.ipynb`
- `notebooks/09_upgrading_mini_rag.ipynb`

Every section in a notebook links back to the matching section of the published
article. To understand a step, read the article.

## Get the complete package

These notebooks are a runnable **slice**: code-only companions to the articles
published so far. To get the **complete package** — every article's full prose
notebook plus the whole production `docintel` codebase (all four bricks, the
dispatcher, the schemas, the pre-built corpus) — buy it on the Ko-fi shop:

**https://ko-fi.com/angelashi/shop**

You get the complete notebooks and the complete source, updated as new articles
ship.

## License

Proprietary. Personal, educational use only (read it, run it locally alongside
the articles). No redistribution or commercial use without written permission.
See `LICENSE`.
