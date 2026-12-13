# Learning Footprints

[Learning in Language Models Is Interpretable](https://chenjianhuii.github.io/LearningFootprints/) is an interactive research article. The accompanying [Learning Units explorer](https://chenjianhuii.github.io/LearningFootprints/explorer.html) covers all 256 ICA units.

## Read locally

Serve the static directory from the repository root.

```sh
python -m http.server 8000 --directory docs
```

Visit [the article](http://localhost:8000/), [the figure guide](http://localhost:8000/article/data.html) or [the explorer](http://localhost:8000/explorer.html#axes/004). The site works under a repository subpath. It uses local fonts, data and video. JavaScript fetches the JSON and binary files over HTTP.

GitHub Pages can serve the checked-in `docs/` folder directly from the main branch. No build step or model server is required. Old bookmarks such as `#axes/004` and `#tokens/scan/99570` open the explorer.

## Data

The [figure guide](docs/article/data.html) documents the JSON files and measurement conventions. The original model archives are separate from this repository. When they are available, rebuild the article data with Python, NumPy, SciPy and CPU PyTorch.

```sh
OPENBLAS_NUM_THREADS=6 python tools/build_article.py ../math_learning_profiles/results
OPENBLAS_NUM_THREADS=6 python tools/check_repeatability.py ../math_learning_profiles/results
OPENBLAS_NUM_THREADS=6 python tools/compare_directions.py ../math_learning_profiles/results
```

The opening figure uses 100 precomputed greedy continuations. The export step reads the complete runs and fixed random controls under `../math_learning_profiles/audits/opening/` and checks that every continuation reached the end-of-text token. The [figure guide](docs/article/data.html#steering) describes how examples were selected.

The direction comparison also imports the original analysis modules from the parent of the results directory. It uses the archived rank-256 ICA fit to match the explorer. The scripts verify the experimental panels, repeat the reference and observation budget analysis, check coverage on the measured test matrix, and repeat the half fits with shared and separate predictors. They leave the existing explorer data unchanged. The site ships with all exported data already in place. The third-party font licenses are in [docs/assets](docs/assets). The expandable derivations use [KaTeX 0.16.22](docs/assets/katex/LICENSE.txt), bundled locally with WOFF2 fonts for offline reading.

## Browser checks

With the Python Playwright package and its Chromium browser installed, run `python tools/test_site.py`. The test starts a temporary local server under a project subpath and exercises the desktop and mobile article, the figure guide, the SVG animation and the explorer.

## Offline edition

Run `python tools/package_offline.py ../LearningFootprints-offline` with a new output folder. It creates the folder and a ZIP alongside it. Extract the ZIP before opening `index.html`. The offline edition loads all charts, fonts, video and explorer data directly from disk. External papers and the GitHub link still require an internet connection.
