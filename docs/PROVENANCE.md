# Source provenance and validation

- Whole-project code: `code group31(1).zip`, containing the team's final source submission.
- Report: `writeup group31.pdf`, the complete 15-page team report.
- Scope: all three contributors' processing, modeling, evaluation and UI modules are preserved.
- Portfolio README: newly written in English, using the final report as the numerical reference.
- Original submission README is retained as `docs/SETUP.md`, with student IDs removed.
- Student IDs and private email addresses were removed from the report cover; mailto
  annotations were removed from the portfolio copy.
- The Streamlit source's old numerical summary was updated to the final report values
  (overall AUC 0.853/0.676; cross-genre AUC 0.845/0.252). The existing deployed app was not edited.
- Added a minimal application requirements file, ignore rules and a live UI screenshot.
- Added a friendly setup screen when a clone is missing the required data files.
- Validation: all 40 Python modules parsed; fresh-clone setup screen passed; synthetic-data
  smoke checks passed for cosine ranking, exclusion of selected films, duplicate selection
  invariance, empty/unknown inputs and both Streamlit recommendation modes.
- Full experiment retraining/evaluation has not been rerun. Final application data and aggregate
  historical evaluation outputs were recovered from the deployed repository at commit
  `d9accab9ab864b3923a125a1e81d34fbb691e2da`; all core data mappings were checked.
  The original raw crawl and full MovieLens ratings are not bundled. Reported metrics remain historical results.
- Live interface checked 14 December 2026: The Matrix search returned ranked recommendations,
  similarity scores and shared-trope explanations. The map loaded its 22,710-film controls,
  but this browser did not support the WebGL scatter rendering.

Original project methods and contributor attribution are preserved. This portfolio does not
claim sole authorship of the team project or an additional license over collaborators' work.
