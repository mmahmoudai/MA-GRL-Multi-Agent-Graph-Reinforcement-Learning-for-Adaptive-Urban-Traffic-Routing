# Zenodo Release Instructions

Current repository version: `v1.0.0`

Zenodo mints a DOI after the GitHub repository is connected to Zenodo and a GitHub release is created.

## Steps

1. Push the latest commit to GitHub.
2. In Zenodo, enable GitHub integration for this repository.
3. Create a GitHub release using tag `v1.0.0`.
4. Wait for Zenodo to archive the release and mint a DOI.
5. Copy the minted DOI into:
   - `README.md`
   - `CITATION.cff`
   - the GitHub repository About/description if desired
6. Commit and push the DOI update as a small follow-up commit.

Do not invent a DOI before Zenodo creates one.
