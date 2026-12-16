# How to cite this pipeline

The machine-readable record is `CITATION.cff`. **It contains placeholders that
must be replaced before the code is cited anywhere** — author name, ORCID,
repository URL, and DOI. See "Making it citable" below.

`MANIFEST.sha256` fixes the exact bytes of the code, the raw downloads, and the
released datasets. Until a DOI exists it is the only version identifier this
work has, and it should be deposited alongside the code.

---

## 1. Code and data availability statement

Two variants. Use the first if the code will be public, the second if it will
not. Do not use the second if the target journal requires public deposition —
an increasing number do for computational methods papers.

### Variant A — public deposit (preferred)

> **Code and data availability.** The retrieval, construction, and validation
> scripts, the raw database downloads of 29 July 2026, and both derived
> datasets are available at https://github.com/USER/ecoli-mic-pipeline and
> archived at Zenodo (doi:10.5281/zenodo.XXXXXXX). The pipeline regenerates
> both datasets deterministically from the archived raw sources. A SHA-256
> manifest of all released files is included in the deposit. Analyses were run
> under Python 3.10.10.

### Variant B — available on request

> **Code and data availability.** The retrieval, construction, and validation
> scripts, together with the raw database downloads of 29 July 2026 and both
> derived datasets, are available from the corresponding author on reasonable
> request. The pipeline regenerates both datasets deterministically from the
> archived raw sources; a SHA-256 manifest fixing the released files is
> distributed with the code. Analyses were run under Python 3.10.10.

The underlying databases must be cited separately and in their own right —
this pipeline is a derivative work over DBAASP, dbAMP 3.0, and DRAMP 3.0, and
citing only the pipeline would strand the primary curation effort. Stub
references for all three are in `CITATION.cff`; verify author lists, volumes,
and pages against the journals before submission, as they are not filled in.

## 2. Software citation

Replace the placeholders first.

### BibTeX

```bibtex
@software{LASTNAME_ecoli_mic_pipeline_2026,
  author    = {LASTNAME, Firstname},
  title     = {{E. coli MIC pipeline: a reproducible parser for antimicrobial
               peptide MIC values from DBAASP, dbAMP and DRAMP}},
  year      = {2026},
  version   = {1.0.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.XXXXXXX},
  url       = {https://github.com/USER/ecoli-mic-pipeline}
}
```

### Plain text

> LASTNAME, F. (2026). *E. coli MIC pipeline: a reproducible parser for
> antimicrobial peptide MIC values from DBAASP, dbAMP and DRAMP* (Version
> 1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.XXXXXXX

### In-text

> MIC values were assembled using the E. coli MIC pipeline v1.0.0
> (LASTNAME, 2026).

## 3. Making it citable

The directory is not under version control, so there is currently no version
to cite and no guarantee the files are the ones any given result came from.
Steps, in order:

```bash
cd /scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_pipeline

git init
printf '__pycache__/\n*.swp\nraw/_dbaasp_cards/\n*.part\n' > .gitignore
git add -A
git commit -m "E. coli MIC pipeline v1.0.0"
git tag -a v1.0.0 -m "Datasets as reported: 7,222 uncensored / 10,415 censored sequences"
```

Then, to obtain the DOI:

1. Push to GitHub (this publishes the code — confirm that is intended, and
   check whether any collaborator or your PI needs to sign off first).
2. Link the repository at https://zenodo.org/account/settings/github/ and
   enable it.
3. Cut a GitHub release from tag `v1.0.0`. Zenodo mints a DOI automatically
   and reads `CITATION.cff` for the metadata.
4. Put the resulting DOI back into `CITATION.cff`, this file, and the
   availability statement in `METHODS.md`.

Zenodo issues both a version DOI and a concept DOI that always resolves to the
latest version. Cite the **version** DOI in a paper, so the reference points at
the code that produced the reported numbers.

A note on size: `raw/` is ~29 MB and `out/` ~4.8 MB, which is fine for both
GitHub and Zenodo's 50 GB limit. Committing the raw downloads is worth it here
— DRAMP and dbAMP are served from hosts that have already moved once
(`fetch_sources.py:11-12` records the dbAMP host change), so the archived copy
may outlive the upstream URL.

## 4. Licence

`CITATION.cff` currently declares MIT, which is a placeholder chosen because it
is the least restrictive common default. Confirm it — University of Maryland
policy and any grant terms may constrain the choice, and the licence should
also be compatible with the redistribution terms of DBAASP, dbAMP, and DRAMP if
you commit `raw/` as suggested above. Check each database's terms of use before
redistributing their downloads.

## 5. Disclosure of AI assistance

These scripts were written with Claude (Anthropic). Many journals now require
that generative-AI use in producing a manuscript, including its code, be
disclosed; policies vary and some require it only for prose. AI tools cannot be
listed as authors under any major publisher's policy, and you remain
responsible for the correctness of the code. Check the target journal's policy
and, if disclosure is required, a sentence in the acknowledgements of the form
"code for data retrieval and curation was drafted with assistance from Claude
(Anthropic) and reviewed and validated by the authors" is the usual form.

The validation suite in `validate.py` is what substantiates the second half of
that sentence, so it is worth keeping the assertion suite in the deposit rather
than treating it as scaffolding.
