# Commercial use: what this project is, and what it is not

This is a research and portfolio project. This page is not legal advice. It records the
boundaries so that nobody (including a future reader) over-reads what the repository is.

## 1. Code

The code is MIT-licensed. It may be reused, including commercially, with the licence notice kept.

## 2. Data

- The BraTS 2021 data is **not** redistributed here and is **not** covered by the MIT licence.
- It was downloaded from an **unofficial** Kaggle mirror. For any use beyond personal research,
  get the data from the official BraTS / TCIA pages and read the licence and terms there.
  Those terms have not been verified for this document.
- If you use the data, cite all three BraTS papers (see the README, "Data").

## 3. Model weights

Weights trained on BraTS data are derived from that data. They are not committed to this
repository, and the MIT licence does not grant rights to them. Treat any weights as
**research-only** unless the licence of the data you obtained explicitly allows more.

## 4. Intended purpose and regulation

Software that is intended to support diagnosis or treatment decisions is a medical device in the
EU (MDR) and Switzerland (MedDO). Whether something is a medical device depends on its
**intended purpose** as the maker states it, not on the technology. In practice:

| Intended purpose stated by the maker | Status |
|---|---|
| "Research use only", no clinical claims | Not a medical device. This is the status of this repository. |
| Measures or visualises tumour volumes to support a clinician's decision | Medical device software, typically Class IIa or higher. Needs a quality management system, clinical evaluation, CE marking. |
| Anything touching treatment planning | Higher risk class again. |

Software that processes health data for AI purposes may also fall under the EU AI Act.

## 5. What this project cannot claim

- No external validation: it was trained and tested within BraTS 2021 only.
- No testing across scanners, sites or patient populations beyond what BraTS contains.
- No clinical validation, no regulatory review, no cybersecurity or data-protection assessment.
- The demo service (`serve/app.py`) is not hardened for patient data. Do not upload real patient
  scans to it.

## 6. Realistic paths

1. **Portfolio and research (now).** Everything here is fine as it stands.
2. **Research collaboration.** Use the code and the study design with a clinical partner under
   an ethics approval and a data-sharing agreement. Still research use only.
3. **A product.** Would need: data with a commercial licence, external validation on
   the target sites, an intended-purpose statement, a quality management system and a
   conformity assessment. That is a company-scale effort, not a repository change.
