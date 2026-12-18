# CVM Preprint v1 — submission package

Author: **Wanqing Xiong (熊万清)**, Gandong University, Fuzhou, Jiangxi, China  
Email: 2571341282@qq.com  
Version: **Preprint v1, 2026-12-18** (not peer-reviewed)  
Repository: <https://github.com/shingflash/CVM>

> I cannot log into the author's arXiv / ChinaXiv / IEEE TechRxiv / Preprints.org accounts or sign their author agreements. These packages are prepared so the author can submit with minimal copy/paste. **Do not treat this as already submitted.**

## Files

| File | Purpose |
|---|---|
| `CVM_preprint_v1_en.pdf` | English 15-page preprint; use for arXiv, IEEE TechRxiv, Preprints.org |
| `CVM_preprint_v1_zh.pdf` | Chinese 14-page preprint; use for ChinaXiv |
| `../paper/CVM_preprint_v1_en.md` | English source with figures |
| `../paper/CVM_preprint_v1_zh.md` | Chinese source with figures |
| `metadata.yml` | Title, author, abstract, keywords, category, and confirmed declarations |
| `arxiv_endorsement_request.md` | Draft endorsement request if arXiv asks for one |

## Platform checklist

### arXiv
1. Log in at <https://arxiv.org/submit> and start a new submission.
2. Upload `CVM_preprint_v1_en.pdf` (or the source + figures; PDF is simplest for v1).
3. Use title/abstract/author metadata from `metadata.yml`. **Use the short
   `abstract_en` field (≈1,360 characters), not the full paper abstract
   (≈2,600 characters): arXiv's form has an abstract-length limit.**
4. Suggested category: **cs.LG** (primary), cross-list **cs.RO**.
5. Select **CC BY 4.0**.
6. A first-time submitter may see: **"You are not endorsed for this archive"** (archive: cs). Click the **request endorsement** link, find an eligible endorser, and use/adapt `arxiv_endorsement_request.md`. The account is `wanqingxiong`; the primary category is cs.LG and the archive is cs. Wait for the endorsement before continuing.
7. Submit and wait for moderation. arXiv may take a few days.
8. Send the resulting arXiv ID/URL back so it can be added to the repo README.

### ChinaXiv
1. Log in at <https://chinaxiv.org/>.
2. Choose the preprint/预印本 submission flow.
3. Upload `CVM_preprint_v1_zh.pdf`.
4. Use the Chinese title, affiliation, `abstract_zh`, and keywords from `metadata.yml`.
5. Fill license/conflict/funding fields: CC BY 4.0, no funding, no competing interests.
6. After acceptance, record the ChinaXiv ID/URL.

### IEEE TechRxiv
1. Log in at <https://www.techrxiv.org/> (an IEEE account is normally needed).
2. Upload `CVM_preprint_v1_en.pdf` and enter metadata from `metadata.yml`.
3. Check the platform's current policies on prior postings/versions and author responsibilities.
4. After acceptance, record the TechRxiv DOI/URL.

### Preprints.org
1. Log in at <https://www.preprints.org/>.
2. Start a preprint submission in the computer science/AI area.
3. Upload `CVM_preprint_v1_en.pdf` and enter metadata.
4. Select CC BY 4.0 and fill conflicts/funding as declared.
5. After acceptance, record the Preprints.org DOI/URL.

## Before submitting — still requires the author

1. **Author declarations (confirmed and already written in the papers and metadata)**:
   license **CC BY 4.0**; **no specific funding**; **no competing interests**;
   **AI-use disclosure** (AI tools used extensively; AI tools are not authors and
   cannot take responsibility; the human author takes full responsibility).
   Select the matching options in each platform form.
2. **arXiv endorsement**: the account is currently not endorsed for the cs archive. This is a new-submitter requirement, not a review of the paper; ask an eligible endorser or use another platform first.
3. **Multiple preprint servers**: before posting to all four, verify each platform's current policy on duplicate/versions and choose a canonical version. A practical pattern is: primary arXiv version + ChinaXiv Chinese version; TechRxiv/Preprints.org as mirrors pointing to the primary. Use the same title/abstract and add "Preprint v1" consistently.
4. **Raw private corpus**: the public repo intentionally does not include the raw chat blocks. The source log has 1,085 sender IDs and 1,114 group IDs; it contains other people's messages. Do not upload raw chat text to a public repository. If the author wants to release a sanitized/synthetic corpus, decide separately.

## After acceptance

Please send back:
- arXiv ID and URL;
- ChinaXiv ID/URL;
- TechRxiv DOI/URL;
- Preprints.org DOI/URL.

Then update the repository README with the links/DOIs and, if desired, make a GitHub release tagged `preprint-v1`.

## Page counts

Generated on 2026-12-18 with `python paper/make_pdfs.py`:
- English: 15 pages.
- Chinese: 14 pages.
