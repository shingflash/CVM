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
| `metadata.yml` | Title, author, abstract, keywords, category/license fields; TODO items marked |
| `arxiv_endorsement_request.md` | Draft endorsement request if arXiv asks for one |

## Platform checklist

### arXiv
1. Log in at <https://arxiv.org/submit> and start a new submission.
2. Upload `CVM_preprint_v1_en.pdf` (or the source + figures; PDF is simplest for v1).
3. Use title/abstract/author metadata from `metadata.yml`. **Use the short
   `abstract_en` field (≈1,360 characters), not the full paper abstract
   (≈2,600 characters): arXiv's form has an abstract-length limit.**
4. Suggested category: **cs.LG** (primary), cross-list **cs.RO**.
5. Select a license (recommended CC BY 4.0, but the author must choose).
6. A first-time submitter in cs.LG may need **endorsement**. If prompted, use/adapt `arxiv_endorsement_request.md` and ask a colleague/endorser; the endorsement code is then entered in the arXiv submission form.
7. Submit and wait for moderation. arXiv may take a few days.
8. Send the resulting arXiv ID/URL back so it can be added to the repo README.

### ChinaXiv
1. Log in at <https://chinaxiv.org/>.
2. Choose the preprint/预印本 submission flow.
3. Upload `CVM_preprint_v1_zh.pdf`.
4. Use the Chinese title, affiliation, `abstract_zh`, and keywords from `metadata.yml`.
5. Fill license/conflict/funding fields as appropriate.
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
4. Select license (CC BY 4.0 recommended) and fill conflicts/funding.
5. After acceptance, record the Preprints.org DOI/URL.

## Before submitting — items only the author can complete

1. **License choice**: metadata recommends CC BY 4.0; the author must confirm. (The paper PDF does not bake in a license.)
2. **arXiv endorsement**: likely needed for a first submission in cs.LG; check the arXiv form.
3. **Conflicts of interest and funding**: confirm the statements; current paper has none written.
4. **AI-use disclosure**: many platforms/venues require it. A suggested disclosure is in `metadata.yml`; adapt to actual use.
5. **Multiple preprint servers**: before posting to all four, verify each platform's current policy on duplicate/versions and choose a canonical version. A practical pattern is: primary arXiv version + ChinaXiv Chinese version; TechRxiv/Preprints.org as mirrors pointing to the primary. Use the same title/abstract and add "Preprint v1" consistently.
6. **Raw private corpus**: the public repo intentionally does not include the raw chat blocks. The source log has 1,085 sender IDs and 1,114 group IDs; it contains other people's messages. Do not upload raw chat text to a public repository. If the author wants to release a sanitized/synthetic corpus, decide separately.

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
