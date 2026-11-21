# Data sources

All files were downloaded on 2026-11-21 into `data/raw/`. `data/fetch.sh` refetches them.
`ingest.py` turns them into `data/processed/chunks.jsonl` (committed, so the chunk ids in `eval/` can be
checked by hand) and `data/processed/codes.json` (rebuilt on demand).

| Plan id / index | What | URL | sha256 (first 12) |
|---|---|---|---|
| `medicare` | CMS, *Medicare & You 2027* handbook (128 pp.) | https://www.medicare.gov/publications/10050-medicare-and-you.pdf | `e9b6768279c3` |
| `cms_sample_ppo` | CMS/DOL/Treasury sample completed SBC, "Insurance Company 1: Plan Option 1", PPO, coverage period 01/01/2025-12/31/2025 (accessible format) | https://www.cms.gov/CCIIO/Resources/Forms-Reports-and-Other-Resources/Downloads/Sample-Completed-SBC-Accessible-Format-01-2020.pdf | `863bf56fdf99` |
| `nyship_hmo210` | NYSHIP SBC, Highmark Blue Shield: NY State Employees HMO 210, 1/1/2026-12/31/2026 | https://www.cs.ny.gov/employee-benefits/sbc/pdfs/2026/highmark-bs-sbc-2026.pdf | `6476b327ff34` |
| `njshbp_aetna_hmo10` | NJ State Health Benefits Program SBC, Aetna Select HMO 10, 01/01/2026-12/31/2026 | https://www.nj.gov/www.nj.gov/treasury/pensions/documents/hb/oe2026/sbcs/sbc078.pdf | `d1402fece556` |
| HCPCS | CMS October 2026 Alpha-Numeric HCPCS Level II file (zip; the fixed-width `ANWEB` txt is read in place) | https://www.cms.gov/files/zip/october-2026-alpha-numeric-hcpcs-file.zip | `08c2202fa92c` |
| CARC | ASC X12 Claim Adjustment Reason Codes, public web list (saved HTML, **not committed**) | https://x12.org/codes/claim-adjustment-reason-codes | `9ef461af09c6` |
| RARC | ASC X12 Remittance Advice Remark Codes, public web list (saved HTML, **not committed**) | https://x12.org/codes/remittance-advice-remark-codes | `4c257f90e1d3` |

Notes
- CMS does not publish CARC/RARC as a file; its transmittals point to the X12 lists, so those are used.
  Deactivated codes keep their entry, with the stop date appended.
- HCPCS codes with a termination date keep their entry, with `[terminated YYYY-MM-DD]` appended.
- The NYSHIP SBC's "Excluded Services" bullets are not in the PDF text layer (they come out empty), so that
  plan has no usable exclusions chunk. This is a known extraction gap; no gold question depends on it.
- CMS publishes two older copies of the same sample SBC (2016 and 2020); only one is used, as they
  describe the same plan.
