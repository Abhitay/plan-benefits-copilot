#!/bin/sh
# Re-download the raw sources into data/raw. The X12 code pages are not committed (X12 owns the lists);
# the government PDFs/zip are committed but can be refetched. CMS reuses the Medicare & You URL every
# year, so a refetch may give a newer edition: compare against the sha256 values in SOURCES.md.
set -e
cd "$(dirname "$0")/raw"
UA="Mozilla/5.0 (Macintosh) AppleWebKit/537.36 Chrome/120 Safari/537.36"
get() { [ -s "$2" ] || curl -fsSL -A "$UA" -o "$2" "$1"; }
get https://www.medicare.gov/publications/10050-medicare-and-you.pdf 10050-medicare-and-you.pdf
get https://www.cms.gov/CCIIO/Resources/Forms-Reports-and-Other-Resources/Downloads/Sample-Completed-SBC-Accessible-Format-01-2020.pdf Sample-Completed-SBC-Accessible-Format-01-2020.pdf
get https://www.cs.ny.gov/employee-benefits/sbc/pdfs/2026/highmark-bs-sbc-2026.pdf nyship-highmark-hmo-sbc-2026.pdf
get https://www.nj.gov/www.nj.gov/treasury/pensions/documents/hb/oe2026/sbcs/sbc078.pdf njshbp-sbc078-2026.pdf
get https://www.cms.gov/files/zip/october-2026-alpha-numeric-hcpcs-file.zip hcpcs_oct2026.zip
get https://x12.org/codes/claim-adjustment-reason-codes x12_carc.html
get https://x12.org/codes/remittance-advice-remark-codes x12_rarc.html
shasum -a 256 *
