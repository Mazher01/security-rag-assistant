"""Download public security-framework documents for the RAG assistant.

All sources are free, public, US-government or open publications.
Run: python scripts/download_frameworks.py

If a download fails (network/allowlist), download the PDF manually in a browser
and drop it into data/documents/ - the ingest step works with whatever is there.
"""
import urllib.request
from pathlib import Path

DOCS_DIR = Path(__file__).resolve().parents[1] / "data" / "documents"

# Public, freely-redistributable security framework PDFs
SOURCES = {
    "NIST_SP_800-63B_Digital_Identity.pdf":
        "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-63b.pdf",
    "NIST_SP_800-61r2_Incident_Handling.pdf":
        "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-61r2.pdf",
    "NIST_SP_800-53r5_Security_Controls.pdf":
        "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-53r5.pdf",
    "NIST_Cybersecurity_Framework_2.0.pdf":
        "https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.29.pdf",
}


def download():
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "Mozilla/5.0 (security-rag-assistant)"}
    for filename, url in SOURCES.items():
        dest = DOCS_DIR / filename
        if dest.exists():
            print(f"Already have {filename}")
            continue
        print(f"Downloading {filename} ...")
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                dest.write_bytes(resp.read())
            print(f"  saved ({dest.stat().st_size // 1024} KB)")
        except Exception as e:
            print(f"  FAILED: {e}")
            print(f"  Download manually from: {url}")
            print(f"  and place it in: {DOCS_DIR}")

    print(f"\nDocuments are in {DOCS_DIR}")
    print("Next: python src/ingest.py")


if __name__ == "__main__":
    download()
