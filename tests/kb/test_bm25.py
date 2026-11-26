from pathlib import Path

from oncall_copilot.kb.base import SentTracker, Snippet
from oncall_copilot.kb.local_bm25 import LocalBM25Source

AUTH_GUIDE = """# Auth guide

## Rotating credentials
Rotate the service keys every quarter using the vault console.

## API token expired
When an api token expired, the customer must request a new token from the admin portal.

## Password reset
Send the reset link from the account page.
"""

BILLING = """# Billing

## Invoices
Invoices are emailed on the first day of each month.

## Refunds
Refunds go back to the original card within five days.

## Plans
Upgrade plans from the billing page at any time.
"""


def _write_kb(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "auth-guide.md").write_text(AUTH_GUIDE, encoding="utf-8")
    (folder / "billing.md").write_text(BILLING, encoding="utf-8")
    return folder


def _minimal_pdf(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 72 700 Td ({text}) Tj ET".encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref}\n%%EOF\n").encode()
    return bytes(out)


def test_finds_relevant_section(tmp_path):
    source = LocalBM25Source(_write_kb(tmp_path / "kb"))
    results = source.search("api token expired")
    assert results, "expected at least one snippet"
    top = results[0]
    assert top.doc == "auth-guide"
    assert top.id.startswith("auth-guide#")
    assert "api token expired" in top.section.lower()
    assert isinstance(top, Snippet)


def test_below_threshold_returns_empty(tmp_path):
    source = LocalBM25Source(_write_kb(tmp_path / "kb"), min_score=1000.0)
    assert source.search("api token expired") == []


def test_no_matching_terms_returns_empty(tmp_path):
    source = LocalBM25Source(_write_kb(tmp_path / "kb"))
    assert source.search("zebra quantum waffle") == []


def test_k_limits_results(tmp_path):
    source = LocalBM25Source(_write_kb(tmp_path / "kb"), min_score=0.0)
    results = source.search("refunds plans invoices api token", k=2)
    assert len(results) <= 2
    scores = [s.score for s in results]
    assert scores == sorted(scores, reverse=True)


def test_snippet_truncated_to_600(tmp_path):
    folder = tmp_path / "kb"
    folder.mkdir()
    long_body = " ".join(["refund"] * 400)
    (folder / "long.md").write_text(f"## Long\n{long_body}\n\n## Other\nnothing here\n", encoding="utf-8")
    source = LocalBM25Source(folder, min_score=0.0)
    results = source.search("refund")
    assert results
    assert all(len(s.text) <= 600 for s in results)
    assert len(results[0].text) == 600


def test_pdf_indexed(tmp_path):
    folder = tmp_path / "kb"
    folder.mkdir()
    (folder / "edge-runbook.pdf").write_bytes(_minimal_pdf("Restart the edge proxy before failover"))
    (folder / "billing.md").write_text(BILLING, encoding="utf-8")
    source = LocalBM25Source(folder, min_score=0.0)
    results = source.search("edge proxy failover")
    assert results and results[0].doc == "edge-runbook"


def test_empty_folder_ok(tmp_path):
    folder = tmp_path / "empty"
    folder.mkdir()
    assert LocalBM25Source(folder).search("anything") == []


def test_missing_folder_ok(tmp_path):
    assert LocalBM25Source(tmp_path / "does-not-exist").search("anything") == []


def test_sent_tracker_dedupes(tmp_path):
    source = LocalBM25Source(_write_kb(tmp_path / "kb"), min_score=0.0)
    snips = source.search("api token expired", k=3)
    tracker = SentTracker()
    first = tracker.filter_new(snips)
    assert [s.id for s in first] == [s.id for s in snips]
    assert tracker.filter_new(snips) == []
    tracker.reset()
    assert [s.id for s in tracker.filter_new(snips)] == [s.id for s in snips]
