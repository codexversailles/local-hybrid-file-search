from __future__ import annotations

from file_search.chunker import (
    ChunkingConfig,
    chunk_document,
    sanitize_office_text,
)


def test_sanitize_strips_mime_headers_repeated_footers_and_dehyphenates() -> None:
    pages = [
        "ACME ANNUAL REPORT 2025\nMessage-ID: <abc@acme.com>\nX-From: audit@acme.com\n"
        "1. REVENUE RECOGNITION\nSoftware instal-\nlation revenue increased by 18 percent.\nPage 1 of 3",
        "ACME ANNUAL REPORT 2025\n2. DEBT COVENANTS\nCoBank revolver...............$20,000\n"
        " Ratio   |   1.20x   |   Pass \nPage 2 of 3",
        "ACME ANNUAL REPORT 2025\n3. RETIREMENT PLANS\nCo-operative patronage credits remained high-yield.\nPage 3 of 3",
    ]
    cleaned = sanitize_office_text(pages=pages)

    assert "Message-ID:" not in cleaned
    assert "X-From:" not in cleaned
    assert "ACME ANNUAL REPORT 2025" not in cleaned
    assert "Page 1 of 3" not in cleaned
    assert "installation revenue" in cleaned
    assert "Co-operative" in cleaned
    assert "high-yield" in cleaned
    assert "CoBank revolver | $20,000" in cleaned
    assert "Ratio | 1.20x | Pass" in cleaned


def test_sanitize_preserves_pure_forwarded_quoted_email_body() -> None:
    forwarded_only = (
        "Message-ID: <999.JavaMail.evans@thyme>\n"
        "Mime-Version: 1.0\n"
        "Subject: FW: microturbine gas terms\n\n"
        "---------------------- Forwarded by Phillip K Allen/HOU/ECT on 10/16/2000 \n"
        "01:42 PM ---------------------------\n"
        "\"Buckner, Buck\" <buck.buckner@honeywell.com> on 10/12/2000 01:12:21 PM\n"
        "To: Pallen@Enron.com\n"
        "Subject: FW: microturbine gas terms\n\n"
        "Phillip,\n\n"
        "> Parallon 75 microturbine power generation proposal for San Diego stores.\n"
        "> Gas requirement is 227 to 302 MMcf per year.\n"
    )
    cleaned = sanitize_office_text(forwarded_only)
    assert "Parallon 75 microturbine" in cleaned
    assert "227 to 302 MMcf" in cleaned
    assert "Message-ID" not in cleaned
    assert "Forwarded by Phillip" not in cleaned
    assert "01:42 PM" not in cleaned


def test_heading_aware_chunking_tracks_hierarchy_and_overlap() -> None:
    text = (
        "FINANCIAL SECTION\n"
        "9. RETIREMENT BENEFIT PLANS\n"
        + ("Defined benefit pension obligations and plan assets are measured annually. " * 14)
        + "\n9.1 Actuarial Assumptions\n"
        + ("Discount rates and expected return on plan assets reflect market yields. " * 6)
    )
    cfg = ChunkingConfig(
        max_chars=360,
        overlap_chars=80,
        min_chunk_chars=30,
        respect_headings=True,
    )
    chunks = chunk_document(
        doc_id="doc_pension",
        title="OTC_NSANY_2004.pdf",
        cleaned_text=text,
        config=cfg,
    )

    assert len(chunks) >= 4
    assert all(len(c.text) <= 360 for c in chunks)
    assert chunks[0].heading_path == "FINANCIAL SECTION > 9. RETIREMENT BENEFIT PLANS"
    assert any("9.1 Actuarial Assumptions" in c.heading_path for c in chunks)

    same_section = [
        c for c in chunks if c.heading_path == "FINANCIAL SECTION > 9. RETIREMENT BENEFIT PLANS"
    ]
    assert len(same_section) >= 2
    tail_words = set(same_section[0].text.split()[-6:])
    head_words = set(same_section[1].text.split()[:14])
    assert len(tail_words & head_words) >= 1
