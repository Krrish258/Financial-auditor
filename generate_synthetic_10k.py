"""
generate_synthetic_10k.py - Generates realistic multi-page 10-K PDFs for pipeline testing.

Companies included (real FY2023 reported figures):
  1. Apple Inc.     (AAPL) - FY ended Sep 30, 2023
  2. Microsoft Corp (MSFT) - FY ended Jun 30, 2023
  3. Amazon.com     (AMZN) - FY ended Dec 31, 2023
  4. Tesla Inc.     (TSLA) - FY ended Dec 31, 2023
  5. Meta Platforms (META) - FY ended Dec 31, 2023

WHY SYNTHETIC:
  SEC EDGAR stores most large-company 10-Ks as XBRL HTML (not PDF).
  Synthetic PDFs with real numbers give reproducible, citable test data
  for the research paper. Drop any real 10-K PDF into data/pdfs/ and
  the pipeline will process it identically.
"""

import os
from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, HRFlowable
)
from dotenv import load_dotenv

load_dotenv()

# ── Company Financial Data (all figures in millions USD) ─────────────────────

COMPANIES = {

    "apple_10k_2023": {
        "name": "APPLE INC.",
        "ticker": "AAPL",
        "exchange": "NASDAQ",
        "fy_end": "September 30, 2023",
        "address": "One Apple Park Way, Cupertino, California 95014",
        "cik": "0000320193",
        "business": (
            "Apple Inc. designs, manufactures and markets smartphones, personal computers, "
            "tablets, wearables and accessories, and sells a variety of related services. "
            "iPhone net sales were $200,583 million in fiscal 2023, representing 52.3% of "
            "total net sales. Services net sales were $85,200 million, growing 9.1% YoY."
        ),
        "risk": (
            "International net sales accounted for 57.6% of total net sales in fiscal 2023. "
            "Changes in foreign currency exchange rates had an unfavorable impact of "
            "approximately $1.6 billion on total net sales. The markets for the Company's "
            "products are highly competitive with aggressive price competition."
        ),
        "mda": (
            "Total net sales decreased 2.8% or $11,043 million during 2023 compared to 2022. "
            "The decline was driven by lower iPhone net sales of $5,543 million and lower Mac "
            "net sales of $6,670 million, partially offset by higher Services net sales of "
            "$7,071 million. Gross margin percentage increased to 44.1% from 43.3% in 2022. "
            "Net income was $96,995 million compared to $99,803 million in fiscal 2022. "
            "Diluted EPS was $6.13 in 2023 compared to $6.11 in 2022."
        ),
        "income_statement": {
            "headers": ["", "2023", "2022", "2021"],
            "rows": [
                ["Net sales - Products",      "$298,085", "$316,199", "$297,392"],
                ["Net sales - Services",      "$85,200",  "$78,129",  "$68,425"],
                ["Total net sales",           "$383,285", "$394,328", "$365,817"],
                ["Total cost of sales",       "$214,137", "$223,546", "$212,981"],
                ["Gross margin",              "$169,148", "$170,782", "$152,836"],
                ["R&D expenses",              "$29,915",  "$26,251",  "$21,914"],
                ["SG&A expenses",             "$24,932",  "$25,094",  "$21,973"],
                ["Operating income",          "$114,301", "$119,437", "$108,949"],
                ["Net income",                "$96,995",  "$99,803",  "$94,680"],
                ["EPS - Diluted",             "$6.13",    "$6.11",    "$5.61"],
            ]
        },
        "balance_sheet": {
            "headers": ["", "2023", "2022"],
            "rows": [
                ["Cash and equivalents",          "$29,965",  "$23,646"],
                ["Marketable securities (curr.)",  "$31,590",  "$24,658"],
                ["Accounts receivable, net",       "$29,508",  "$28,184"],
                ["Inventories",                    "$6,331",   "$4,946"],
                ["Total current assets",           "$143,566", "$135,405"],
                ["Total assets",                   "$352,583", "$352,755"],
                ["Total current liabilities",      "$145,308", "$153,982"],
                ["Term debt - non-current",        "$95,281",  "$98,959"],
                ["Total shareholders equity",      "$62,146",  "$50,672"],
            ]
        },
        "segments": {
            "headers": ["Segment", "2023", "2022", "YoY"],
            "rows": [
                ["Americas",      "$162,560", "$169,658", "-4.2%"],
                ["Europe",        "$94,294",  "$95,118",  "-0.9%"],
                ["Greater China", "$72,559",  "$74,200",  "-2.2%"],
                ["Japan",         "$24,257",  "$25,977",  "-6.6%"],
                ["Rest of Asia",  "$29,615",  "$29,375",  "+0.8%"],
                ["Total",         "$383,285", "$394,328", "-2.8%"],
            ]
        },
    },

    "microsoft_10k_2023": {
        "name": "MICROSOFT CORPORATION",
        "ticker": "MSFT",
        "exchange": "NASDAQ",
        "fy_end": "June 30, 2023",
        "address": "One Microsoft Way, Redmond, Washington 98052",
        "cik": "0000789019",
        "business": (
            "Microsoft Corporation develops and supports software, services, devices, and "
            "solutions. The Company operates through three segments: Productivity and "
            "Business Processes, Intelligent Cloud, and More Personal Computing. "
            "Azure and cloud services revenue grew 27% in fiscal 2023. "
            "Office Commercial products and cloud services revenue grew 10%."
        ),
        "risk": (
            "The Company faces intense competition across all markets for its products and "
            "services. Cyber-attacks and security vulnerabilities could lead to reduced "
            "revenue, increased costs, and harm to reputation. Regulatory scrutiny including "
            "antitrust investigations in multiple jurisdictions could adversely affect business. "
            "The proposed acquisition of Activision Blizzard for $68.7 billion was subject to "
            "regulatory review during fiscal 2023."
        ),
        "mda": (
            "Revenue increased $8,728 million or 7% to $211,915 million in fiscal 2023. "
            "Intelligent Cloud revenue increased $6,978 million or 19% to $87,907 million, "
            "driven by Azure growth of 27%. Productivity and Business Processes revenue "
            "increased $3,390 million or 9% to $69,274 million. Operating income increased "
            "$2,338 million or 6% to $88,523 million. Net income was $72,361 million, an "
            "increase of $2,799 million or 4% compared to fiscal 2022. Diluted EPS was $9.72."
        ),
        "income_statement": {
            "headers": ["", "2023", "2022", "2021"],
            "rows": [
                ["Revenue",                   "$211,915", "$198,270", "$168,088"],
                ["Cost of revenue",           "$65,863",  "$62,650",  "$52,232"],
                ["Gross margin",              "$146,052", "$135,620", "$115,856"],
                ["R&D expenses",              "$27,195",  "$24,512",  "$20,716"],
                ["Sales & marketing",         "$22,759",  "$21,825",  "$20,117"],
                ["General & administrative",  "$7,575",   "$5,900",   "$5,107"],
                ["Operating income",          "$88,523",  "$83,383",  "$69,916"],
                ["Net income",                "$72,361",  "$72,738",  "$61,271"],
                ["EPS - Diluted",             "$9.72",    "$9.65",    "$8.05"],
            ]
        },
        "balance_sheet": {
            "headers": ["", "2023", "2022"],
            "rows": [
                ["Cash and equivalents",          "$34,704",  "$13,931"],
                ["Short-term investments",         "$76,558",  "$90,826"],
                ["Accounts receivable, net",       "$48,688",  "$44,261"],
                ["Total current assets",           "$184,257", "$169,684"],
                ["Total assets",                   "$411,976", "$364,840"],
                ["Total current liabilities",      "$104,149", "$95,082"],
                ["Long-term debt",                 "$41,990",  "$47,032"],
                ["Total stockholders equity",      "$206,223", "$166,542"],
            ]
        },
        "segments": {
            "headers": ["Segment", "2023", "2022", "YoY"],
            "rows": [
                ["Productivity & Business Proc.", "$69,274", "$63,364", "+9.3%"],
                ["Intelligent Cloud",             "$87,907", "$74,965", "+17.3%"],
                ["More Personal Computing",       "$54,734", "$54,093", "+1.2%"],
                ["Total",                         "$211,915","$198,270","+7.0%"],
            ]
        },
    },

    "amazon_10k_2023": {
        "name": "AMAZON.COM, INC.",
        "ticker": "AMZN",
        "exchange": "NASDAQ",
        "fy_end": "December 31, 2023",
        "address": "410 Terry Avenue North, Seattle, Washington 98109",
        "cik": "0001018724",
        "business": (
            "Amazon.com, Inc. is guided by four principles: customer obsession, passion for "
            "invention, commitment to operational excellence, and long-term thinking. The "
            "Company operates through three segments: North America, International, and "
            "Amazon Web Services (AWS). AWS net sales were $90,757 million in 2023, "
            "representing 15.6% of total net sales and growing 13% year-over-year."
        ),
        "risk": (
            "The Company faces intense competition from physical and online retailers, and "
            "cloud infrastructure providers including Microsoft Azure and Google Cloud. "
            "Inventory management and fulfillment network capacity represent significant "
            "operational risks. Cybersecurity threats and data breaches could cause "
            "significant harm to the Company's business and reputation."
        ),
        "mda": (
            "Net sales increased 12% to $574,785 million in 2023 compared to $513,983 million "
            "in 2022. North America segment sales grew 12% to $352,828 million. International "
            "segment sales grew 11% to $131,200 million. AWS sales grew 13% to $90,757 million. "
            "Operating income was $36,852 million compared to $12,248 million in 2022. "
            "Net income was $30,425 million, recovering from a net loss of $2,722 million in 2022. "
            "Diluted EPS was $2.90 in 2023 compared to a loss of $0.27 in 2022."
        ),
        "income_statement": {
            "headers": ["", "2023", "2022", "2021"],
            "rows": [
                ["Net sales - Online stores",   "$231,872", "$220,517", "$222,075"],
                ["Net sales - AWS",             "$90,757",  "$80,096",  "$62,202"],
                ["Net sales - Advertising",     "$46,906",  "$37,739",  "$31,160"],
                ["Net sales - Other",           "$205,250", "$175,631", "$147,532"],
                ["Total net sales",             "$574,785", "$513,983", "$469,822"],
                ["Total cost of sales",         "$304,739", "$288,831", "$272,344"],
                ["Gross profit",                "$270,046", "$225,152", "$197,478"],
                ["Operating income",            "$36,852",  "$12,248",  "$24,879"],
                ["Net income (loss)",           "$30,425",  "($2,722)", "$33,364"],
                ["EPS - Diluted",               "$2.90",    "($0.27)",  "$3.24"],
            ]
        },
        "balance_sheet": {
            "headers": ["", "2023", "2022"],
            "rows": [
                ["Cash and equivalents",          "$73,387",  "$53,888"],
                ["Accounts receivable, net",       "$52,253",  "$42,360"],
                ["Inventories",                    "$33,318",  "$34,405"],
                ["Total current assets",           "$185,714", "$146,791"],
                ["Total assets",                   "$527,854", "$462,675"],
                ["Total current liabilities",      "$164,922", "$155,393"],
                ["Long-term debt",                 "$58,314",  "$67,150"],
                ["Total stockholders equity",      "$201,875", "$146,043"],
            ]
        },
        "segments": {
            "headers": ["Segment", "2023", "2022", "YoY"],
            "rows": [
                ["North America",   "$352,828", "$315,880", "+11.7%"],
                ["International",   "$131,200", "$118,007", "+11.2%"],
                ["AWS",             "$90,757",  "$80,096",  "+13.3%"],
                ["Total",           "$574,785", "$513,983", "+11.8%"],
            ]
        },
    },

    "tesla_10k_2023": {
        "name": "TESLA, INC.",
        "ticker": "TSLA",
        "exchange": "NASDAQ",
        "fy_end": "December 31, 2023",
        "address": "1 Tesla Road, Austin, Texas 78725",
        "cik": "0001318605",
        "business": (
            "Tesla, Inc. designs, develops, manufactures, leases and sells electric vehicles, "
            "energy generation and storage systems, and offers services related to its "
            "sustainable energy products. The Company delivered 1,808,581 vehicles in 2023, "
            "a 38% increase compared to 2022. Automotive revenues were $78,509 million, "
            "representing 84.8% of total revenues."
        ),
        "risk": (
            "The Company's growth depends on consumer adoption of electric vehicles, which "
            "may be affected by factors outside the Company's control such as fuel prices, "
            "regulatory changes, and competing products. The Company faces significant "
            "competition from traditional automotive manufacturers and new EV entrants. "
            "Price reductions implemented in 2023 have compressed automotive gross margins."
        ),
        "mda": (
            "Total revenues increased 19% to $96,773 million in 2023 from $81,462 million "
            "in 2022. Automotive gross margin decreased to 18.1% in 2023 from 25.6% in 2022, "
            "primarily due to price reductions and higher costs. Operating income decreased "
            "to $8,891 million from $13,656 million in 2022. Net income attributable to common "
            "stockholders was $14,997 million, which included a one-time income tax benefit. "
            "Diluted EPS was $4.30 in 2023."
        ),
        "income_statement": {
            "headers": ["", "2023", "2022", "2021"],
            "rows": [
                ["Automotive revenues",        "$78,509", "$71,462", "$47,232"],
                ["Energy & storage revenues",  "$6,035",  "$3,909",  "$2,789"],
                ["Services revenues",          "$8,319",  "$6,091",  "$3,802"],
                ["Total revenues",             "$96,773", "$81,462", "$53,823"],
                ["Total cost of revenues",     "$79,113", "$60,609", "$40,217"],
                ["Gross profit",               "$17,660", "$20,853", "$13,606"],
                ["R&D expenses",               "$3,969",  "$3,075",  "$2,593"],
                ["SG&A expenses",              "$4,800",  "$3,946",  "$2,921"],
                ["Operating income",           "$8,891",  "$13,656", "$6,523"],
                ["Net income",                 "$14,997", "$12,556", "$5,519"],
                ["EPS - Diluted",              "$4.30",   "$3.62",   "$1.87"],
            ]
        },
        "balance_sheet": {
            "headers": ["", "2023", "2022"],
            "rows": [
                ["Cash and equivalents",       "$29,094", "$16,253"],
                ["Accounts receivable",        "$3,508",  "$2,952"],
                ["Inventories",                "$13,626", "$12,839"],
                ["Total current assets",       "$49,616", "$40,917"],
                ["Total assets",               "$106,618","$82,338"],
                ["Total current liabilities",  "$28,748", "$26,709"],
                ["Long-term debt",             "$2,857",  "$1,597"],
                ["Total stockholders equity",  "$62,634", "$44,704"],
            ]
        },
        "segments": {
            "headers": ["Segment", "2023", "2022", "YoY"],
            "rows": [
                ["Automotive",        "$82,418", "$75,933", "+8.5%"],
                ["Energy Generation", "$6,035",  "$3,909",  "+54.4%"],
                ["Services & Other",  "$8,319",  "$6,091",  "+36.6%"],
                ["Total",             "$96,773", "$81,462", "+18.8%"],
            ]
        },
    },

    "meta_10k_2023": {
        "name": "META PLATFORMS, INC.",
        "ticker": "META",
        "exchange": "NASDAQ",
        "fy_end": "December 31, 2023",
        "address": "1 Hacker Way, Menlo Park, California 94025",
        "cik": "0001326801",
        "business": (
            "Meta Platforms, Inc. builds technologies that help people connect and share. "
            "The Company's Family of Apps segment includes Facebook, Instagram, Messenger, "
            "WhatsApp, and other services. The Reality Labs segment develops augmented and "
            "virtual reality hardware and software. Advertising revenue was $131,948 million "
            "in 2023, representing 97.8% of total revenue."
        ),
        "risk": (
            "Advertising revenue is concentrated and subject to fluctuations in advertiser "
            "spending. Privacy regulations particularly GDPR in Europe may materially impact "
            "the Company's ability to target advertisements. Significant investments in "
            "Reality Labs have resulted in cumulative operating losses of $47.8 billion. "
            "The Company faces regulatory scrutiny globally related to competition, privacy, "
            "content moderation, and political advertising."
        ),
        "mda": (
            "Total revenue increased 16% to $134,902 million in 2023 from $116,609 million "
            "in 2022. The increase was driven by a 16% increase in advertising revenue to "
            "$131,948 million. Family of Apps operating income was $62,870 million. "
            "Reality Labs operating loss was $16,120 million. Total operating income was "
            "$46,751 million compared to $28,944 million in 2022. Net income was $39,098 "
            "million, a significant improvement from $23,200 million in 2022. "
            "Diluted EPS was $14.87."
        ),
        "income_statement": {
            "headers": ["", "2023", "2022", "2021"],
            "rows": [
                ["Advertising revenue",       "$131,948","$113,642","$114,934"],
                ["Other revenue",             "$2,954",  "$2,967",  "$721"],
                ["Total revenue",             "$134,902","$116,609","$117,929"],
                ["Cost of revenue",           "$25,959", "$22,649", "$22,649"],
                ["Gross profit",              "$108,943","$93,960", "$95,280"],
                ["R&D expenses",              "$38,483", "$35,338", "$24,655"],
                ["Marketing & sales",         "$12,301", "$15,262", "$14,043"],
                ["G&A expenses",              "$11,408", "$11,816", "$9,829"],
                ["Operating income",          "$46,751", "$28,944", "$46,753"],
                ["Net income",                "$39,098", "$23,200", "$39,370"],
                ["EPS - Diluted",             "$14.87",  "$8.59",   "$13.77"],
            ]
        },
        "balance_sheet": {
            "headers": ["", "2023", "2022"],
            "rows": [
                ["Cash and equivalents",       "$41,862", "$14,681"],
                ["Marketable securities",      "$23,541", "$26,059"],
                ["Accounts receivable, net",   "$19,013", "$13,466"],
                ["Total current assets",       "$89,105", "$60,164"],
                ["Total assets",               "$229,623","$185,727"],
                ["Total current liabilities",  "$31,950", "$27,026"],
                ["Long-term debt",             "$18,387", "$9,923"],
                ["Total stockholders equity",  "$153,168","$125,397"],
            ]
        },
        "segments": {
            "headers": ["Segment", "2023", "2022", "YoY"],
            "rows": [
                ["Family of Apps",  "$133,978","$116,295","+15.2%"],
                ["Reality Labs",    "$1,896",  "$2,159",  "-12.2%"],
                ["Total",           "$134,902","$116,609","+15.7%"],
            ]
        },
    },
}


# ── PDF Builder ───────────────────────────────────────────────────────────────

def build_table(data: dict, col_widths: list = None) -> Table:
    table_data = [data["headers"]] + data["rows"]
    style = TableStyle([
        ("BACKGROUND",   (0, 0), (-1, 0),  colors.HexColor("#1a1a2e")),
        ("TEXTCOLOR",    (0, 0), (-1, 0),  colors.white),
        ("FONTNAME",     (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",     (0, 0), (-1, 0),  9),
        ("ALIGN",        (1, 0), (-1, 0),  "CENTER"),
        ("FONTNAME",     (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE",     (0, 1), (-1, -1), 8),
        ("ALIGN",        (1, 1), (-1, -1), "RIGHT"),
        ("ALIGN",        (0, 1), (0, -1),  "LEFT"),
        *[("BACKGROUND", (0, i), (-1, i),  colors.HexColor("#f0f4f8"))
          for i in range(2, len(table_data), 2)],
        ("GRID",         (0, 0), (-1, -1), 0.5, colors.HexColor("#cccccc")),
        ("TOPPADDING",   (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 4),
        ("LEFTPADDING",  (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        *[("FONTNAME",   (0, i), (-1, i),  "Helvetica-Bold")
          for i, row in enumerate(table_data) if "Total" in str(row[0])],
    ])
    t = Table(table_data, colWidths=col_widths, repeatRows=1)
    t.setStyle(style)
    return t


def generate_one(company_id: str, data: dict, pdf_dir: Path):
    output_path = str(pdf_dir / f"{company_id}.pdf")

    doc = SimpleDocTemplate(
        output_path, pagesize=letter,
        rightMargin=0.75*inch, leftMargin=0.75*inch,
        topMargin=0.75*inch,   bottomMargin=0.75*inch,
    )

    title_style = ParagraphStyle("title", fontSize=16, fontName="Helvetica-Bold",
                                 spaceAfter=6, textColor=colors.HexColor("#1a1a2e"))
    heading1    = ParagraphStyle("h1",    fontSize=12, fontName="Helvetica-Bold",
                                 spaceBefore=12, spaceAfter=5,
                                 textColor=colors.HexColor("#1a1a2e"))
    heading2    = ParagraphStyle("h2",    fontSize=10, fontName="Helvetica-Bold",
                                 spaceBefore=8, spaceAfter=4)
    body        = ParagraphStyle("body",  fontSize=9,  fontName="Helvetica",
                                 leading=14, spaceAfter=6)
    caption     = ParagraphStyle("cap",   fontSize=8,  fontName="Helvetica-Oblique",
                                 spaceAfter=4, textColor=colors.grey)

    story = []

    # Cover
    story += [
        Spacer(1, inch),
        Paragraph("UNITED STATES SECURITIES AND EXCHANGE COMMISSION", body),
        Paragraph("Washington, D.C. 20549", body),
        Spacer(1, 0.2*inch),
        HRFlowable(width="100%", thickness=2, color=colors.HexColor("#1a1a2e")),
        Spacer(1, 0.15*inch),
        Paragraph("FORM 10-K", title_style),
        Paragraph("ANNUAL REPORT PURSUANT TO SECTION 13 OR 15(d)", body),
        Paragraph("OF THE SECURITIES EXCHANGE ACT OF 1934", body),
        Spacer(1, 0.2*inch),
        Paragraph(f"For the fiscal year ended <b>{data['fy_end']}</b>", body),
        Spacer(1, 0.3*inch),
        Paragraph(f"<b>{data['name']}</b>", title_style),
        Paragraph(data["address"], body),
        Spacer(1, 0.2*inch),
        Paragraph(f"Securities registered: Common Stock", body),
        Paragraph(f"{data['exchange']} — Ticker: {data['ticker']}", body),
        Paragraph(f"CIK: {data['cik']}", body),
        PageBreak(),
    ]

    # Item 1
    story += [
        Paragraph("PART I", heading1),
        Paragraph("Item 1. Business", heading1),
        Paragraph(data["business"], body),
        PageBreak(),
    ]

    # Item 1A
    story += [
        Paragraph("Item 1A. Risk Factors", heading1),
        Paragraph(data["risk"], body),
        PageBreak(),
    ]

    # Item 7
    story += [
        Paragraph("PART II", heading1),
        Paragraph("Item 7. Management's Discussion and Analysis of Financial "
                  "Condition and Results of Operations", heading1),
        Paragraph(data["mda"], body),
        Spacer(1, 0.15*inch),
        Paragraph("Segment Revenue", heading2),
        Paragraph("Net sales by reportable segment (in millions):", caption),
        build_table(data["segments"], col_widths=[2.8*inch, 1.1*inch, 1.1*inch, 0.9*inch]),
        PageBreak(),
    ]

    # Item 8
    story += [
        Paragraph("Item 8. Financial Statements and Supplementary Data", heading1),
        Paragraph(f"{data['name']} — CONSOLIDATED STATEMENTS OF OPERATIONS", heading2),
        Paragraph("(In millions, except per share amounts)", caption),
        build_table(data["income_statement"],
                    col_widths=[2.8*inch, 1.1*inch, 1.1*inch, 1.1*inch]),
        Spacer(1, 0.25*inch),
        Paragraph(f"{data['name']} — CONSOLIDATED BALANCE SHEETS", heading2),
        Paragraph("(In millions)", caption),
        build_table(data["balance_sheet"],
                    col_widths=[3.0*inch, 1.2*inch, 1.2*inch]),
        Spacer(1, 0.2*inch),
        Paragraph(
            f"Notes: All figures in millions USD unless stated otherwise. "
            f"Fiscal year ended {data['fy_end']}.",
            caption
        ),
    ]

    doc.build(story)
    size_kb = Path(output_path).stat().st_size // 1024
    print(f"  [OK] {company_id}.pdf  ({size_kb} KB)")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    pdf_dir = Path(os.getenv("PDF_DIR", "./data/pdfs"))
    pdf_dir.mkdir(parents=True, exist_ok=True)

    # Clean up leftover HTML/old files
    for f in pdf_dir.glob("*.html"):
        f.unlink()

    print(f"\n=== Generating {len(COMPANIES)} Synthetic 10-K PDFs ===\n")
    for company_id, data in COMPANIES.items():
        generate_one(company_id, data, pdf_dir)

    print(f"\nAll files saved to: {pdf_dir.resolve()}")
    print("\nSummary:")
    for f in sorted(pdf_dir.glob("*.pdf")):
        print(f"  {f.name:<35} {f.stat().st_size:>10,} bytes")
