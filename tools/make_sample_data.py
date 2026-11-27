"""Generate the synthetic sample deals in ``sample_data/``.

Everything written by this script is invented: the companies, investors, law firms,
states ("State of Westmarch", "State of Northvale"), amounts, share counts, prices and
dates. No real document was used as a source.

Each deal's facts are defined once below; both the document text and the ground-truth
file are built from them, so every expected value is stated in the document (in a
different format, which is what a good prompt has to learn to normalise).

Run from the project root:  python tools/make_sample_data.py
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"

FIELDS = [
    "Closing Dates",
    "Liquidation Preferences Seniority",
    "Total Purchase Price",
    "Participation Cap",
    "Total New Money",
    "Total Debt",
    "Anti-Dilution Type",
    "Dividends Cumulative",
]


def money(value: Decimal) -> str:
    """Document style: $1,234,567.89"""
    return f"${value:,.2f}"


def plain(value: Decimal) -> str:
    """Ground-truth style: 1234567.89"""
    return f"{value:.2f}"


def long_date(value: date) -> str:
    """Document style: March 14, 2031"""
    return f"{value:%B} {value.day}, {value.year}"


@dataclass(frozen=True)
class Purchase:
    investor: str
    shares: int
    closing: date


def page(file_name: str, number: int, body: str) -> str:
    return f"File Name: {file_name}\nPage Number: {number}\n{body.strip()}\n"


# --------------------------------------------------------------------------- deal 1


def example_robotics() -> tuple[str, dict[str, str]]:
    slug = "example_robotics"
    company = "Example Robotics, Inc."
    state = "State of Westmarch"
    price = Decimal("1.25")
    closing = date(2031, 3, 14)
    purchases = [
        Purchase("Investor Alpha", 3_200_000, closing),
        Purchase("Investor Beta", 800_000, closing),
    ]
    new_money = sum((price * p.shares for p in purchases), Decimal(0))
    total_shares = sum(p.shares for p in purchases)

    coi = f"{slug} - Certificate of Incorporation"
    spa = f"{slug} - Stock Purchase Agreement"
    ts = f"{slug} - Term Sheet"

    rows = "\n".join(
        f"{p.investor:<20} {p.shares:>12,} {money(price * p.shares):>16}   {long_date(p.closing)}"
        for p in purchases
    )

    text = "\n".join(
        [
            page(coi, 1, f"""
AMENDED AND RESTATED CERTIFICATE OF INCORPORATION
OF
{company.upper()}

{company} (the "Corporation"), a corporation organized under the Business
Corporation Act of the {state}, hereby certifies that this Amended and Restated
Certificate of Incorporation was duly adopted by its Board of Directors and stockholders.

ARTICLE FOURTH. The Corporation is authorized to issue 15,000,000 shares of Common
Stock, $0.0001 par value per share, and {total_shares:,} shares of Preferred Stock,
$0.0001 par value per share, all of which are designated "Series Seed Preferred Stock".
"""),
            page(coi, 2, f"""
B. PREFERRED STOCK

1. Dividends. The holders of Series Seed Preferred Stock shall be entitled to receive
dividends at the rate of 6% of the Original Issue Price per annum, payable only when,
as and if declared by the Board of Directors. Such dividends are non-cumulative, and no
right to dividends shall accrue in any year in which no dividend is declared. The
"Original Issue Price" means {money(price)} per share of Series Seed Preferred Stock.

2. Liquidation Preference. Upon any liquidation, dissolution or winding up of the
Corporation or a Deemed Liquidation Event, the holders of Series Seed Preferred Stock
shall be paid, before any payment to the holders of Common Stock, an amount per share
equal to the greater of (i) one times (1x) the Original Issue Price plus declared but
unpaid dividends, or (ii) the amount payable had such shares converted into Common
Stock. The Series Seed Preferred Stock shall rank pari passu with any series of
Preferred Stock created after the date of this Certificate. After that payment, the
holders of Series Seed Preferred Stock shall not participate further in any remaining
distribution (non-participating).

3. Anti-Dilution. The Conversion Price shall be adjusted for dilutive issuances on a
broad-based weighted average basis, counting all outstanding Common Stock, Preferred
Stock on an as-converted basis, and options reserved under the equity plan.
"""),
            page(spa, 1, f"""
SERIES SEED PREFERRED STOCK PURCHASE AGREEMENT

This Agreement is made as of {long_date(closing)} by and among {company} and the
Purchasers listed on Exhibit A. Each Purchaser agrees to buy the number of shares of
Series Seed Preferred Stock set out opposite its name at a purchase price of
{money(price)} per share. The Closing shall take place remotely on {long_date(closing)}.
Counsel C acts as counsel to the Company; Counsel D acts as counsel to the Purchasers.
No convertible notes, SAFEs or other indebtedness of the Company will be converted
into shares in connection with this Agreement.
"""),
            page(spa, 9, f"""
EXHIBIT A - SCHEDULE OF PURCHASERS

Purchaser                  Shares       Cash Paid   Closing Date
{rows}
TOTAL                {total_shares:>12,} {money(new_money):>16}
"""),
            page(ts, 1, f"""
SUMMARY OF TERMS - SERIES SEED PREFERRED STOCK FINANCING OF {company.upper()}

Investors        Investor Alpha (lead) and Investor Beta.
Amount           {money(new_money)} in aggregate, all in new cash, in a single closing.
Price            {money(price)} per share (the "Original Issue Price").
Dividends        6% non-cumulative, when and if declared.
Liquidation      1x non-participating; pari passu with future series of Preferred.
Anti-dilution    Broad-based weighted average.
Counsel          Counsel C (Company); Counsel D (Investors).
This Summary of Terms is non-binding except for the confidentiality provision.
"""),
        ]
    )

    truth = {
        "Closing Dates": closing.isoformat(),
        "Liquidation Preferences Seniority": "Pari Passu",
        "Total Purchase Price": plain(new_money),
        "Participation Cap": "None",
        "Total New Money": plain(new_money),
        "Total Debt": "None",
        "Anti-Dilution Type": "Broad-Based Weighted Average",
        "Dividends Cumulative": "No",
    }
    return text, truth


# --------------------------------------------------------------------------- deal 2


def sample_biotech() -> tuple[str, dict[str, str]]:
    slug = "sample_biotech"
    company = "Sample Biotech, Inc."
    state = "State of Northvale"
    price = Decimal("2.50")
    first, second = date(2030, 9, 2), date(2030, 11, 20)
    purchases = [
        Purchase("Investor Beta", 2_400_000, first),
        Purchase("Investor Alpha", 800_000, second),
    ]
    note_principal = Decimal("1500000.00")
    note_price = Decimal("2.00")  # 20% discount to the Series A price
    note_shares = int(note_principal / note_price)

    new_money = sum((price * p.shares for p in purchases), Decimal(0))
    purchase_price = new_money + note_principal
    total_shares = sum(p.shares for p in purchases) + note_shares

    coi = f"{slug} - Certificate of Incorporation"
    ts = f"{slug} - Term Sheet"

    rows = "\n".join(
        f"{p.investor:<20} {p.shares:>12,} {money(price * p.shares):>16}   {long_date(p.closing)}"
        for p in purchases
    )

    text = "\n".join(
        [
            page(coi, 1, f"""
SECOND AMENDED AND RESTATED CERTIFICATE OF INCORPORATION
OF
{company.upper()}

{company} (the "Corporation"), a corporation existing under the Corporations Code of
the {state}, certifies that this restated certificate was approved by its Board of
Directors and by the required vote of its stockholders.

ARTICLE IV. The Corporation may issue 40,000,000 shares of Common Stock and
14,000,000 shares of Preferred Stock, of which 4,000,000 shares are designated
"Series Seed Preferred Stock" and {total_shares:,} shares are designated
"Series A Preferred Stock". The "Series A Original Issue Price" is {money(price)} per share.
"""),
            page(coi, 3, """
B. RIGHTS OF PREFERRED STOCK

1. Dividends. The holders of Series A Preferred Stock are entitled to dividends at the
rate of 8% of the Series A Original Issue Price per annum. Such dividends shall accrue
from day to day whether or not declared and shall be cumulative; accrued but unpaid
dividends must be paid before any dividend on Series Seed Preferred Stock or Common Stock.

2. Liquidation. On any liquidation event, the holders of Series A Preferred Stock shall
be paid first, senior to the holders of Series Seed Preferred Stock and Common Stock,
one times (1x) the Series A Original Issue Price plus accrued and unpaid dividends.
After all preferential payments, the Series A Preferred Stock participates with the
Common Stock on an as-converted basis, provided that the total amount received per share
of Series A Preferred Stock shall not exceed three times (3x) the Series A Original Issue
Price (the participation cap).

3. Anti-Dilution. The Series A Conversion Price is subject to adjustment on a
narrow-based weighted average basis, counting only the outstanding shares of Common
Stock and Preferred Stock (and not options or other rights to acquire shares).
"""),
            page(ts, 1, f"""
SUMMARY OF TERMS - SERIES A PREFERRED STOCK FINANCING OF {company.upper()}

Investors        Investor Beta (lead) and Investor Alpha.
New money        {money(new_money)} in cash, in two closings:
                 Initial Closing on {long_date(first)} and Second Closing on {long_date(second)}.
Note conversion  Outstanding convertible promissory notes with aggregate principal of
                 {money(note_principal)} convert at the Initial Closing at {money(note_price)} per share
                 ({note_shares:,} shares). Accrued interest is waived.
Total            Total purchase price of {money(purchase_price)}, being new cash plus
                 converted note principal.
Price            {money(price)} per share of Series A Preferred Stock.
Dividends        8% per annum, cumulative.
Liquidation      1x, senior to Series Seed; participating, capped at 3x.
Anti-dilution    Narrow-based weighted average.
Counsel          Counsel D (Company); Counsel C (Investors).
"""),
            page(ts, 2, f"""
SCHEDULE OF CASH PURCHASERS

Purchaser                  Shares       Cash Paid   Closing Date
{rows}

Board            Two directors elected by Series A, one by Series Seed, two by Common.
Binding terms    Only the confidentiality and no-shop provisions are binding.
"""),
        ]
    )

    truth = {
        "Closing Dates": f"{first.isoformat()}; {second.isoformat()}",
        "Liquidation Preferences Seniority": "Senior",
        "Total Purchase Price": plain(purchase_price),
        "Participation Cap": "3x",
        "Total New Money": plain(new_money),
        "Total Debt": plain(note_principal),
        "Anti-Dilution Type": "Narrow-Based Weighted Average",
        "Dividends Cumulative": "Yes",
    }
    return text, truth


def main() -> None:
    for build in (example_robotics, sample_biotech):
        text, truth = build()
        assert list(truth) == FIELDS
        name = f"{build.__name__}.txt"
        for sub, content in (("inputs", text), ("ground_truth", "\n".join(f"{k}: {v}" for k, v in truth.items()))):
            path = SAMPLE_DIR / sub / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content + "\n", encoding="utf-8", newline="\n")
            print(f"wrote {path.relative_to(SAMPLE_DIR.parent)} ({len(content):,} chars)")


if __name__ == "__main__":
    main()
