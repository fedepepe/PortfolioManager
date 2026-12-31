"""Countries and regions of the geography allocation: the region of a country (justETF's English names), and the
country of a bond or stock held directly, from its ISIN (the issuer's).

The regions follow MSCI's developed markets (the euro countries as the Euro Area, whatever their MSCI class); any other
country is an emerging market (MSCI's emerging and frontier markets, and the other countries of bond funds).
"""

from portfolio_manager.analytics.country_names import country_of_code
from portfolio_manager.analytics.subclasses import Region

PACIFIC_EX_JAPAN = 'Pacific ex Japan'
OTHER_DEVELOPED = 'Other developed'  # the developed markets of Europe outside the Euro Area, the UK and Switzerland
OTHER_COUNTRIES = 'Other countries'  # the countries outside the largest; as a region, the supranational issuers

EURO_AREA = {
    'Austria',
    'Belgium',
    'Bulgaria',
    'Croatia',
    'Cyprus',
    'Estonia',
    'Finland',
    'France',
    'Germany',
    'Greece',
    'Ireland',
    'Italy',
    'Latvia',
    'Lithuania',
    'Luxembourg',
    'Malta',
    'Netherlands',
    'Portugal',
    'Slovakia',
    'Slovenia',
    'Spain',
}
DEVELOPED_REGIONS = {
    'United States': Region.NORTH_AMERICA,
    'Canada': Region.NORTH_AMERICA,
    'Bermuda': Region.NORTH_AMERICA,
    'United Kingdom': Region.UK,
    'Jersey': Region.UK,
    'Guernsey': Region.UK,
    'Isle of Man': Region.UK,
    'Switzerland': Region.SWITZERLAND,
    'Liechtenstein': Region.SWITZERLAND,
    'Japan': Region.JAPAN,
    'Australia': PACIFIC_EX_JAPAN,
    'New Zealand': PACIFIC_EX_JAPAN,
    'Hong Kong': PACIFIC_EX_JAPAN,
    'Singapore': PACIFIC_EX_JAPAN,
    'Norway': OTHER_DEVELOPED,
    'Sweden': OTHER_DEVELOPED,
    'Denmark': OTHER_DEVELOPED,
    'Iceland': OTHER_DEVELOPED,
    'Israel': OTHER_DEVELOPED,
}
# the issuers of no country (development banks, in bond funds)
NO_REGION = {'Supranational'}


def country_region(country: str) -> str:
    """The region of a country (Other countries for the supranational issuers)."""
    if country in NO_REGION:
        return OTHER_COUNTRIES
    if country in EURO_AREA:
        return Region.EURO_AREA
    return DEVELOPED_REGIONS.get(country, Region.EMERGING_MARKETS)


def isin_country(isin: str | None) -> str | None:
    """The country of a bond or stock held directly, from its ISIN (None for an international ISIN, XS, or another
    country).
    """
    return country_of_code(isin[:2]) if isinstance(isin, str) and not isin.startswith('XS') else None
