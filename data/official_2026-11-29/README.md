# Official HDB snapshots

These are complete CSV snapshots acquired directly from the official data.gov.sg download API on **29 November 2026**. The acquisition receipt is `download_manifest.json`.

| File | Official dataset ID | SHA-256 |
| --- | --- | --- |
| `hdb_resale_snapshot.csv` | `d_8b84c4ee58e3cfc0ece0d773c8ca6abc` | `650d198a387a22eab7b57dba262daf37e0716efb41a1103c5f6d44b0a1abdc96` |
| `hdb_rpi_snapshot.csv` | `d_14f63e595975691e7c24a27ae4c07c79` | `c5ce350679007db8d2996212994aa01d0d6498ef38871ea13a34e4788cc1789e` |

Contains information from **Resale flat prices based on registration date from Jan-2017 onwards** and **HDB Resale Price Index (1Q2009 = 100), Quarterly**, accessed 29 November 2026 from the Housing & Development Board through data.gov.sg. The data is made available under the [Singapore Open Data Licence v1.0](https://developers.data.gov.sg/open-data-licence). The licence permits reuse and distribution subject to its conditions, including attribution, and reserves personal data and third-party rights. No government endorsement is implied. Data is supplied by the source as available, without warranties of completeness or fitness for a particular purpose.

Official dataset pages: [resale registrations](https://data.gov.sg/datasets/d_8b84c4ee58e3cfc0ece0d773c8ca6abc/view), [quarterly RPI](https://data.gov.sg/datasets/d_14f63e595975691e7c24a27ae4c07c79/view).

The resale source has building blocks, streets and registered prices. It has no seller or buyer names or unit numbers in its published schema. Use the data for the documented research and follow the source's terms; it is not anonymized synthetic data.

**These are newer snapshots than those behind the archived 2.7% and 4.2% results.** They support running the portable 2026 benchmark. They do not prove exact reproduction of the historical scores. The earlier local source under the unresolved authorization conflict is not included or read here.
