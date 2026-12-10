# Scene asset licenses

Every file under `assets/` is an equirectangular projection from *Solar
System Scope* (https://www.solarsystemscope.com/textures/), used unmodified
under **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/). Each
file's name, sha256, licence, attribution and source url is one row of
`assets/MANIFEST`; `Catalog::load` rejects a file whose bytes disagree with
its row, and `scripts/fetch_assets.sh --verify` checks the whole set.

`LICENSES/ATTRIBUTION.txt` holds the credit text CC BY 4.0 requires a
distribution to carry, and `LICENSES/EVIDENCE/solarsystemscope.md` records
where and when the licence was read, so a licence claim never rests on the
manifest alone.

## Adding an asset

Add the file, then a manifest row: name, file, sha256, SPDX licence,
attribution, source url. The licence must permit redistribution, and the
source must be a host `scripts/check_provenance.sh` approves — it also
insists that every licensor named in the manifest appears in
`ATTRIBUTION.txt`, in the same commit.
