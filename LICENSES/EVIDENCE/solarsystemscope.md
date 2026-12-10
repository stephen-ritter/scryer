# Solar System Scope — where the CC BY 4.0 grant comes from

Source of every file in `assets/`. The grant is stated on the page that
publishes the download links, including all ten files we ship:

> Distributed under Attribution 4.0 International license:
> You may use, adapt, and share these textures for any purpose, even
> commercially.

— <https://www.solarsystemscope.com/textures/>

The quoted block links to <https://creativecommons.org/licenses/by/4.0/>, the
only Creative Commons reference on the page, and there is no
non-commercial, resale or redistribution wording anywhere on it. Attribution
runs to the site, made by INOVE (<https://inove.eu.com/>); no preferred
credit line is published, so `LICENSES/ATTRIBUTION.txt` names the work, the
source, the licence, and that the files are unmodified.

## Read when, and how to read it again

| Reading | Captured | SHA-256 |
| --- | --- | --- |
| <http://web.archive.org/web/20261207013247/https://www.solarsystemscope.com/textures/> | 2026-12-07 | `473bead8ea714094e4d4c75d3a7035411fa07fbed68f36adce954637db8c7372` |
| <http://web.archive.org/web/20261112194958/https://www.solarsystemscope.com/textures/> | 2026-11-12 | `beb753228e5337e107d3b539158317692568c9067bf8a4d388e3871378d21e06` |
| <http://web.archive.org/web/20160312151142/http://www.solarsystemscope.com/textures> | 2016-03-12 | `0a45fbc47cbe2592b010488074dfafb05ac746bee809fc6cc3c8bc6a71406454` |

Each archived copy carries the quoted sentence verbatim, so the grant long
predates the assets, which were fetched 2026-12-09. The hashes let a later
reader confirm the archived page still says what this file records.

    curl -s https://www.solarsystemscope.com/textures/ | grep -A1 "Distributed under"
    curl -s "http://web.archive.org/web/20160312151142/http://www.solarsystemscope.com/textures" \
      | grep -A1 "Distributed under"

The live page is dynamic, so only the archived captures are hashed.
