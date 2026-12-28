# Licensing

`SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial`

This project is dual-licensed. You pick one of two licenses:

1. **GNU Affero General Public License, version 3 only** (AGPL-3.0-only). The full text is in [LICENSE](LICENSE).
   It is free and open to everyone.
2. **A commercial license**, for companies that cannot or do not want to meet the AGPL's obligations.
   [COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md) is the template such an agreement starts from.

Copyright (C) 2026 Jürgen Kozyrev.

This page is a plain-language summary, not legal advice. Where it and the license text disagree, the license text
wins.

## What the AGPL means for you

- **Running it for yourself is fine.** You can use and change the engine on your own machines without publishing
  anything, as long as you are the only one using your changed version.
- **Distributing it means sharing the source.** If you give the software to someone else, changed or not, you give
  them the complete source under the AGPL too.
- **Serving it over a network means sharing the source.** If other people use your modified version over a
  network (for example through the OpenAI-compatible server), you must offer them the complete source
  of that modified version under the AGPL. This is the part that sets the AGPL apart from the GPL.
- **What you build on it follows the same license.** A work that includes or is derived from this code is covered by
  the AGPL as a whole.

Programs that only talk to the server over its network API are covered by an additional permission, see
[ADDITIONAL-PERMISSIONS.md](ADDITIONAL-PERMISSIONS.md).

## Use inside one organization

If the employees of one organization use a modified version over its network, the author reads them as users
interacting with it remotely (AGPL section 13). The organization then offers those employees the source of the
modified version. It does not need to publish it to anyone else. This is the author's reading, not a ruling. If you
are unsure, a commercial license is available.

## Who needs the commercial license

You need it if you want to do any of the following without publishing your source under the AGPL:

- ship the engine, or something built from it, inside a closed-source product;
- run a hosted service on a modified version and keep the changes private;
- embed it in proprietary hardware or software, such as an appliance or a workstation image;
- use the proprietary components of the official builds with a changed engine or inside your own product.

## What the commercial license gives

- The right to use, modify and distribute the software without the AGPL's obligations, on the terms agreed.
- Optionally, support or consulting, agreed per deal.

## How to ask

Open an issue in this repository or contact the author through the GitHub profile.

## Earlier versions

Versions published before 2026-11-17, 00:00 CET (Berlin time), up to commit `b420997d`, were released under the
Apache License 2.0 and stay under it for everyone who has a copy. The dual license applies from commit `da4b5664`
onwards.

## Third-party code

Code from other projects keeps its own license. Neither the AGPL nor the commercial license changes that.

| Path | Project | License |
|---|---|---|
| `third_party/httplib/` | cpp-httplib | MIT |
| `third_party/json/` | nlohmann/json | MIT |
| `third_party/minja/` | minja (with local patches, listed in `third_party/VERSIONS`) | MIT |
| `third_party/stb/` | stb_image (with local patches, listed in `third_party/VERSIONS`) | MIT or public domain |
| `third_party/dr_libs/` | dr_mp3, dr_flac | MIT No Attribution or public domain |
| the function `exp_torch` (`src/common/exp_torch.h`, the kernels and tests that hold it) | follows the single precision exp of [SLEEF](https://github.com/shibatch/sleef) | BSL-1.0 ([text](LICENSES/BSL-1.0.txt)) |
| `tools/oracle/third_party/kolibri1/` | a transformers port of Aleph Alpha's vLLM plugin | Apache-2.0 |
| `tools/oracle/third_party/kolibri1_1/` | a transformers port of Aleph Alpha's vLLM plugin | Apache-2.0 |

A file that names another license in its own `SPDX-License-Identifier` header stays under that license. Today these are
`tools/oracle/dflash_ref.py` and `tools/oracle/kolibri_ref.py`, which follow Apache-2.0 reference code closely.

### In the Docker image and tarball

The official Docker image and Linux tarball are free to use, for companies too. They hold three kinds of parts:

| Part | License |
|---|---|
| The engine, built from this repository | AGPL-3.0-only or a commercial license, as above |
| Additional proprietary components, compiled | [their own license](LICENSES/LicenseRef-Proprietary-Components.txt): free to use as part of an official build; their source is not published |
| Third-party software: GCC's runtime libraries, and in the image glibc, Intel's Level Zero loader and GPU driver, and Ubuntu base packages | their own licenses, listed with their sources in [THIRD-PARTY-NOTICES](THIRD-PARTY-NOTICES) |

You can run an official build on as many machines as you like and pass it on unchanged. A build you make from this
repository holds no proprietary components. The license files are in `/opt/b70/` in the image and at the top of the
tarball.

Model weights are not part of this repository and carry the licenses of their publishers.
