# Additional permissions

`SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial`

These are additional permissions under section 7 of the GNU Affero General Public License, version 3, granted by
the copyright holder, Jürgen Kozyrev, for the code the copyright holder owns in this project.

## Programs that use the network API

A program that interacts with the software solely through its network API (the HTTP, OpenAI-compatible API of
`b70-serve`), without including, linking or copying any of its code, is not a work covered by the AGPL. It is not
subject to the AGPL because of that interaction.

## Official builds

The official Docker image and Linux tarball that the copyright holder publishes combine the software with additional
proprietary components (see [LICENSING.md](LICENSING.md)). You may run an official build and pass it on unchanged
without providing the source of those components, and they are not subject to the AGPL because they are in it. The
components have their own license,
[LICENSES/LicenseRef-Proprietary-Components.txt](LICENSES/LicenseRef-Proprietary-Components.txt).

## What the permissions do not cover

- They apply to the copyright holder's code only. They do not change the license of any third-party component
  (see [LICENSING.md](LICENSING.md)).
- A program that includes, links or copies the software's code is not covered by the first permission.
- A changed version of the software combined with the proprietary components is not covered by the second.
- Changes to the software itself stay under the AGPL, including its section 13.

If you convey the software, you may remove these permissions from your copy, as section 7 of the AGPL allows.
