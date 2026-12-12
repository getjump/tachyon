# Brand and design system

One mark, one hue, graphite neutrals and numbers in mono. This page is the
reference for anything that shows the project: the desktop app, the README,
the docs site, release images and slides.

## Sources

| file | what |
|---|---|
| `rust/tachyon-desktop/brand/*.svg` | the mark: `mark`, `mark-mono`, `app-icon`, `tray-tile`, `tray-tile-idle` |
| `rust/tachyon-desktop/brand/render.sh` | renders the app and tray icons into `rust/tachyon-desktop/icons/` |
| `rust/tachyon-desktop/ui/tokens.css` | colour, type, spacing, radius, shadow and motion tokens; the values below come from it |
| `tools/brand/wake.html`, `tools/brand/banner.html` | sources of the social preview and the README banner |
| `tools/brand/render.sh` | renders `docs/assets/social-preview.png` (1280x640) and `docs/assets/banner.png` (2560x640) |

A change to a token edits `tokens.css` first, then this page.

## The mark

A star with a fading tail that draws a T. The star is the tachyon, in the top
right corner; its tail runs left as the crossbar, and a second tail falls from
the crossbar as the stem. Both tails are wedges, widest next to the star or
the crossbar and narrowing to a round tip, and the whole mark leans 12
degrees, the way the particle moves. It reads twice: a shooting star, and the
name's initial.

- The star sits in a ring of the ground colour that parts it from its tail.
  It is photon white on the app icon, the tray tiles and in large images; it
  is cherenkov cyan in `mark.svg`.
- The tails fade toward their tips only on the app icon. Everywhere else they
  are solid.
- Clear space is the star's diameter on every side. Minimum size is 16 px; at
  32 px and below use the `mark-mono` or `tray-tile` geometry (thicker tails,
  a larger star).
- On light ground the tails are `cherenkov-deep`.
- Never rotate or mirror the mark, move the star, colour the two tails
  differently, add gradients, or put the mark on cherenkov cyan.

## Wordmark

`tachyon`, lower case, in Space Grotesk 600 upright, tracking -0.04em.
Photon (`#e9fbff`) on dark ground, `graphite-950` on light.

- Horizontal lockup: the mark is about 0.9 of the wordmark's font size tall,
  with a gap of a quarter of the mark's height, centred vertically.
- Stacked lockup: the mark above the wordmark, centred, the wordmark about
  0.6 of the mark's height.
- Space Grotesk is under the SIL Open Font License, so the wordmark can be
  outlined into an SVG. The app itself does not load it (see Type).

## Colour

Dark is the primary theme: tachyon lives next to terminals and the menu bar.
Light follows the OS setting.

| token | value | use |
|---|---|---|
| `graphite-950` | `#0b0e13` | dark ground; the app icon and tray tile; text on a cherenkov fill |
| `graphite-900` | `#11151c` | dark surface: cards, panels |
| `graphite-850` | `#171c24` | dark raised surface: popovers, inputs |
| `graphite-800` | `#1d232d` | dark hover surface |
| `graphite-700` | `#2a313c` | dark 1 px border |
| `graphite-500` | `#6b7585` | faint ink on dark, the stopped tray mark; never information |
| `graphite-300` | `#a3acb9` | muted ink on dark |
| `graphite-100` | `#e4e7ec` | ink on dark |
| `paper` | `#f5f6f8` | light ground |
| `white` | `#ffffff` | light surfaces |
| `cherenkov` | `#2fc4f2` | the one brand hue: primary action, focus, links, active state on dark; the mark |
| `cherenkov-deep` | `#0a6fa8` | cherenkov on light ground: text, links, button fill (5.0 to 5.5:1) |
| `photon` | `#e9fbff` | the star on the app icon and tray tile; the wordmark on dark |
| `ok`, `ok-deep` | `#34c27f`, `#13784a` | server running, download complete |
| `warn`, `warn-deep` | `#f2a93b`, `#8f5200` | warnings such as low memory or a busy port |
| `err`, `err-deep` | `#f25f6b`, `#b42633` | server or download failed |

The `-deep` variant of each colour is for light ground. The app uses them
through semantic tokens that switch with the theme: `bg`, `surface`,
`surface-raised`, `surface-hover`, `border`, `ink`, `ink-muted`, `ink-faint`,
`accent`, `accent-ink`, `accent-text`, `accent-wash`, `signal-ok`,
`signal-warn`, `signal-err`, `focus`.

- One accent per view. Signal colours only ever mean a server or download
  state, and always come with a text label: "Running", "Port busy",
  "Failed".
- `ink`, `ink-muted`, `accent-text` and the signals hold 4.5:1 on `bg` and
  every surface in both themes. `ink-faint` (about 3:1) is for placeholders
  and decoration only.
- Cards are separated by a 1 px `border`, not shadows; `shadow-pop` is for
  popovers and menus.

## Type

- The app uses system stacks only (`--font-sans`, `--font-mono`: SF on
  macOS, Segoe UI Variable on Windows, Cantarell or Ubuntu on Linux), so it
  stays light and native. Scale: display 26/32 600, title 16/22 600, body
  13/19, small 12/16, label 11/14 600, mono 12/18, metric 22/26 600 mono.
- Numbers that change (tokens/s, GB, latency) are set in mono with tabular
  figures.
- Images (social preview, banner, slides, release cards) use open fonts
  only: Space Grotesk 600 for the wordmark, Space Grotesk 500 for taglines,
  JetBrains Mono for commands and numbers. Never SF: its licence limits it to
  Apple platform interfaces.

## Spacing, radius, motion

- A 4 px grid: `space-1` 4, `space-2` 8, `space-3` 12, `space-4` 16,
  `space-6` 24, `space-8` 32.
- Radius: `radius-sm` 6 for controls, `radius-md` 10 for cards, `radius-lg`
  14 for panels and the tray tile, `radius-pill` for status chips.
- Motion: 120 to 180 ms on `cubic-bezier(0.2, 0.8, 0.2, 1)`. Never bouncy.

## Voice

- Plain, terse, technical English in sentence case. No exclamation marks, no
  emoji, no marketing adjectives.
- Say what happened and what to do next, with numbers: "Downloaded 32.2 GB
  in 6 min". "Port 9000 is busy: another server is running."
- Name things as the user sees them: model ids, ports, GB, tokens/s. Buttons
  are verbs: "Start server", "Download", "Connect agent".

## Images

The social preview and the README banner share one composition, "Wake": the
mark is the picture. It is drawn large on `graphite-950` with the star in the
top right and the stem cropped by the frame; thin 2 px lines continue the
crossbar to the left as the particle's wake, the middle one cherenkov and the
others `graphite-700` and `graphite-800`. The wordmark and tagline sit at the
left. No glows, gradients or photographs.

To change the tagline or a colour, edit `tools/brand/wake.html` or
`tools/brand/banner.html` and run `tools/brand/render.sh` (headless Chrome;
fonts load from Google Fonts at render time). Upload
`docs/assets/social-preview.png` in the repository's Settings, General,
Social preview.
