# FRIDAY UI color map

This is the single map for changing the look of every current FRIDAY interface. The three applications use different UI technologies, so each has one editable palette file:

| Surface | Edit this palette | Format |
|---|---|---|
| Desktop HUD (Qt/QML) | `frontend/qml/Theme.js` | `#RRGGBB` |
| Web dashboard | `apps/api/dashboard.html`, the `:root` block | CSS hex or `rgba()` |
| Android app | `mobile/app/src/main/res/values/colors.xml` | `#RRGGBB` or `#AARRGGBB` |

After changing a palette value, restart that UI. No backend change or database migration is needed.

## Semantic state mapping

| Meaning | Desktop `Theme.js` | Dashboard CSS | Android `colors.xml` |
|---|---|---|---|
| Default / ready accent | `accentIdle` `#46E6FF` | `--cyan` `#70E5FF` | `accent` `#75E9FF` |
| Thinking / warning | `accentThinking` `#FFC24A` | `--amber` `#FFC46A` | `warning` `#FFC24A` |
| Speaking / success | `accentSpeaking` `#62F7B5` | `--mint` `#68F5C0` | `ok` `#68F5C0` |
| Loading / reconnecting | `accentLoading` `#9FB0C4` | `--soft` `#A4B5C0` | `muted` `#82949D` |
| Offline / failure | `danger` `#FF5D5D` | `--rose` `#FF718D` | `bad` `#FF718D` |
| Voice recording indicator | `recording` `#FF4D4D` | `--rose` | `bad` |

Changing a state color updates the reactor/orb, buttons, status indicators, and other components that consume that semantic token.

## Desktop HUD palette

Edit `frontend/qml/Theme.js`.

| Token | Current value | Used for |
|---|---:|---|
| `background` | `#04070D` | Window, deepest background, dark text on bright buttons |
| `backgroundRaised` | `#080D16` | Background gradient edge |
| `panel` | `#05090F` | Camera and dark panel surfaces |
| `input` | `#070D16` | Message composer |
| `textPrimary` | `#E8F4FF` | Clock, input, primary labels |
| `textSecondary` | `#CFE6FF` | Secondary metrics and values |
| `textBody` | `#DFE8F3` | Conversation body text |
| `textMuted` | `#5D6B80` | Captions, inactive labels, metadata |
| `textSubtle` | `#7D8DA3` | Lower-priority status copy |
| `userBubble` | `#10283D` | User message background |
| `assistantBubble` | `#0B1A26` | FRIDAY message background |
| `systemBubble` | `#3A1F1F` | Error/system message background |
| `userBorder` | `#1D4A66` | User message border |
| `systemBorder` | `#5A2B2B` | Error/system message border |
| `userLabel` | `#5EC8FF` | User message name |

The reactor's realistic material colors remain local because they are not app-theme semantics:

- `ArcReactor.qml`: dark steel `#1C222A`, `#0E1218`, `#05070B`; highlights `#E6ECF2`, `#8C969F`, `#3C444D`.
- `Reactor3D.qml`: chassis `#13161B`, `#474E57`, `#5A626B`, `#0F1216`, `#CFD6DD`, `#0A0C10`, white emitter `#FFFFFF`.
- `ReactorCoils.qml`: steel `#080B0F`, `#2B323B`, `#474F59`, `#222932`, `#06080C`; copper `#5C3013`, `#E9933F`, `#FFCA7A`, `#4F2A12`; highlights `#EEF3F8`, `#98A2AB`, `#454D56`.

Change those only when redesigning the physical reactor material, not when changing the normal app accent.

## Web dashboard palette

Edit the `:root` variables at the top of `apps/api/dashboard.html`.

| Variable | Current value | Used for |
|---|---:|---|
| `--void` | `#05070A` | Page and console background |
| `--surface` | `#090D12` | Base surface |
| `--surface-2` | `#0D131A` | Raised surface |
| `--panel` | `rgba(12,18,25,.78)` | Glass panels |
| `--line` | `rgba(179,221,255,.11)` | Normal borders/grid |
| `--line-hot` | `rgba(111,224,255,.32)` | Focused borders |
| `--text` | `#EEF6FB` | Primary content |
| `--soft` | `#A4B5C0` | Secondary content |
| `--muted` | `#60717C` | Captions and inactive content |
| `--cyan` | `#70E5FF` | Primary accent |
| `--blue` | `#688CFF` | Secondary accent |
| `--mint` | `#68F5C0` | Healthy/success |
| `--amber` | `#FFC46A` | Warning/degraded |
| `--rose` | `#FF718D` | Error/destructive |

`--radius: 22px` is beside the palette and controls the main card corner shape.

## Android palette

Edit `mobile/app/src/main/res/values/colors.xml`. All layout, drawable, icon, glow, bubble, orb, and runtime connection-status colors now reference this file; there are no hidden drawable hex colors.

Core groups:

- Backgrounds: `bg0`, `bg1`, `ink`.
- Brand accents: `accent`, `accent_muted`, `accent_blue`.
- Glass/panels: `glass`, `glass_strong`, `glass_stroke`, `panel`, `panel_stroke`, `composer`, `console`, `console_stroke`, `field_line`.
- Text: `text`, `text_soft`, `text_dim`, `muted`.
- States: `ok`, `warning`, `bad`.
- Chat: `bubble_friday`, `bubble_friday_fill`.
- Decorative gradients: every `bubble_fab_*`, `glow_blue_*`, `glow_cyan_*`, `orb_core_*`, and `orb_ring` token.

Android eight-digit colors use `#AARRGGBB`, where the first two digits are opacity. For example, `#26BFE9FF` is a low-opacity blue fill. CSS eight-digit colors normally use a different order, so do not copy an Android alpha value directly into CSS.

## Safe redesign order

1. Change the five semantic state colors first.
2. Change background and panel colors.
3. Adjust primary/secondary/muted text while checking contrast.
4. Tune decorative glows and reactor metals last.
5. Test ready, listening, thinking, speaking, loading, offline, error, and approval screens on desktop and Android, plus the dashboard at desktop and mobile widths.
