# Bundled Fonts

- `NotoSansSC-Regular.otf`: Noto Sans SC (Simplified Chinese subset), used by the Flask Web UI so that Chinese text renders consistently on any device without relying on system CJK fonts.
- License: **SIL Open Font License 1.1** (see `OFL.txt`), free for personal and commercial use.
- Source: https://github.com/notofonts/noto-cjk (`Sans/SubsetOTF/SC/NotoSansSC-Regular.otf`)

The Web UI serves this directory through `/fonts/<filename>` and loads it in `web/static/style.css` via `@font-face`.
