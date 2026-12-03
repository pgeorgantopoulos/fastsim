# IACM / TURING: portable Beamer slides

Six approved content slides. All plots and diagrams are prebuilt PDF figures; the reactor schematic and original logos are included. Building the slides does not run Python, machine-learning code or plotting tools, and does not require the original research datasets or model checkpoints.

## Build the standalone deck

Use **LuaLaTeX**, with a normal TeX Live / MacTeX installation containing Beamer, Metropolis, `kpfonts-otf`, `mathtools`, TikZ, `adjustbox`, `booktabs` and `colortbl`. The KpRoman / KpMath fonts come from the TeX package, not from a personal font installation.

From this extracted directory run `sh build.sh`, or create a `build` directory and run twice:

```sh
lualatex -no-shell-escape -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
```

The result is `build/main.pdf`. On Overleaf, upload the folder and select LuaLaTeX with `main.tex` as the main document. The included `IACM_TURING_use_cases.pdf` is the ready-to-use six-slide PDF.

## Insert the editable slide source into a larger Beamer presentation

Copy this whole folder into the larger project as `iacm-turing/`. In the larger presentation's preamble add:

```tex
\newcommand{\TuringSlidesPath}{iacm-turing/}
\input{iacm-turing/turing-preamble.tex}
```

At the desired place **inside** its document add:

```tex
\input{iacm-turing/turing-slides.tex}
```

The frame file has no document wrapper and does not select a theme. The host presentation supplies its theme and slide numbering. The helper commands and colours are prefixed with `Turing` to avoid collisions. Keep the figures folder alongside the source. The supplied layout uses 16:9 and a 10 pt Beamer class; different host fonts or margins may change line wrapping.

## Files

- `main.tex`: standalone wrapper using the original University of Crete / FORTH theme.
- `turing-slides.tex`: the six reusable frames.
- `turing-preamble.tex`: required packages, colours and uniquely named helpers.
- `figures/`: frozen plots and diagrams, plus the provider schematic. These files are used directly by the slides.
- `logos/` and `beamerthemeuoc.sty`: the supplied theme and original logos.
- `SOURCES.md` and `provenance/`: scientific source identifiers and exact result metadata. These are documentation, not build dependencies.
- `figure_sources/`: optional editable TeX sources for the five vector charts/diagrams and the small plotted data table. Rebuilding them is unnecessary for compilation or integration.
- `notes.tex`: optional speaker-notes wrapper; compile it instead of `main.tex` to display notes beside the slides.

There are no laptop-specific paths in this package.
