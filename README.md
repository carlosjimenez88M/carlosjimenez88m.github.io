# Carlos Daniel Jiménez

Personal site and blog of Carlos Daniel Jiménez, AI engineer. Essays, talks, and
data on where AI loses the thread, tested with songs and with his own code. Until
December 2026 it was called The Probability Engine.

**Live:** https://carlosdanieljimenez.com/

The menu has two sections of essays, **Engineering** and **Music & Text**, plus
**Speaking** and **About**. Edge AI keeps its own page inside Engineering.

Built with [Hugo](https://gohugo.io/) and the [PaperMod](https://github.com/adityatelange/hugo-PaperMod)
theme, deployed to GitHub Pages.

---

## Repository layout

```
.
├── content/                # Markdown source for posts and pages
│   ├── post/               # Essays (one .md per post)
│   ├── about.md            # /about/  (single source — no duplicates)
│   ├── speaking.md         # Talks and topics
│   ├── work-with-me.md     # Scoped consulting offer
│   ├── experiments.md      # Designs, outputs, and evidence status
│   ├── research-notes.md   # Methods and dated correction log
│   ├── narrative-arcs.md   # Line pages (layout: hub), one per line
│   ├── ai-engineering.md
│   └── edge-ai.md
├── data/lines.yaml         # The sections and the section of each earlier essay
├── data/talks.yaml         # Talks with open slides or code, for the home page and /speaking/
├── layouts/                # Theme overrides
│   ├── post/list.html      # Complete archive, with a filter by line
│   ├── _default/           # front (home page of both languages), single, hub, work, and the image hook
│   ├── shortcodes/figure.html # Numbered figures
│   └── partials/           # header, footer, search, lines/, figures/
├── assets/css/extended/    # custom.css (design) and fonts.css
├── static/fonts/           # Newsreader, Inter, and JetBrains Mono (SIL OFL)
├── static/img/             # Images (served at /img/...)
├── tidytuesday/            # Data-analysis projects behind the music posts
├── themes/PaperMod/        # Theme (only PaperMod is used)
└── hugo.toml               # Site configuration
```

Images go in `static/img/`. Compiled output (`public/`) is never committed.

---

## Local development

```bash
# Live preview at http://localhost:1313 (includes drafts)
hugo server -D

# Production build into public/
hugo --gc --minify

# Search index (GitHub Actions does this on each deploy)
npx --yes pagefind@1.6.0 --site public
```

## Publishing

Open a pull request against `master`. GitHub Actions builds the site on the pull
request, and merging it publishes: `.github/workflows/pages.yml` builds Hugo and
the search index, and deploys them to GitHub Pages. A daily rebuild publishes
essays whose `publishDate` has arrived.

See [research/luck/README.md](research/luck/README.md) for the research,
reproduction instructions, and release record of **A Statistical Account of
Luck**, published in October 2026.

---

## Writing a new post

```bash
hugo new post/my-new-post.md
```

Front matter used across posts:

```yaml
---
author: Carlos Daniel Jiménez
date: 2026-06-16
title: "..."
categories: ["Music Analysis", "LLMs"]
tags: ["nlp", "embeddings", "..."]
primary_line: narrative-arcs   # or ai-engineering, edge-ai, archive
bridge_line: ai-engineering    # optional: also relevant to this line
---
```

`primary_line` decides the section page that lists the essay and its color.
`featured` in `content/_index.md` and `content/_index.es.md` sets the essay behind
the main button of the home page, by file name.

The site is offered in English and Spanish, as equals. `post.md` and `post.es.md`
are the same page in two languages; when the file names differ, give both the
same `translationKey`. Home lists, counts, line pages, the archive, search,
hreflang, and the language switch pick up a translation as soon as its file
exists. Until then the other version is listed and marked.

Figures use `{{< figure class="wide" src="..." alt="..." caption="..." >}}`. They
are numbered and link to the full file. When `name-mobile.svg` exists beside
`name.svg`, phones get that version; other wide figures scroll sideways.

Music posts pair with an analysis folder under `tidytuesday/` (Python notebooks +
scripts that produce the figures the post embeds from `/tidytuesday/<slug>/`).
The explicit static mount in `hugo.toml` publishes the referenced figures and
interactive Beatles graph from those folders, including on a clean build.
When adding new public analysis assets, extend its `files` list (formerly `includeFiles`); do not
mount the entire research tree (datasets and notebooks are not site assets).
MLOps figures under `content/mlops/img/` are served at `/mlops/img/`; use those
root-relative URLs in posts rather than `img/...` relative to the article.

---

## Secrets

API keys and credentials live in a local `.env` that is **git-ignored** — see
`.gitignore`. Never commit `.env`, `*.key`, `*.pem`, or service-account JSON.

---

## Editorial and distribution workflow

- [LinkedIn and X plan](docs/visibilidad-linkedin-x.md): four weeks of posts, profile copy, and UTM links.
- [Measurement and publishing](docs/medicion-y-publicacion.md): optional GA4 setup, event meanings, and deployment boundaries.
- Run `python3 scripts/audit_editorial_exports.py` to regenerate the file-inspection provenance summary; this makes no model calls.
- Run `python3 scripts/create_social_cards.py` with Pillow to regenerate sharing images. The PNGs are committed under `static/img/social/`.

Long essays can include a reading guide in their front matter:

```yaml
readerGuide:
  summary: "The question, what the essay examines, and what the reader can learn."
  scope: "The corpus, evidence status, and limits of the conclusion."
  resources:
    - label: "Inspect the experiment"
      url: "/experiments/"
```

Keep corrections dated with `lastmod` and a visible `editorialNote`; record substantive changes in `content/research-notes.md`. Do not describe a stored-output inspection as a new model run or human validation.

## Contact

- **Email:** danieljimenez88m@gmail.com
- **GitHub:** [@carlosjimenez88M](https://github.com/carlosjimenez88M)
- **LinkedIn:** [djimenezm](https://www.linkedin.com/in/djimenezm)
- **X:** [@DanielJimenezM9](https://x.com/DanielJimenezM9)

Content © Carlos Daniel Jiménez.
