# isobath documentation

The source of the `isobath` website, https://combine-lab.github.io/isobath/, built with
[Astro](https://astro.build) and its [Starlight](https://starlight.astro.build) documentation theme.

Pages are Markdown (or MDX) files under `src/content/docs/`; the sidebar is configured in
`astro.config.mjs`. Internal links between pages include the site's `/isobath` base, e.g.
`[Output files](/isobath/reference/output/)`.

To preview locally (Node.js 20 or 22):

```sh
cd docs
npm ci
npm run dev       # live preview at http://localhost:4321/isobath/
npm run build     # static site in dist/
```

Pushes to `main` that touch `docs/` build the site and publish it to the `gh-pages` branch
(`.github/workflows/deploy-docs.yml`); pull requests that touch `docs/` build without publishing.
