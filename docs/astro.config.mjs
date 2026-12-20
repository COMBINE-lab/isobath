// @ts-check
import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';

// Published to the `gh-pages` branch and served at https://combine-lab.github.io/isobath/
// (see .github/workflows/deploy-docs.yml). Links between pages include the `/isobath` base.
export default defineConfig({
	site: 'https://combine-lab.github.io',
	base: '/isobath',
	integrations: [
		starlight({
			title: 'isobath',
			description:
				'Unifying long-read isoform discovery, quantification, and cohort inference in a splice-graph path mixture.',
			favicon: '/favicon.svg',
			logo: {
				light: './src/assets/isobath-horizontal.svg',
				dark: './src/assets/isobath-horizontal-dark.svg',
				replacesTitle: true,
			},
			social: [
				{ icon: 'github', label: 'GitHub', href: 'https://github.com/COMBINE-lab/isobath' },
			],
			editLink: {
				baseUrl: 'https://github.com/COMBINE-lab/isobath/edit/main/docs/',
			},
			customCss: ['./src/styles/custom.css'],
			sidebar: [
				{
					label: 'Getting started',
					items: [
						{ label: 'Installation', slug: 'getting-started/installation' },
						{ label: 'Usage examples', slug: 'getting-started/usage-examples' },
					],
				},
				{
					label: 'Guides',
					items: [
						{ label: 'Aligning with Spearfish', slug: 'guides/spearfish-alignment' },
						{ label: 'Assembly modes and presets', slug: 'guides/assembly-modes' },
						{ label: 'Path-space model and boundaries', slug: 'guides/model-and-boundaries' },
						{ label: 'Structural priors and self-training', slug: 'guides/structural-priors' },
						{ label: 'Multi-sample cohorts', slug: 'guides/cohorts' },
						{ label: 'Quantification and Oarfish', slug: 'guides/quantification-and-oarfish' },
					],
				},
				{
					label: 'Reference',
					items: [
						{ label: 'Command-line options', slug: 'reference/command-line' },
						{ label: 'Output files', slug: 'reference/output' },
						{
							label: 'Releases',
							link: 'https://github.com/COMBINE-lab/isobath/releases',
							attrs: { target: '_blank' },
						},
					],
				},
			],
		}),
	],
});
