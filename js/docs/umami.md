# Usage counts with Umami

The published site can count how people use it, with Umami Cloud. It counts the clicks on the run buttons and the
outcome of each run. It counts the movies that open, with their rounded sizes, and the drops that open no movie. It
also counts the pipelines that start. `src/analytics.js` sends these events. The section "Usage counts" of
`docs/ui.md` lists them with their properties. The counts stay off until you do the steps below.

## Turn on the counts

1. Open `https://cloud.umami.is` and make an account. The free Hobby plan counts up to 100,000 events per month and
   keeps them for 6 months. A visit with a full run sends 10 to 20 events.
2. In the dashboard, click "Add website". Type a name, and the domain of the published site without `https://` and
   without a path.
3. Open the settings of the new website. The section "Tracking code" shows a script tag. Copy the value of its
   attribute `data-website-id`: a UUID, for example `94db1cb1-74f4-4a40-ad6c-962362670409`.
4. In the repository on GitHub, open Settings > Secrets and variables > Actions, then the tab "Variables". Click
   "New repository variable". Name: `UMAMI_WEBSITE_ID`. Value: the website ID. Use a variable, not a secret: the ID
   is in the HTML of the published page.
5. Push to `main`. The workflow `../../.github/workflows/site-deploy.yml` gives the variable to `build_site.py`, which
   adds the script of Umami at the end of the `<head>` of `js/index.html`:

```html
<script defer src="https://cloud.umami.is/script.js" data-website-id="94db1cb1-74f4-4a40-ad6c-962362670409"></script>
```

`build_site.py` stops with an error if the variable is not a UUID.

## Check that the site counts

1. Open the published site in a browser without an ad blocker, or turn the ad blocker off for the site.
2. Look at the source of the page: the `<head>` holds the script tag of step 5.
3. In Umami, the realtime view of the website shows the visit.
4. Drop a movie, start it and run a step. The Events page of the website shows `movie opened`, `start`, `run` and
   `run done`. For the counts of each step, open an event and look at the values of its property `step`.

## What counts and what does not

- Only the site of a push to `main` loads the script. The previews of pull requests (`ver/<branch>/`), the tests and
  a site that you build on your computer load no script and send no events. Do not set `UMAMI_WEBSITE_ID` in your
  shell.
- Ad blockers such as uBlock Origin block the requests to `umami.is`. So the counts are lower limits, but ratios such
  as one-photon against two-photon stay useful.
- The events hold no file names, no paths, no error messages and no values of the movies. The collapsed section
  "Usage analytics" of the start dialog (`src/ui/start_dialog.js`) tells visitors what the site counts. Change its
  text when you count a new kind of thing.

## Turn off the counts

Delete the repository variable `UMAMI_WEBSITE_ID` and push to `main`. The site of that deploy loads no script of
Umami.

## A proxy against ad blockers

A proxy on a domain of the site prevents the block. It serves the script of Umami and receives the events, and sends
both to Umami Cloud. Ad blockers catch two requests: the script, `https://cloud.umami.is/script.js`, and the events,
`https://cloud.umami.is/api/send`. The proxy must forward both. Give its paths neutral names, without "umami",
"analytics" or "tracking".

With a proxy, change `UMAMI_SCRIPT` in `build_site.py` to the address of the script on the proxy. The script sends
the events to the host that it came from. Its attribute `data-host-url` sends them to another host.
