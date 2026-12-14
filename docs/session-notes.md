# Session notes

Hand-off notes for continuing work on this fork. Paste the block below into a new Claude chat to pick up where things were left.

Last updated: 14 Dec 2026.

```
Context: I'm running a personal job-search agent, a fork of sandeep-miriyala/job-finder at
https://github.com/divyansh-chourasia/job-finder.
A Rust agent runs on GitHub Actions 4x/day (10 AM, 1 PM, 4 PM, 8 PM IST). It uses Groq web search +
Google Alerts RSS to find jobs, scores them against profile.json, writes cover letters, and publishes a
dashboard at https://divyansh-chourasia.github.io/job-finder/ (statuses saved in browser localStorage).

Me: Technical Consultant, Payments & Integrations at Razorpay (2.5 yrs). Targets: Solutions /
Implementation / Integration / Forward Deployed Engineer, Solutions Consultant, TAM, and backend-only
developer roles, in India or remote. No frontend, full stack, mobile, UI, or lead/staff/architect roles.

Done so far (Dec 14, 2026):
- GROQ_API_KEY secret, GitHub Pages and the Job Agent workflow are set up and working.
- 8 Google Alerts (RSS) for LinkedIn jobs/posts and solutions/FDE roles are in profile.json alert_feeds (max 10).
- profile.json: summary/searches/good_titles changed to solutions + backend only; new exclude_titles list.
- Agent code (agent/src/main.rs) changes:
  - exclude_titles hard filter on job titles (whole words), also removes matching saved jobs
  - "still open?" check via Groq web search (max_open_checks_per_run = 3, score 60+);
    weak on Foundit/Naukri: it missed 2 closed jobs
  - title cleanup: "Title at Company — Location", site-name suffixes, hiring-post sentences,
    "X is hiring Y", search-tool page views, HTML entities; skips Google Alert articles;
    a post with no summary keeps its full original text as the summary
- docs/cover-letter-templates.md: 4 reusable letters (Backend+GenAI, Backend/API,
  Solutions/Implementation, Customer-facing technical), using only facts from my profile.
- Marked 4 closed jobs (whitefield careers, Simpel Techlabs, DevRev, Google India) as Rejected on the
  dashboard in Chrome.

Open items:
- Enable workflows in the fork's Actions tab so the quality check (rustfmt, clippy, tests) runs.
  New unit tests (excluded_titles, closed_text, messy_titles) haven't run yet, and there's no local Rust.
- Maybe switch the 4 closed jobs from Rejected to "Not interested".
- After 3–4 days: review job quality, tune searches/filters, watch Groq daily limits,
  and maybe use the 2 free Google Alert slots.
```
