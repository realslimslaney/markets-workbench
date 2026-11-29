# Security policy

## Report a vulnerability

Please report security problems privately through GitHub: open the repository's
**Security** tab and select **Report a vulnerability**. Do not open a public issue for a
vulnerability. Include the affected file or page, the steps to reproduce it and what an
attacker could do.

You should get a reply within a week. Fixes are released as soon as they are ready, and
reporters are credited unless they ask not to be.

## Supported versions

Only the latest release on the `main` branch receives fixes.

## Scope

markets-workbench runs locally and reads files you write. Reports of interest include:

- a way for a workspace file, a cached response or a data provider's reply to run code or
  write outside the project folder;
- API keys or tokens exposed in logs, outputs, downloads or error messages;
- secrets or private data committed to the repository or its history;
- unsafe defaults in the GitHub Actions workflows.

If you find a leaked key of your own, revoke it with its provider first.
