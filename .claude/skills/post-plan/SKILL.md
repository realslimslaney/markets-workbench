---
name: post-plan
description: Post the current session's plan to GitHub - comment it on the open issue or pull request that covers the same work, or open a new issue when none does. Use when the user says post-plan or asks to post or share a plan on GitHub.
---

# Post the plan to GitHub

Publish the session's plan where the work is tracked. Never commit or push in this
workflow.

## Steps

1. **Find the plan.** Use the plan file the client reports for this session; Claude
   Code's plan mode gives its path. Otherwise ask the user which file to post. If the
   plan exists only in the conversation, offer to write it to a temporary file outside
   the repository. Read the plan and take its title (the first `# ` heading) and three
   to six keywords: modules, features, recipes.
2. **Check that it is safe to publish.** Skim the plan for anything that should not be
   public: API keys or tokens, `.env` contents, local paths or user names, quotes from
   Yahoo Finance, Databento, Schwab or OPRA, the user's own valuations or positions from
   `workspace/`, costs, or personal details. Remove what the user agrees to drop, and
   ask before posting whenever you are unsure.
3. **Check the tools.** Run `gh auth status`. If `gh` is missing or not signed in, stop
   and tell the user.
4. **Search open work.**

   ```sh
   gh issue list --state open --search "<keywords>" --json number,title,url
   gh pr list --state open --search "<keywords>" --json number,title,url
   ```

   Judge relevance by whether the issue or pull request covers the same work, not by
   keyword overlap. Comment only on open items.
5. **Post.** Write the body to a temporary file outside the repository and always pass
   it with `--body-file`, since shell quoting mangles inline Markdown.
   - One clearly matching item: start the body with one line such as "Plan for this
     work:", then run `gh issue comment <number> --body-file <file>` or
     `gh pr comment <number> --body-file <file>`.
   - Several candidates: list them and let the user pick one or a new issue.
   - None: `gh issue create --title "<plan title>" --body-file <file>`.

   Add labels, assignees, milestones or projects only when the user asks.
6. **Report** the URL of the comment or issue, and delete the temporary file.
