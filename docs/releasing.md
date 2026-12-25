# Releasing

The workflow **Release** in the Actions tab builds `mod_version` and publishes both jars in one GitHub release, tagged
`v<version>`. If you tick them, it then uploads the same jars to CurseForge and Modrinth, with GeckoLib as a required dependency.

1. `mod_version` in `gradle.properties` names the release. Raise it only if that version is already published. Its notes are in
   `changelogs/<version>.md`, below a heading that ends in the version, and go to all three sites as they are.
2. Run `python tools/check.py` and push to `master`. The workflow runs the unit tests only, not the game tests.
3. Run the workflow with `dry_run` ticked, as it is by default. It shows the notes and uploads, and keeps the jars to try out.
4. Run it again without `dry_run`. This works on `master` only.

After a new release, the workflow **Browser guide** starts the game on GitHub, lets it write down its field guide
(`tools/browser_guide.py`) and adds that to the release as `waterwildlife-<version>-browser-guide-format<n>.zip`. The
[browser version](https://fenrir-netz.duckdns.org/games/minecraft/water-wildlife) finds it there within an hour. If that failed, run
Browser guide by hand with the tag of the release. Without a tag it only shows whether it works.

Each site is set up once. Tokens are repository secrets (Settings > Secrets and variables > Actions):

| Site | In `gradle.properties` | Secret |
| --- | --- | --- |
| GitHub | | none needed |
| CurseForge | `curseforge_project_id` | `CURSEFORGE_API_TOKEN`, from <https://legacy.curseforge.com/account/api-tokens> |
| Modrinth | `modrinth_project_id`, empty until there is a project | `MODRINTH_API_TOKEN`, from <https://modrinth.com/settings/pats> with the scope "Create versions" |

If an upload fails, or a site is to follow later, run the workflow again for the same version: it takes the jars from the GitHub
release and sends only what is missing. If it is not known whether a file arrived, it stops there. Look for the
file on the site, also among those awaiting approval, and tick `retry_unconfirmed` only if it is not there.
