# Contributing

People and AI agents are both welcome. [AGENTS.md](AGENTS.md) maps the code, and [docs/HISTORY.md](docs/HISTORY.md) lists what has been tried already. The helper scripts are listed in [tools/README.md](tools/README.md).

## Things to work on

- **Speed:** profile `stardust bench` and make the slow parts faster
- **Bugs:** crashes, losses on time, or anything a chess GUI trips over
- **Tests:** more coverage for the search and the web server
- **Website:** features and polish in `web/`
- **Docs:** fix anything that confused you

The networks are trained by the maintainer; ideas for them are welcome as [issues](https://github.com/farilyaz/Stardust/issues/new/choose).

## Rules

1. Run `cargo fmt`, `cargo clippy --all-targets` and `cargo test` before opening a pull request.
2. If a change touches playing strength, include a match result. It goes in only if it wins:

   ```bash
   stardust versus --a ./new --b ./old --tc 10+0.1 --pairs 500
   ```

3. Keep pull requests small, with one change each.
4. Learn from other engines' ideas, but don't copy their code, tuned numbers or networks.

Contributions are released under the [GNU GPL, version 3](LICENSE), like the rest of the project.
