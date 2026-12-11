# Contributing

Humans and AI agents are both welcome. Start with [AGENTS.md](AGENTS.md), which maps every file.

## Things to work on

- **Speed:** profile `stardust bench` and make the hot paths faster
- **Training data:** run self-play on Kaggle ([TRAINING.md](TRAINING.md))
- **The evaluation network:** more training and better settings in `kaggle/train_gpu.py`
- **The search-worthiness network:** better features, labels or training in `src/ranker.rs`
- **Time management:** smarter use of the clock in `src/search.rs`
- **Tests:** more coverage for search and the web server
- **Website:** features and polish in `web/`
- **Docs:** fix anything that confused you

## Rules

1. Run `cargo fmt` and `cargo test` before opening a pull request.
2. If a change touches playing strength, include a match result. It goes in only if it wins:

   ```bash
   stardust versus --a ./new --b ./old --movetime 50 --pairs 500
   ```

3. Keep pull requests small and focused.
