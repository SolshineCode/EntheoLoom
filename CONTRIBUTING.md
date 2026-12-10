# Contributing

Thank you for looking. This project is young and moving fast.

**Where it is going:** read [docs/ROADMAP.md](docs/ROADMAP.md). Work toward any horizon there is welcome, and so is
your own vision of what this instrument could be. Changes are merged when they fit the vision and its principles:
they widen what can be expressed, keep the performer (human or AI) in control, keep the audience safe, and keep the
show running offline. Artists are contributors too: looks, loop packs, shows and docs count as much as code.

- **Open an issue first** for anything larger than a small fix, so we can agree on the shape.
- **Tests first.** Every behaviour has a test, and every bug fix starts with a test that fails. Pixel tests run on a
  hidden OpenGL context; browser tests run headless.
- **Nothing may flash.** Anything that can change the whole picture quickly must stay behind the output flash
  limiter, with a test for its worst case.
- **The render thread never waits.** No file, network or lock waits in `Engine.frame`, `Transport.tick` or
  `Compositor.render`.
- **Plain words** in the panel and the docs. A performer in a dark booth should understand every label.
- By contributing you agree that your contribution is licensed under AGPL-3.0-or-later.
