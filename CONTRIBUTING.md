# Contributing

Thank you for looking. This project is young and moving fast.

**Where things stand, and what to do next:** [docs/STATUS.md](docs/STATUS.md).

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

## Tests that need a real graphics card

GitHub runs every test on each pull request, on a machine without a graphics card: a program (Mesa's llvmpipe) draws
there instead. These few cannot be judged that way and are skipped there. Run them on a computer with a card before a
merge, with `.\entheoloom test -m real_card`:

- `test_cost_of_a_curved_surface`, `test_cost_of_an_extra_output_at_1280x800`,
  `test_cost_of_the_mapping_pass_at_1280x800`, `test_32_instances_at_720p_are_cheap`: limits of milliseconds a frame.
- `test_readback_poll_never_waits_for_a_busy_gpu`: needs a card that is still busy when it is asked.
- `test_real_spout_on_one_card_does_not_go_through_system_memory`,
  `test_another_process_receives_the_picture_the_right_way_up_and_the_sender_goes_when_switched_off`: need OpenGL and
  DirectX to share pictures.

A test gets the mark `@pytest.mark.real_card("why")` only for such a reason, never because it fails, and is added here.
