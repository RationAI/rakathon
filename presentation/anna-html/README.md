# Anna: an earlier moment

A seven-scene, three-minute HTML pitch. Open `index.html` directly in a browser. It contains all styling, artwork, icons, and code; there are no remote dependencies. `anna-pitch-backup.pdf` is the static fallback.

## Style and story

Warm paper, graphite-like outlines, muted rose and calm teal. The same illustrated Anna appears throughout. Short captions support the spoken story. The main movements are drawn paths, calendar pages accelerating, an incoming notification, the web app answering a concern, a call waveform, an appointment check, and a group of women appearing around Anna.

There are no photographs in this version. The woman artwork is adapted from the existing repository SVG women, rather than a real patient or an AI-generated photograph.

## Controls

- Right arrow / Space: next reveal or slide.
- Left arrow: previous reveal or slide.
- Home / End: beginning / fully revealed ending.
- F: fullscreen.
- N: rehearsal notes on the current screen. Close these before projecting.
- B: black screen.
- ?: keyboard help.
- Swipe horizontally on touch screens.

On slide 2, the first click starts an eight-second calendar sequence. The next click reveals the late diagnosis, completing the sequence immediately if needed. Going back replays it. Reduced-motion mode shows the settled calendar. Other slides advance only at the presenter's command.

Slide 5 has two reveals: conversation, then appointment. All other reveals are a single step. URL fragments such as `#5.2` open a specific scene state.

## Timing

1. Anna: 0:00–0:20
2. Later: 0:20–0:40
3. Reaching her earlier: 0:40–1:00
4. Notification and answers: 1:00–1:30
5. Call and appointment: 1:30–2:10
6. A measurable pilot: 2:10–2:40
7. Thousands of women: 2:40–3:00

The full spoken pitch and important caveats are in the built-in speaker notes.

## Repository material used

- `presentation/video/shared.js`: `woman()` SVG renderer and JANA / MARIE / PETRA path definitions, recoloured with soft fills and pencil-like outlines.
- `presentation/video/pozvanka.html`: outreach-story sequence, notification, waveform, conversation and booking visual concepts.
- `webapp/index.template.html`: inline SVG icons, exact Czech misconception categories, and screening-before-symptoms timeline.
- `webapp/module.template.html`: notification, concerns and booking journey. The phone is a simplified, editable adaptation of this prototype, not a screenshot or embedded live service.
- `calling_agent/static/index.html`: Klára AI assistant identity and waveform metaphor.
- `calling_agent/static/style.css`: paper / forest / pale green colour direction.
- `calling_agent/README.md`: current calling-demo and simulated-booking boundaries.
- `presentation/anna-three-minute-pitch.md`: story and three-minute script.

The app labels stay in Czech to match the actual prototype. The surrounding pitch captions and notes are in English.

## Accuracy boundaries

Anna is illustrative. The passage of one year is a narrative device, not a clinical claim about the rate of cancer progression.

The calling prototype can use real centre information and invented local calendar slots. It does not reserve a real appointment, contact a centre or send SMS/email. The appointment scene is labelled as a simulated prototype. Integrated booking remains the proposed service and depends on the woman's agreement and centre capacity.

The proposed randomized pilot has no measured Czech effect claimed in this deck. The equal groups on slide 6 illustrate trial arms, not results. Prioritizing non-attendance risk and establishing benefit from outreach are different tasks.

Medical wording source: https://www.nhs.uk/tests-and-treatments/breast-screening-mammogram/why-breast-screening-is-done/

## Editing

Edit `deck.template.html` and `build.py`, then run:

```sh
python3 presentation/anna-html/build.py
```

The build imports the original SVG symbols and woman path definitions into the single output HTML file. No package installation is required. The older portrait files in `assets/` are retained but unused.
