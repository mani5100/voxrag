# VoxRAG web: design notes

**Subject.** A voice-first assistant that answers people's questions from their organisation's
own documents (handbooks, policies, guides). Audience: the people asking (chat, voice) and the
people who add the documents (documents area; admins also add shared ones). Primary job: a short, trustworthy answer, spoken or
written, with the passages it came from in view.

**Concept: a script read aloud.** A conversation is set like a script: the question is the line
someone *says* (loud, condensed, heavy), the answer is what's *read back* from the documents
(a calm reading serif), and the passages sit in the margin like a script's annotations. Voice
is one saturated colour, cobalt, the only loud colour in the product. Voice mode is a night
field where cobalt glows only while voice is live (a full cobalt field tired the eyes).

## Colour (each one has a job)

| Token    | Hex       | Job |
|----------|-----------|-----|
| paper    | `#F4F5FA` | Main reading surface (cool, not cream) |
| rail     | `#E6E8F2` | History rail, quiet surfaces |
| line     | `#CDD1E3` | Borders, dividers |
| ink      | `#161B3D` | Text; also the documents area's surface (backstage = ink) |
| graphite | `#565C7A` | Secondary text |
| cobalt   | `#2E3AF0` | Voice and the user's main action (mic, speaking signal, voice links) |
| night    | `#0C1030` | Voice mode's field: deep and low-glare, for long spoken conversations |
| signal   | `#8C93FF` | Cobalt lightened to read on night: listening ring, speaking bars, switches |
| live     | `#F0532A` | Recording in progress, nothing else |

## Type

- **Bricolage Grotesque** (variable: opsz, wdth, wght): UI and display. Questions are set
  condensed (wdth 75) and heavy: they are the loudest text on screen. The wordmark too.
- **Newsreader** (variable: opsz, wght): answers and longer reading text, line-height 1.6,
  max ~64ch.
- Scale (ratio 1.25 from 16px): 13 / 16 / 20 / 25 / 31 / 39 / 61, display up to ~96 via clamp.
- Sentence case everywhere. No all-caps labels, no eyebrows, no middle-dot meta strings.

## Layout

```
chat                                         voice                    admin
┌ rail ─────┬ main ──────────────────────┐   ┌ night field ────────┐  ┌ ink band ───────────┐
│ VoxRAG    │ QUESTION, CONDENSED, LOUD  │   │                     │  │ VoxRAG  Documents   │
│ New chat  │ Answer in the reading  │ m │   │ THE WORDS BEING     │  ├ paper ──────────────┤
│ history…  │ serif, left aligned    │ a │   │ SAID, VERY LARGE    │  │ drop zone           │
│           │                        │ r │   │                     │  │ rows of documents   │
│ Voice mode│ [ ask ............ (●) ]   │   │ (●)                 │  │                     │
└───────────┴────────────────────────────┘   └─────────────────────┘  └─────────────────────┘
```

Everything is left aligned. Messages are text on paper, not bubbles or cards. Radius has a
hierarchy: circles for the mic, a pill for the composer, 6px for everything else.

## Principles

1. Boldness is spent on the voice: cobalt + condensed questions. Everything else stays quiet.
2. Colour means something: cobalt = voice / your action, live = recording, ink band = the documents area (backstage),
   night field = voice mode (its cobalt glow appears only while listening or speaking).
3. One motion moment: the cobalt signal while speech plays. Motion otherwise only answers an action.
4. Copy is plain and specific; errors say what happened and what to do.
