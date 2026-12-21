# Fake Currency Detection — Frequently Asked Questions

Simple answers to the questions people ask most about this project.
No technical background needed.

---

## How can a computer tell real vs fake from just a photo?

Think of an experienced shopkeeper. After handling thousands of notes,
he can often spot a fake one just by looking — the colour feels
slightly off, the printing looks less sharp, the portrait does not
look right. He never memorised a rule book; he learned the pattern
from experience.

This project teaches a computer the same way. It was shown many
labelled photos of notes — "this one is Real, this one is Fake" — and
it slowly learned what real notes usually look like. Now, when it sees
a new photo, it compares the pattern with what it learned and gives
its best answer: **Real** or **Fake**, with a confidence score.

## What does the model actually look at?

Not one single thing. It looks at the whole picture together:

- the colours of the note
- the printing patterns and fine lines
- the portrait and the numbers
- the text and its sharpness
- the overall texture and layout

Nobody wrote rules like "check the watermark" or "measure the note."
The model discovered its own clues from the training photos, the same
way you learn to recognise a friend's face without measuring their
nose.

## How was it trained?

In three simple steps:

1. **Collect and label photos** — note images sorted into two folders:
   Real and Fake. Some photos were also sharpened or
   contrast-adjusted with OpenCV (an image-processing library) so the
   model could learn from more variations.
2. **Show them to the model again and again** — the model (a small
   CNN, the kind of AI commonly used for images) guessed Real or Fake
   for each photo, checked the correct answer, and corrected itself a
   little each time. One full round through all the photos is called
   an "epoch," and training runs many epochs — like revising for an
   exam by going through the same notes repeatedly until they stick.
3. **Save what it learned** — the final knowledge is stored in the
   model files in this repo (`model/model.json` and
   `model/model_weights.h5`), so anyone can use the trained model
   without training it again.

## How accurate is it?

On this project's labelled dataset of 68 images, the model gets
**62 out of 68 correct — 91.2%**. Looking closer: it correctly
recognised 60 of 64 real notes and 2 of 4 fake notes.

In simple words: it is good, but not perfect. The dataset is small
(only 68 images, and very few fake ones), so this is a
**learning and demonstration level** model — like a student who does
well in class tests. It is not bank-grade, and it should not be the
only check before accepting a note. A much bigger dataset with many
more fake examples would be needed for that.

## Which notes does it work on?

It was trained mostly on Indian notes — ₹10, ₹100 and ₹500 — so those
are what it understands best.

A fun example from the results: a US dollar photo was flagged as
**Fake (92.5% confidence)**. The dollar is not fake, of course — but
the model has mostly seen Indian notes, so a completely different
design looks "wrong" to it. It is like asking someone who has only
ever seen Indian notes to judge a dollar: unfamiliar does not always
mean fake. Training it on more currencies and denominations would fix
this.

## What can fool it?

Quite a few everyday things:

- **Blurry photos** — if the camera cannot see the fine printing, the
  model cannot either.
- **Bad lighting** — very dark, very bright, or strongly coloured
  light changes how the note looks.
- **Folded, torn or dirty notes** — damage hides the patterns the
  model relies on.
- **New note designs** — if the RBI issues a redesigned note the model
  has never seen, it may call a genuine note fake.
- **Very good fakes** — a high-quality counterfeit that copies colours
  and printing closely can pass a camera-only check.

That is why real-world systems never rely on one photo alone.

## Is this project worth it? Where can it be used?

Yes — as a learning project and as a starting point for real ideas:

- **Learning** — it covers the full journey: preparing image data,
  training a CNN, and using the trained model to make predictions.
- **First-level screening idea** — imagine a small shop app where you
  photograph a large note and get a quick "looks fine / please check
  again" hint before accepting it.
- **Concept for machines** — vending machines, ticket counters and
  ATMs already check notes; a camera-based model like this shows one
  part of how that checking can work.
- **Assistive checking** — a tool like this could one day help people
  who find it hard to inspect notes visually, by giving a spoken
  first opinion.

What it is **not**: a replacement for official verification. Only
banks and the RBI can officially confirm whether a note is genuine.
If you ever suspect a note is fake, take it to a bank — do not try to
spend it.

## Can it replace the machines banks use?

No, and here is the simple difference. This project uses only a
**camera photo** — what the note looks like in normal light.

Bank machines check things a photo cannot see:

- **UV light** — genuine notes glow in specific places under
  ultraviolet light.
- **Magnetic ink** — parts of real notes use ink that a magnetic
  sensor can detect.
- **Watermarks and security threads** — checked by shining light
  through the note.
- **Paper feel and thickness** — measured by touch sensors.

So think of this model as one pair of eyes, while a bank machine has
eyes, ears and fingers all working together.

## How do I run it and try my own note photo?

You need Python 3.9 or newer. Then:

```bash
git clone https://github.com/AdityaRaj2434/FakeCurrencyDetection.git
cd FakeCurrencyDetection
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
pip install -r requirements.txt
```

Try the included samples first:

```bash
python predict.py samples/real-100.png
python predict.py samples/real-500.jpg samples/usd.jpg
```

You will see output like:

```text
real-100.png: Real (100.0% confidence)
real-500.jpg: Real (99.9% confidence)
usd.jpg: Fake (92.5% confidence)
```

To try your own note, take a clear, well-lit photo of the full note,
save it (for example as `my-note.jpg`), and run:

```bash
python predict.py my-note.jpg
```

## Can I fork and improve it?

Yes, please do. Fork the repo, build on it, and give credit to
**Aditya Raj** with a link back to
[github.com/AdityaRaj2434/FakeCurrencyDetection](https://github.com/AdityaRaj2434/FakeCurrencyDetection).

Ideas that would make it much stronger:

- a bigger dataset, especially many more fake examples
- more denominations and more currencies
- photos taken in varied lighting and angles
- a mobile app so anyone can check a note with their phone camera

Questions or ideas? Open an issue on the repository — happy to help.

## Is it safe and legal to use?

Yes. Checking whether a note looks genuine is completely fine, and
tools like this are meant to protect people from being cheated.

Two simple rules:

- Never use any tool to help pass, sell or circulate fake currency —
  that is a serious crime.
- If a note is flagged or you are unsure, take it to a bank for
  official checking instead of spending it.

Used honestly, this project is simply a learning tool that shows how
AI can help spot suspicious notes early.
