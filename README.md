# ASL Sign Recognition (work in progress)

Recognising a small set of isolated American Sign Language (ASL) signs from a webcam.
I am learning ASL as I build this. It is not a sign language translator.

**Signs:** hello, thank you, yes, no, help (plus a "not signing" class)

## Setup

    pip install -r requirements.txt

## Usage

    python hand_tracker.py             # hand tracking and finger counting demo
    python record_signs.py yourname    # record training clips

Model files are downloaded automatically on the first run.

## Roadmap

- [x] Webcam hand tracking script
- [x] Sign recording script
- [ ] Collect clips from several people
- [ ] Train a sequence model
- [ ] Test on a person the model has not seen
- [ ] Live demo
