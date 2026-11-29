# Short-Answer Question Generator (T5 + Flask)

Turns lecture notes, or any passage of text, into short-answer quiz questions using a T5 transformer fine-tuned on the SQuAD dataset.

Built as my BSc Computer Science final year project at Covenant University (2024), supervised by Mr. Emmanuel O. Franklyn.

**Model on Hugging Face:** [Jsaniole/t5-base-squad-question-generation](https://huggingface.co/Jsaniole/t5-base-squad-question-generation)

| Paste a passage | Get questions |
| --- | --- |
| ![Upload page](docs/screenshots/Textuploadpage.png) | ![Generated questions](docs/screenshots/questions.png) |

## Why

Writing good quiz questions by hand is slow, so many lecturers give fewer tests than they would like, and students end up cramming for one big exam. Most existing question generators focus on multiple-choice questions. This project focuses on **short-answer questions**, which let students answer in their own words.

## How it works

```mermaid
flowchart LR
    A[Paste a passage] --> B[Clean the text]
    B --> C[Fine-tuned T5 model]
    C --> D[Short-answer questions]
```

- **Model:** T5-base fine-tuned for question generation. The input is `generate question: <passage>` and the output is a question about that passage.
- **Data:** 20,000 passage and question pairs from SQuAD v1.1. Test questions come from Wikipedia articles that never appear in training, so the model is scored on unseen text.
- **Web app:** Flask backend with sign-up and login (hashed passwords), SQLAlchemy and SQLite, PDF, Word and PowerPoint uploads, PDF download, email delivery with Flask-Mail, and a history page of past downloads. The interface was built with HTML, CSS and JavaScript. In 2026 the app was updated to load the retrained model and keep secrets out of the code; the note at the top of `app/app.py` lists every change.

## Results

Scores on 1,000 held-out SQuAD questions from 24 Wikipedia articles the model never saw during training (F1, 0 to 100):

| Metric  | Score |
| ------- | ----- |
| ROUGE-1 | 27.65 |
| ROUGE-2 | 9.57  |
| ROUGE-L | 24.68 |

Training ran for 2,500 steps (one epoch over 20,000 examples) in about 28 minutes on a free Colab T4 GPU, keeping the checkpoint with the best validation ROUGE-1 (step 500).

Examples from the test set:

| Passage (start) | Reference question | Generated question |
| --------------- | ------------------ | ------------------ |
| The IPCC Panel is composed of representatives appointed by governments and organizations... | How many people attended the 2003 IPCC meeting? | What is the IPCC Panel composed of? |
| The physicians of the Yuan court came from diverse cultures. Healers were divided into non-Mongol physicians called otachi and traditional Mongol shamans... | What type of medicine did otachi focus on? | What were the physicians of the Yuan court divided into? |
| In the spring of 1975, Fred Pierce, the newly appointed president of ABC Television, convinced Fred Silverman... | When did Good Morning America first debut? | What was the first morning show to utilize a set modeled after a living room? |

The model isn't told which answer to ask about, so it often picks a different fact from the human-written reference. Its question can be perfectly sensible and still share few words with the reference, which keeps single-reference ROUGE modest.

Questions generated from a new passage about photosynthesis (sampled, so they change on every run):

1. What does green plants use to make their own food from?
2. What green pigment is chlorophyll produced by sunlight?
3. What is the chemical that causes the growth of plant cells and why?
4. What does green plants use sunlight for to make their own food?
5. What is one green pigment found in many natural living things?

Quality on new text is mixed: questions 1, 4 and 5 are usable with light edits, while 2 and 3 drift beyond what the passage says. See the limitations below.

## Repository structure

```
t5-short-answer-question-generator/
├── notebooks/
│   └── t5_squad_question_generation.ipynb   # data prep, fine-tuning, evaluation
├── app/                                     # Flask web app
│   ├── app.py
│   ├── templates/                           # landing, login, signup, upload, questions, history pages
│   └── static/css/                          # styles and images
├── docs/
│   └── screenshots/
├── LICENSE
├── requirements.txt
└── README.md
```

## Getting started

### Train the model

Open `notebooks/t5_squad_question_generation.ipynb` in Google Colab, choose a T4 GPU runtime, and run all cells in one session (about 40 minutes). The last section uploads the trained model to the Hugging Face Hub.

### Run the web app

```bash
git clone https://github.com/Jsaniole/t5-short-answer-question-generator.git
cd t5-short-answer-question-generator
python -m venv venv
source venv/bin/activate              # Windows: venv\Scripts\activate
pip install -r requirements.txt
export SECRET_KEY="any-long-random-string"   # Windows PowerShell: $env:SECRET_KEY="any-long-random-string"
cd app
python app.py
```     

Then open http://127.0.0.1:5000 in your browser and create an account. The first run downloads the model (about 900 MB) from Hugging Face.

To use **Send Questions to Email**, also set `MAIL_USERNAME` (a Gmail address) and `MAIL_PASSWORD` (a Gmail [App Password](https://myaccount.google.com/apppasswords), not your normal password) before starting the app.

## Limitations and next steps

- Questions follow SQuAD's style, so they are mostly factual what, who and when questions about a single fact.
- Passages longer than 512 tokens are cut off. Splitting long documents into chunks would cover the whole text.
- Sampled questions vary in quality: some repeat each other, slip on grammar, or ask about things the passage doesn't say (see the photosynthesis example). Filtering near-duplicates and checking that each question is answerable from the passage would tidy the output.
- Validation ROUGE stayed within about a point (27.7 to 28.5) across checkpoints while validation loss kept falling, so the step-500 checkpoint won on ROUGE-1 by a small margin. Selecting by validation loss, training for longer, or a higher learning rate are natural next experiments.
- Scoring against every reference question for a passage, or adding human ratings, would measure quality more fairly than single-reference ROUGE.
- Possible upgrades: an instruction-tuned model such as Flan-T5, answer-aware generation, and a longer training run.

## Updates since the original report

This repository is a cleaned-up version of the project. After submission I improved the evaluation: generated questions are no longer cut off at 20 tokens, training and test passages no longer overlap, and an exact-match precision and recall metric that did not suit text generation was replaced with ROUGE alone. The scores above therefore replace those in the 2024 report.

## Acknowledgements

- Supervisor: Mr. Emmanuel O. Franklyn, Department of Computer and Information Sciences, Covenant University
- Images: "Light bulbs" by dashu83 on [Magnific FKA Freepik](https://www.magnific.com/premium-photo/hanging-yellow-bulb-with-other-white-bulbs_974095.htm), "Question marks" by sorasit sae-lim on [Vecteezy](https://www.vecteezy.com/vector-art/13444879-question-mark-on-white-background-vector).
- SQuAD: Rajpurkar et al. (2016), *SQuAD: 100,000+ Questions for Machine Comprehension of Text*
- T5: Raffel et al. (2020), *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer*
- Hugging Face Transformers, Datasets and Evaluate


## License

MIT
