# StudyHive: a smart student Q&A forum

BIA3243 Natural Language Processing, group project, Topic 03: Semantic Similarity and Duplicate Question Detection.

StudyHive is a working forum for students. While a student types a question, it checks the forum and
warns them if the same question has already been asked in different words, explains *why* it thinks so,
and points them to the existing thread. The goal is to keep answers in one place instead of spreading
them across many near-identical threads.

## Features

| Feature | What it does |
|---|---|
| Live duplicate alerts | As you type, the forum is searched and every match gets a "same meaning" probability. Strong matches raise a red alert. |
| Explained matches | Shared words are highlighted in yellow, differing words in pink. Each match lists its signals (meaning, wording, spelling, topic) and plain-language reasons, e.g. "Does not mention your *machine*, *background*". |
| Template-aware matching | Learned question openings such as "what is the best way to" are stripped, so matching focuses on the topic. Builds on the A1 question-pattern finding. |
| Typing suggestions | Next-word chips and Tab-to-complete ghost text from a trigram language model (an improved version of the A1 model). |
| Redirect, don't duplicate | "Yes, this answers it" takes the student to the existing thread; "Not the same" dismisses a match. The forum counts duplicates prevented. |
| Search by meaning | The search bar ranks questions by duplicate probability, not keyword hits. |
| Related questions | Every thread shows questions "asked in other words". |
| Auto category | The category is suggested from the question text. |
| Model results dashboard | Accuracy, F1, ROC-AUC, baseline comparison, ROC curves, feature importance, threshold tuning, confusion matrix and real error examples. |
| Forum basics | Threads, answers, up/down votes, categories, sorting and paging, stored in SQLite. |

## Results (held-out GLUE QQP validation pairs, never seen in training)

Run on 10,000 test pairs (36.6% duplicates). The model was trained on 150,000 pairs, and thresholds were tuned on 10,000 separate dev pairs.

| Method | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Word TF-IDF cosine | 0.588 | 0.468 | 0.912 | 0.618 | 0.689 |
| Character TF-IDF cosine | 0.646 | 0.509 | 0.880 | 0.645 | 0.759 |
| LSA semantic cosine | 0.602 | 0.476 | 0.863 | 0.613 | 0.688 |
| Logistic regression (all features) | 0.707 | 0.565 | 0.855 | 0.681 | 0.814 |
| **StudyHive hybrid (gradient boosting)** | **0.793** | **0.676** | **0.833** | **0.746** | **0.888** |

These numbers are from the lightweight LSA mode. With Sentence-BERT installed (see below), the model gets
an extra transformer-based meaning signal, and `train.py` reports a "Sentence-BERT cosine" baseline too.
Your own numbers appear on the **Model results** page after training.

Two thresholds are used on purpose:
- **0.40 (F1-optimal on dev):** matches above it are shown as *Similar*.
- **0.60 (forum alert):** the red *Likely duplicate* alert needs this probability, and the match must cover
  at least 60% of the topic words in the new question. Precision at this level is 78%, so most alerts are right.
  This trades some recall for fewer false alarms, which matter more to students.

## How it works

1. **Read:** clean and tokenise; detect question type (what/how/why/yes-no), numbers, names and negation.
2. **Strip the pattern:** remove learned question templates (606 learned from QQP).
3. **Retrieve:** hybrid cosine over all forum questions (meaning 0.5, word TF-IDF 0.3, character TF-IDF 0.2), top 30.
4. **Score:** 146 features per pair (147 with Sentence-BERT) go into a HistGradientBoosting classifier:
   - word, character, LSA and Sentence-BERT cosines
   - topic cosine after template stripping
   - content, topic and IDF-weighted word overlap
   - length features, same question type, same template
   - number, name and negation mismatches, fuzzy string ratio
   - 128 element-wise interaction features of the two meaning vectors
5. **Explain:** highlight shared and differing words, and show signals and reasons.

## Run it in PyCharm

1. Open the `StudyHive` folder as a project in PyCharm (File > Open).
2. Use a Python 3.10+ interpreter (a virtual environment is fine).
3. Packages: `train.py` and `app.py` check for missing packages on start and install
   them automatically into the interpreter PyCharm is using. You can also install them
   yourself in PyCharm's **Terminal**:
   ```
   pip install -r requirements.txt
   ```
   If pyarrow cannot be installed, StudyHive reads the Parquet files with its own
   built-in reader (`parquet_lite.py`), so training still works.
4. Put the two QQP files in the `data/` folder (see `data/README.txt`):
   - `train-00000-of-00001.parquet`
   - `validation-00000-of-00001.parquet`

   Download them from https://huggingface.co/datasets/nyu-mll/glue/tree/main/qqp
5. Train the model and build the forum. This takes about 3 minutes in LSA mode:
   ```
   python train.py
   ```
6. Start the app:
   ```
   python app.py
   ```
   Then open **http://127.0.0.1:5000** in your browser.

### Optional: Sentence-BERT (better meaning matching)

```
pip install sentence-transformers
python train.py
```

The first run downloads the `all-MiniLM-L6-v2` model (about 90 MB), and encoding the training pairs takes
roughly 5 to 15 minutes on a laptop CPU. Training detects Sentence-BERT automatically. To force the
lightweight mode, set `USE_SBERT = False` in `config.py` and re-run `train.py`.

## Demo script (for the presentation)

1. **Home page:** the example at the top is a real caught duplicate.
2. **Ask a question:** click one of the "Try it with real paraphrases" buttons. These come from the QQP
   validation split; the original wording is in the forum. Show the red alert, the highlights and the reasons.
3. **Template stripping:** type `what is the best way to` and show that StudyHive asks for the topic.
   Then add `learn python for data science` and watch the matches and the detected pattern.
4. **Typing help:** type `how can i prepare for ` and press Tab.
5. **Redirect:** click "Yes, this answers it" to go to the thread, then show the counter on the home page
   and the Model results page.
6. **Model results:** walk through the baseline table, ROC curves and feature importance.

## Project structure

```
StudyHive/
├── app.py               Flask web app (pages + JSON API)
├── train.py             trains, evaluates, saves charts/model, seeds the forum
├── config.py            all settings (data sizes, thresholds, Sentence-BERT on/off)
├── data_loader.py       loads GLUE QQP Parquet files
├── forum_db.py          SQLite schema and seeding with student-related QQP questions
├── charts.py            evaluation charts
├── nlp/
│   ├── text.py          cleaning, tokens, question type, names, numbers, negation
│   ├── templates.py     learned question templates (A1 link)
│   ├── encoders.py      word/char TF-IDF, LSA, optional Sentence-BERT
│   ├── features.py      pair features + explanations
│   ├── duplicate_model.py  gradient-boosted classifier, threshold tuning, importance
│   ├── suggester.py     next-word suggestions (Stupid Backoff trigram model)
│   └── engine.py        retrieval + re-ranking + suggestions for the live forum
├── templates/           HTML pages
├── static/              CSS, JS, generated charts
├── data/                put the QQP Parquet files here
├── models/              trained model (created by train.py)
└── results/metrics.json evaluation results (created by train.py)
```

## Dataset

GLUE Quora Question Pairs (QQP): 363,846 training and 40,430 validation pairs, labelled duplicate or not.
Source: https://huggingface.co/datasets/nyu-mll/glue (QQP subset). Released by Quora for research use.
The forum is seeded with about 3,000 student-related questions filtered from the training split
(programming, exams, university life, careers, data science, maths and science). The 24 demo paraphrase
pairs come from the validation split, so they are never used for training.

## Limitations

- QQP is general Quora content, not a real student forum. The seeded threads have no answers until users add them.
- LSA captures topic similarity but not deep meaning. Sentence-BERT closes some of this gap.
- Most errors are false alarms between questions on the same topic that ask something slightly different;
  the stricter alert threshold and topic-coverage rule reduce these in the forum.
- There are no user accounts; names are typed in, which is fine for a demo.
