# StudyHive: A Smart Student Q&A Forum

**BIA3243 Natural Language Processing**  
Group Project – Topic 03: Semantic Similarity and Duplicate Question Detection

StudyHive is a student-oriented Q&A forum that applies Natural Language Processing (NLP) techniques to identify potentially duplicated questions. While a student types a question, the system searches existing forum discussions and estimates whether a previous question has a similar meaning, even when different wording is used. It also provides explainable matching results to help users understand why two questions may be considered similar.

The aim is to help students discover existing discussions, reduce repetitive questions, and keep relevant answers in one place.

## Features

| Feature | What it does |
|---|---|
| Live Duplicate Alerts | Checks existing forum questions while users type. Strong matches trigger a duplicate warning based on the configured probability and similarity conditions. |
| Explained Matches | Highlights shared words in yellow and differing words in pink. Each match displays similarity signals and human-readable explanations to help users understand the prediction. |
| Template-Aware Matching | Learns common question-opening patterns, such as "What is the best way to", and reduces their influence so matching focuses more on the main topic. |
| Typing Suggestions | Provides next-word suggestions and Tab-to-complete ghost text using a trigram language model. |
| Search by Meaning | Ranks existing questions according to their predicted duplicate likelihood rather than relying only on exact keyword matches. |
| Related Questions | Displays related questions that may help users explore other discussions with similar meanings. |
| Automatic Question Categorisation | Suggests a suitable forum category based on the question content. |
| Model Results Dashboard | Displays model evaluation results, including accuracy, precision, recall, F1-score, ROC-AUC, baseline comparison, ROC curves, feature importance, threshold analysis, and confusion matrix. |
| Forum Interaction | Supports question posting, answers, upvotes, downvotes, categories, sorting, and pagination, with data stored in SQLite. |

## Results

The final experimental evaluation was conducted using 10,000 held-out question pairs from the GLUE QQP validation split. The model was trained using 150,000 question pairs, while a separate 10,000-pair development set was used for threshold tuning.

The final reported experiment uses the lightweight LSA configuration.

| Method | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Word TF-IDF Cosine | 0.588 | 0.468 | 0.912 | 0.618 | 0.689 |
| Character TF-IDF Cosine | 0.646 | 0.509 | 0.880 | 0.645 | 0.759 |
| LSA Semantic Cosine | 0.602 | 0.476 | 0.863 | 0.613 | 0.688 |
| Logistic Regression (All Features) | 0.707 | 0.565 | 0.855 | 0.681 | 0.814 |
| **StudyHive Hybrid Model (Gradient Boosting)** | **0.793** | **0.676** | **0.833** | **0.746** | **0.888** |

The StudyHive hybrid model achieved the highest overall F1-score and ROC-AUC among the evaluated methods.

### Decision Thresholds

Two thresholds are used for different purposes:

- **0.4043 – F1-optimal threshold:** Selected using the development set to optimise the model's F1-score. Matches reaching this threshold are classified as "Similar", while those below it are classified as "Related".
- **0.60 – Forum alert threshold:** A "Likely duplicate" warning is triggered when the predicted probability reaches 0.60 and either topic-word coverage reaches 0.60 or semantic similarity reaches 0.80.

The stricter alert condition helps reduce unnecessary duplicate warnings during question submission.

## How It Works

StudyHive uses a hybrid NLP pipeline to retrieve and evaluate potentially duplicated questions.

1. **Text Processing:** Cleans and tokenises questions, and identifies question types, numbers, names, and negation.
2. **Template Removal:** Identifies and removes common question-opening patterns. A total of 606 question templates were learned from the QQP training data.
3. **Candidate Retrieval:** Retrieves the top 30 candidate questions using a weighted combination of similarity scores:
   - LSA semantic similarity: 0.5
   - Word TF-IDF similarity: 0.3
   - Character TF-IDF similarity: 0.2
4. **Feature Extraction and Classification:** Generates 146 features for each question pair and passes them to a HistGradientBoosting classifier.
   - Word and character TF-IDF similarity
   - LSA semantic similarity
   - Topic similarity after template removal
   - Content, topic, and IDF-weighted word overlap
   - Question length and question-type features
   - Template matching
   - Number, name, and negation mismatch features
   - Fuzzy string similarity
   - 128 element-wise interaction features from the LSA meaning vectors
5. **Explainable Results:** Displays similarity signals, shared and differing words, and human-readable explanations to help users interpret the matching results.

The final reported model uses the lightweight LSA encoder with 146 features per question pair. Sentence-BERT was considered as an alternative semantic encoder but was not used in the final reported experiment.

## Installation and Execution

### Requirements

- Python 3.10 or above
- Required Python packages listed in `requirements.txt`

Install the dependencies:

```bash
pip install -r requirements.txt
```

If `pyarrow` cannot be installed, StudyHive can use its built-in Parquet reader, `parquet_lite.py`.

### Dataset Setup

Download the GLUE Quora Question Pairs (QQP) dataset from:

https://huggingface.co/datasets/nyu-mll/glue/tree/main/qqp

Place the following files inside the project's `data/` directory:

- `train-00000-of-00001.parquet`
- `validation-00000-of-00001.parquet`

### Train the Model

Run the training script:

```bash
python train.py
```

The training process prepares the NLP components, trains and evaluates the model, generates evaluation charts, saves the trained model, and prepares the forum database.

### Start the Web Application

Run:

```bash
python app.py
```

Open the following address in a browser:

http://127.0.0.1:5000

## Demo Guide

The following steps can be used to demonstrate the main StudyHive functions:

1. **Home Page:** Explore existing forum questions, categories, and discussion threads.
2. **Ask a Question:** Enter a question and observe the live duplicate-checking results.
3. **Explainable Matching:** Examine the highlighted shared and differing words, similarity signals, and explanations.
4. **Template-Aware Matching:** Enter common question openings, such as "what is the best way to", and observe how the system identifies question patterns.
5. **Typing Suggestions:** Enter a question beginning with "how can i prepare for" and observe the next-word suggestions and Tab-to-complete ghost text.
6. **Search by Meaning:** Search for questions using different wording and inspect the retrieved discussions.
7. **Model Results:** Explore the model comparison, confusion matrix, ROC curves, feature importance, and threshold analysis.

## Project Structure

```text
StudyHive/
├── app.py                  Flask web application and API routes
├── train.py                Model training and evaluation
├── config.py               Project configuration and thresholds
├── data_loader.py          GLUE QQP dataset loading and preprocessing
├── forum_db.py             SQLite database and forum data management
├── charts.py               Evaluation chart generation
├── parquet_lite.py         Lightweight Parquet reader fallback
├── requirements.txt        Python dependencies
├── nlp/
│   ├── text.py              Text processing and linguistic features
│   ├── templates.py         Question template learning and removal
│   ├── encoders.py          Word/character TF-IDF and LSA encoders
│   ├── features.py          Pair feature extraction and explanations
│   ├── duplicate_model.py  Hybrid duplicate classification model
│   ├── suggester.py         Trigram-based typing suggestions
│   └── engine.py            Candidate retrieval and NLP inference
├── templates/               HTML templates for the web application
├── static/                   CSS, JavaScript, and generated charts
├── data/                     QQP dataset files
├── models/                   Trained model artifacts
└── results/
    └── metrics.json          Model evaluation results
```

## Dataset

StudyHive uses the **Quora Question Pairs (QQP)** dataset provided through the GLUE Benchmark.

Dataset source:

https://huggingface.co/datasets/nyu-mll/glue/tree/main/qqp

The original QQP dataset contains question pairs labelled as duplicate or non-duplicate. It provides the data used to train and evaluate the semantic similarity and duplicate question detection model.

For the forum demonstration, selected questions from the QQP training split are used to populate the forum and are organised into categories relevant to student discussions, including programming, exams, university life, careers, data science, and mathematics.

The 24 demonstration paraphrase pairs are taken from the validation split and are used as demonstration examples rather than classifier training data.

## Limitations

- QQP contains general questions collected from Quora rather than questions specifically collected from university students.
- The forum is a demonstration application, and seeded discussion threads do not initially contain answers.
- The final lightweight LSA encoder captures latent semantic relationships but may not fully understand deeper contextual meaning.
- Some false alarms may occur when two questions discuss the same topic but ask for different information.
- The system relies on its trained model and configured similarity thresholds, so its predictions are not guaranteed to be correct.
- The application does not currently implement individual user accounts; users enter their names when posting questions or answers.