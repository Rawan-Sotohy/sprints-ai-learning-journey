# Sprints AI-Powered Learner Success & Support Agent

An end-to-end AI-powered system designed to identify learners at risk of
dropping out, analyze learner feedback, retrieve relevant learning
support information, and automate support workflows with human
escalation when needed.

This capstone project brings together **Data Analytics, Machine
Learning, Deep Learning, NLP, Retrieval-Augmented Generation (RAG), and
Agentic Automation** in a unified learner-support solution.

------------------------------------------------------------------------

## Project Overview

The system is designed around two main objectives:

-   **Predict learner success:** Analyze academic performance and
    learning patterns to identify learners who may be at risk of
    dropping out.
-   **Provide intelligent support:** Process learner feedback, retrieve
    relevant knowledge, generate grounded support responses, and
    escalate cases that require human intervention.

### Key Capabilities

  -----------------------------------------------------------------------
  Component                           Implementation
  ----------------------------------- -----------------------------------
  Data Analytics                      Exploratory analysis, SQL queries,
                                      and learner performance insights

  Data Engineering                    Data cleaning and feature
                                      engineering

  Machine Learning                    Feedforward Neural Network (FFN)
                                      for dropout-risk classification

  Deep Learning                       LSTM-based sequence modeling for
                                      project-score prediction

  NLP                                 Sentiment analysis, NER evaluation,
                                      Word2Vec, and FastText

  RAG                                 TF-IDF-based knowledge retrieval

  Agentic Workflow                    n8n workflow with automated
                                      responses and human escalation

  Backend Service                     Python sidecar service with SQLite
                                      support-ticket logging

  Evaluation                          Classification metrics,
                                      cross-validation, regression
                                      metrics, and latency testing
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## Model Evaluation & Results

The following results were obtained from the available dataset and
evaluation procedures.

  -----------------------------------------------------------------------
  Experiment                          Results
  ----------------------------------- -----------------------------------
  Dropout Classification ---          F1: **0.667**, Accuracy: 0.80,
  Untouched Test Set (n=5)            High-Risk Recall: 0.50, Precision:
                                      1.00

  Dropout Classification --- Repeated F1: 0.936 ± 0.016, Recall: 1.00
  Stratified CV                       

  Early-Warning Classification (Weeks CV F1: 0.757, Recall: 0.81
  1--3)                               

  LSTM Project-Score Prediction (LOO, MAE: 6.5, R²: 0.82
  n=18)                               

  Linear Regression Baseline          MAE: 4.3

  Agent Sidecar Latency (200          Mean: approximately 2.4--2.7 ms,
  requests)                           p99: ≤ 4.5 ms
  -----------------------------------------------------------------------

### Evaluation Notes

-   The untouched test-set F1 score is below the target of 0.82.
-   Cross-validation results are substantially higher, partly due to
    features that coincide with the final dropout outcome. They should
    not be interpreted as evidence of generalization.
-   The linear regression baseline outperformed the LSTM on
    project-score prediction.
-   The latency measurements cover the Python sidecar only and exclude
    n8n overhead.

For detailed metrics and methodology, see: -
`docs/Sprints_Model_Evaluation_Report.pdf` - `outputs/metrics.json` -
`outputs/latency.json` - `outputs/nlp_results.json`

------------------------------------------------------------------------

## System Architecture

The solution consists of several interconnected components:

1.  **Learner Data Layer:** Stores learner performance and feedback
    data.
2.  **Analytics & Prediction Layer:** Processes learner records and
    estimates dropout risk.
3.  **NLP Layer:** Analyzes learner feedback and extracts useful text
    features.
4.  **Knowledge Retrieval Layer:** Retrieves relevant information from
    the available knowledge base.
5.  **Agent Workflow Layer:** Routes requests to automated support or
    human escalation.
6.  **Support Logging Layer:** Records escalated cases in SQLite.

### Agent Workflow

`Webhook → Validation → Normalization → Sentiment Analysis → Decision`

-   Negative feedback or unsupported requests are escalated to human
    support.
-   Other requests go through knowledge retrieval.
-   Grounded results are returned as automated responses.
-   Unresolved requests are escalated.

------------------------------------------------------------------------

## Repository Structure

``` text
sprints_capstone/
│
├── data/
│   ├── knowledge_base/
│   ├── processed_embeddings.bin
│   └── sprints_learner_data.csv
│
├── database/
│   ├── schema.sql
│   ├── queries.sql
│   ├── setup_and_queries.sql
│   └── schema_design.erd
│
├── docs/
│   ├── Sprints_Architecture_Presentation.pdf
│   └── Sprints_Model_Evaluation_Report.pdf
│
├── models/
│   ├── risk_classifier.pth
│   ├── sequence_predictor.pth
│   ├── word2vec.model
│   └── fasttext.model
│
├── notebooks/
│   ├── 01_eda_and_sql_sprint1.ipynb
│   ├── 02_ml_dl_modeling_sprint2_3.ipynb
│   └── 03_nlp_processing_sprint4.ipynb
│
├── n8n_workflows/
│   └── learner_success_agent.json
│
├── outputs/
│   ├── figures/
│   ├── latency.json
│   ├── metrics.json
│   ├── nlp_results.json
│   └── pca.json
│
├── scripts/
│   ├── agent_service.py
│   ├── build_db.py
│   ├── build_docs.py
│   ├── build_n8n_workflow.py
│   ├── build_notebooks.py
│   ├── latency_test.py
│   ├── make_figures.py
│   ├── nlp_pipeline.py
│   ├── run_nlp.py
│   └── train_pytorch.py
│
├── src/sprints/
│   ├── data_cleaning.py
│   ├── db.py
│   ├── evaluate.py
│   ├── features.py
│   ├── models.py
│   ├── rag.py
│   ├── routing.py
│   ├── sentiment.py
│   ├── sequences.py
│   └── train.py
│
├── tests/
├── requirements.txt
├── DATA_DICTIONARY.md
├── PROJECT_CHARTER.md
├── CHANGELOG.md
└── README.md
```

------------------------------------------------------------------------

## Getting Started

### 1. Clone the Repository

``` bash
git clone https://github.com/Rawan-Sotohy/sprints-ai-learning-journey.git
cd sprints-ai-learning-journey/02-Projects/05-Graduation-Project/sprints_capstone
```

### 2. Install Dependencies

``` bash
pip install -r requirements.txt
python -m textblob.download_corpora lite
```

### 3. Build the Database

``` bash
python scripts/build_db.py
```

### 4. Train the Models

``` bash
python scripts/train_pytorch.py
```

### 5. Run the NLP Pipeline

``` bash
python scripts/run_nlp.py
```

### 6. Generate Visualizations

``` bash
python scripts/make_figures.py
```

### 7. Build and Execute Notebooks

``` bash
python scripts/build_notebooks.py

jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

### 8. Run Tests

``` bash
python -m pytest tests -q
```

------------------------------------------------------------------------

## Running the n8n Support Agent

The agent uses an n8n workflow connected to a Python sidecar service.

### Step 1: Start the Python Service

``` bash
python scripts/agent_service.py 8000
```

The sidecar handles: - TextBlob sentiment analysis. - TF-IDF-based
knowledge retrieval. - SQLite support-ticket logging.

### Step 2: Configure n8n

Set the following environment variables:

``` env
AGENT_SERVICE_URL=http://127.0.0.1:8000
N8N_BLOCK_ENV_ACCESS_IN_NODE=false
```

Import `n8n_workflows/learner_success_agent.json` into n8n and activate
the workflow.

### Step 3: Test the Webhook

**Automated support response:**

``` bash
curl -X POST localhost:5678/webhook/learner-success \
-H "Content-Type: application/json" \
-d '{"learner_id":102,"message":"I need help understanding the NLP module"}'
```

**Human escalation:**

``` bash
curl -X POST localhost:5678/webhook/learner-success \
-H "Content-Type: application/json" \
-d '{"learner_id":103,"message":"This is the worst experience, I want to quit"}'
```

**Validation error:**

``` bash
curl -X POST localhost:5678/webhook/learner-success \
-H "Content-Type: application/json" \
-d '{"learner_id":103}'
```

### Sentiment Thresholds

-   Polarity below -0.1: Negative.
-   Polarity above 0.1: Positive.
-   Values between these thresholds: Neutral.

Escalated cases are stored in the `support_escalations` SQLite table.

------------------------------------------------------------------------

## Technical Limitations & Transparency

This implementation was developed using the starter assets provided for
the capstone. Some requirements could not be fully validated because the
available resources differ from the original project brief.

  -----------------------------------------------------------------------
  Area                                Available Implementation /
                                      Limitation
  ----------------------------------- -----------------------------------
  Dataset                             25 learners, while the presentation
                                      brief references 2,000

  Dataset Features                    No governorate, date, module, or
                                      engagement columns

  Curriculum Knowledge                Only 9 kickoff-deck slides were
                                      available; no full curriculum text
                                      was supplied

  RAG                                 Extractive TF-IDF retrieval; no
                                      LLM-based generation

  Word Embeddings                     Word2Vec and FastText trained on
                                      approximately 87 sentences;
                                      intended as technical
                                      demonstrations

  Sentiment Analysis                  TextBlob polarity has limited
                                      relationship with dropout outcomes
                                      in this small dataset

  n8n Execution                       Workflow JSON structure validated
                                      through tests and simulated Code
                                      nodes; not executed in a live n8n
                                      instance

  Latency                             Measured on the Python sidecar,
                                      excluding n8n processing

  -----------------------------------------------------------------------

These limitations are important when interpreting the reported results.
The project demonstrates an integrated technical workflow, not a
production-validated learner prediction system.

------------------------------------------------------------------------

## Future Improvements

-   Expand the dataset and validate it on a larger, representative
    learner population.
-   Improve early-warning prediction using features available before
    dropout.
-   Compare additional classification and sequence-modeling approaches.
-   Integrate a full curriculum knowledge base.
-   Upgrade extractive retrieval to an LLM-powered RAG pipeline.
-   Execute and validate the complete workflow in a live n8n
    environment.
-   Add monitoring, authentication, and production deployment support.

------------------------------------------------------------------------

## Project Documentation

-   [Project Charter](PROJECT_CHARTER.md)
-   [Data Dictionary](DATA_DICTIONARY.md)
-   [Changelog](CHANGELOG.md)
-   [Architecture
    Presentation](docs/Sprints_Architecture_Presentation.pdf)
-   [Model Evaluation Report](docs/Sprints_Model_Evaluation_Report.pdf)

------------------------------------------------------------------------

**Project Focus:** Machine Learning · Deep Learning · NLP · RAG · AI
Agents · n8n · Python · SQL

**Developed as a Graduation Project for the Sprints AI & Machine Learning Program.**
