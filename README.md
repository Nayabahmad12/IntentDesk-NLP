# IntentDesk – AI-Powered Ticket Routing Assistant

An intelligent customer support ticket classification and routing system built using Natural Language Processing, Machine Learning and Streamlit.

## Project Overview

IntentDesk automatically analyzes customer support messages and recommends the appropriate department. It helps businesses reduce manual ticket classification and improve customer support efficiency.

## Features

- Automatic customer ticket classification
- Department probability visualization
- Confidence-based ticket routing
- Manual review for predictions below 50% confidence
- Batch CSV ticket classification
- Interactive analytics dashboard
- Ticket history and queue management
- Model performance evaluation
- Modern Streamlit user interface

## Technologies Used

- Python
- Natural Language Processing
- Machine Learning
- Scikit-learn
- Pandas
- NumPy
- Streamlit

## Project Workflow

Customer Message → NLP Preprocessing → Feature Extraction → Machine Learning Classification → Department Prediction → Ticket Routing

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/IntentDesk-NLP.git
```

Navigate to the project directory:

```bash
cd IntentDesk-NLP
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
python -m streamlit run app.py
```

Open the application at [http://localhost:8501](http://localhost:8501) or the URL displayed in your terminal.

## Example Input

I was charged twice for my order.

Expected Department: Billing

## Model Evaluation

The application provides a model evaluation dashboard to analyze classification performance.

## Future Enhancements

- BERT-based intent classification
- Multilingual customer support
- Customer sentiment analysis
- Automatic ticket priority detection
- AI-powered response generation
- Cloud deployment

## Author

Nayab Ahmad

B.Tech Computer Engineering – Artificial Intelligence and Machine Learning
