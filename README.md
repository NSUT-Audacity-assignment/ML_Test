# ML_Test

# ML/AI Intern Technical Assessment

**Time Limit:** 90 minutes
**Tools Allowed:** AI assistants, documentation, any resources
**Submission:** JSON file following the schema at the end

---

## Section A: Debug Challenge (25 points)

This ML pipeline for customer churn prediction has serious bugs causing a model that performs well in training but fails catastrophically in production. Find all issues.

```python
# churn_model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

def load_and_prepare_data(filepath):
    df = pd.read_csv(filepath)

    # Handle missing values
    df = df.fillna(df.mean())

    # Encode categorical columns
    label_encoders = {}
    for col in df.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

    return df, label_encoders

def create_features(df):
    # Create time-based features
    df['account_age_days'] = (pd.Timestamp.now() - pd.to_datetime(df['signup_date'])).dt.days

    # Create interaction features
    df['revenue_per_login'] = df['total_revenue'] / df['total_logins']
    df['support_to_login_ratio'] = df['support_tickets'] / df['total_logins']

    # Add target leak feature (from future data)
    df['days_since_last_activity'] = (pd.Timestamp.now() - pd.to_datetime(df['last_active_date'])).dt.days

    return df

def train_model(df, target_col='churned'):
    # Split data
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.fit_transform(X_test)

    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)

    # Evaluate
    y_pred = model.predict(X_test_scaled)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(classification_report(y_test, y_pred))

    return model, scaler

def predict_churn(model, scaler, new_data):
    # Apply same transformations
    new_data = create_features(new_data)
    new_data_scaled = scaler.transform(new_data)
    return model.predict_proba(new_data_scaled)[:, 1]

if __name__ == "__main__":
    # Load historical data
    df, encoders = load_and_prepare_data("customer_data.csv")
    df = create_features(df)

    # Remove date columns for training
    df = df.drop(columns=['signup_date', 'last_active_date', 'customer_id'])

    # Train and save
    model, scaler = train_model(df)
    joblib.dump({'model': model, 'scaler': scaler, 'encoders': encoders}, 'churn_model.pkl')
```

**Identify at least 5 bugs. For each:**
1. The bug and its location
2. Why it causes problems (the ML concept violated)
3. How it manifests (training vs production behavior)
4. The proper fix

---

## Section B: Model Diagnosis (25 points)

You trained a binary classifier for fraud detection. Here are the results:

**Training Set (100K transactions):**
- Accuracy: 99.2%
- Precision: 94.1%
- Recall: 89.3%
- F1: 91.6%
- AUC-ROC: 0.987

**Validation Set (20K transactions):**
- Accuracy: 98.8%
- Precision: 91.2%
- Recall: 84.7%
- F1: 87.8%
- AUC-ROC: 0.971

**Production (first week, 500K transactions):**
- Accuracy: 97.1%
- Precision: 12.3%
- Recall: 91.2%
- F1: 21.7%

**Additional context:**
- Training data: Jan 2023 - Dec 2023
- Production launch: March 2024
- Fraud rate in training: 2.1%
- Fraud rate in production: 0.15%
- Top 5 features by importance: transaction_amount, merchant_category, time_of_day, device_fingerprint, user_tenure

**Questions:**

1. **Diagnosis**: What is the most likely cause of the production performance drop? Explain your reasoning step by step.

2. **Metric Analysis**: Why is accuracy still high but precision collapsed? What does this tell you about the model's behavior?

3. **Immediate Actions**: What would you do in the first 24 hours to address this?

4. **Long-term Fixes**: How would you redesign the training/evaluation pipeline to prevent this?

5. **Threshold Tuning**: Given the precision-recall trade-off, how would you decide on the right threshold for fraud detection? What business considerations matter?

---

## Section C: System Design (25 points)

Design an ML system for **real-time product recommendations** on an e-commerce platform.

**Requirements:**
- Personalized recommendations based on browsing history, purchase history, and real-time behavior
- Must serve recommendations in <50ms for 10K requests/second
- Cold start handling for new users and new products
- A/B testing capability
- Model retraining pipeline (daily with fresh data)
- Feedback loop (track clicks, add-to-carts, purchases)

**Provide:**

1. **Architecture Diagram** (describe components and data flow)
   - What models would you use? (collaborative filtering, content-based, hybrid?)
   - How do you handle real-time features vs batch features?
   - Where does inference happen?

2. **Feature Store Design**
   - What features would you compute?
   - Real-time vs batch features?
   - How do you ensure feature consistency between training and serving?

3. **Cold Start Strategy**
   - New users with no history
   - New products with no interactions
   - How long until personalization kicks in?

4. **Evaluation Strategy**
   - Offline metrics vs online metrics
   - How do you know if a new model is better?
   - A/B testing design (what do you measure, how long do you run it?)

5. **Failure Modes**
   - What happens if the ML model is down?
   - What if feature computation is delayed?
   - How do you detect model degradation?

---

## Section D: Code Review (25 points)

Review this RAG (Retrieval Augmented Generation) implementation. Find issues related to correctness, performance, and quality.

```python
# rag_chatbot.py
import openai
from sentence_transformers import SentenceTransformer
import chromadb
import hashlib

class RAGChatbot:
    def __init__(self, documents_path):
        self.client = chromadb.Client()
        self.collection = self.client.create_collection("docs")
        self.encoder = SentenceTransformer('all-MiniLM-L6-v2')
        self.load_documents(documents_path)

    def load_documents(self, path):
        with open(path, 'r') as f:
            text = f.read()

        # Split into chunks
        chunks = []
        words = text.split()
        for i in range(0, len(words), 200):
            chunk = ' '.join(words[i:i+200])
            chunks.append(chunk)

        # Index all chunks
        for i, chunk in enumerate(chunks):
            embedding = self.encoder.encode(chunk)
            self.collection.add(
                embeddings=[embedding.tolist()],
                documents=[chunk],
                ids=[str(i)]
            )

    def get_context(self, query, top_k=3):
        query_embedding = self.encoder.encode(query)
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k
        )
        return '\n\n'.join(results['documents'][0])

    def chat(self, user_message, conversation_history=[]):
        context = self.get_context(user_message)

        messages = [
            {"role": "system", "content": f"Use this context to answer: {context}"},
        ]
        messages.extend(conversation_history)
        messages.append({"role": "user", "content": user_message})

        response = openai.ChatCompletion.create(
            model="gpt-4",
            messages=messages,
            temperature=0.7
        )

        return response.choices[0].message.content

    def chat_stream(self, user_message):
        context = self.get_context(user_message)

        response = openai.ChatCompletion.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": f"Context: {context}"},
                {"role": "user", "content": user_message}
            ],
            stream=True
        )

        full_response = ""
        for chunk in response:
            if chunk.choices[0].delta.get('content'):
                content = chunk.choices[0].delta.content
                full_response += content
                yield content

        # Cache the response
        cache_key = hashlib.md5(user_message.encode()).hexdigest()
        self.response_cache[cache_key] = full_response

    def answer_question(self, question):
        # Check cache first
        cache_key = hashlib.md5(question.encode()).hexdigest()
        if cache_key in self.response_cache:
            return self.response_cache[cache_key]

        return self.chat(question)

# Usage
bot = RAGChatbot("knowledge_base.txt")
answer = bot.answer_question("What is the return policy?")
```

**Categories to consider:**
- Retrieval quality issues
- Chunking strategy problems
- Prompt engineering issues
- Memory/performance problems
- Error handling gaps
- Caching issues

**For each issue:**
1. Category
2. The problem
3. Impact on user experience or accuracy
4. How to fix it

---

## Submission Format

Save your answers as `submission.json`:

```json
{
  "candidate": {
    "name": "Your Name",
    "email": "your.email@nsut.ac.in"
  },
  "section_a": {
    "bugs": [
      {
        "bug": "description and location",
        "ml_concept": "what principle is violated",
        "manifestation": "how it shows up",
        "fix": "proper solution"
      }
    ]
  },
  "section_b": {
    "diagnosis": "root cause analysis",
    "metric_analysis": "explanation of accuracy vs precision",
    "immediate_actions": ["action 1", "action 2"],
    "long_term_fixes": "pipeline redesign approach",
    "threshold_tuning": "decision framework"
  },
  "section_c": {
    "architecture": "component description and data flow",
    "models": "model choices and reasoning",
    "feature_store": "feature design",
    "cold_start": "strategy for new users/products",
    "evaluation": "offline and online metrics",
    "failure_modes": "handling strategies"
  },
  "section_d": {
    "issues": [
      {
        "category": "retrieval|chunking|prompt|performance|error|caching",
        "problem": "description",
        "impact": "effect on quality",
        "fix": "solution"
      }
    ]
  }
}
```

---

## Evaluation Criteria

| Criteria | Weight |
|----------|--------|
| ML fundamentals (data leakage, evaluation, etc.) | 30% |
| Problem diagnosis skills | 25% |
| System design thinking | 25% |
| Practical experience indicators | 15% |
| Communication clarity | 5% |

**What distinguishes great answers:**
- Understands subtle issues (data leakage, distribution shift)
- Can diagnose problems from metrics alone
- Considers production realities (latency, scale, failures)
- Shows awareness of ML-specific pitfalls
