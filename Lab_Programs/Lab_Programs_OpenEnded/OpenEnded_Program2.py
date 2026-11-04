"""
Open-Ended Program 2: Spam Detection using Naive Bayes
Topics: Bayes Theorem, Naive Bayes, Conditional Probability, Classification Metrics
"""

import os
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
import matplotlib.pyplot as plt

OUTPUT_DIR = r"C:\Users\punit\Downloads\New folder\SDAV_LABORATORY\Lab_Programs_Output\Lab_Programs_OpenEnded_Output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 1. Construct labeled SMS/Email dataset
spam_samples = [
    "Win a free iPhone now click here to claim prize",
    "Congratulations you won lottery cash prize claim urgent",
    "Limited time offer buy now get 90 percent discount",
    "Free entry in weekly competition win cash reward",
    "Urgent your account has been suspended verify link",
    "Get rich quick earn money from home guaranteed",
    "Call now to claim your free vacation voucher",
    "Exclusive deal just for you free gift card",
    "You have been selected for a cash bonus click",
    "Cheap meds online no prescription needed order now",
    "Winner alert claim your free reward today",
    "Hot singles in your area click to chat now",
    "Congratulations free credit score check click here",
    "Double your income working from home no experience",
    "Final notice claim your unclaimed prize money",
]

ham_samples = [
    "Hey are we still meeting for lunch today",
    "Please find attached the project report for review",
    "Can you send me the notes from yesterday lecture",
    "Mom called and asked if you are coming home",
    "The team meeting is scheduled for 3 pm tomorrow",
    "Happy birthday hope you have a wonderful day",
    "I will be late by ten minutes stuck in traffic",
    "Did you finish the statistics assignment yet",
    "Let us go for coffee after the lab session",
    "Reminder to submit your lab record by Friday",
    "Thanks for helping me with the python code",
    "What time does the library close tonight",
    "Please review the pull request when you get time",
    "See you at the gym this evening",
    "Good morning have a productive day ahead",
]

texts = spam_samples + ham_samples
labels = [1] * len(spam_samples) + [0] * len(ham_samples)  # 1 = Spam, 0 = Ham

df = pd.DataFrame({"Text": texts, "Label": labels})

print("=" * 65)
print("OPEN-ENDED PROGRAM 2: SPAM DETECTION USING NAIVE BAYES")
print("=" * 65)
print(f"Total messages: {len(df)} (Spam: {sum(labels)}, Ham: {len(labels) - sum(labels)})")

# 2. Manual Bayes Theorem & Conditional Probability Demonstration
p_spam = sum(labels) / len(labels)
p_ham = 1 - p_spam
keyword = "free"
spam_with_kw = sum(1 for t in spam_samples if keyword in t.lower().split())
ham_with_kw = sum(1 for t in ham_samples if keyword in t.lower().split())

p_kw_given_spam = (spam_with_kw + 1) / (len(spam_samples) + 2)  # Laplace smoothed
p_kw_given_ham = (ham_with_kw + 1) / (len(ham_samples) + 2)
p_kw = p_kw_given_spam * p_spam + p_kw_given_ham * p_ham
p_spam_given_kw = (p_kw_given_spam * p_spam) / p_kw

print("\n--- 1. Bayes Theorem Demonstration (Keyword: 'free') ---")
print(f"Prior P(Spam)              = {p_spam:.4f}")
print(f"Prior P(Ham)               = {p_ham:.4f}")
print(f"Likelihood P('free'|Spam)  = {p_kw_given_spam:.4f}")
print(f"Likelihood P('free'|Ham)   = {p_kw_given_ham:.4f}")
print(f"Posterior P(Spam|'free')   = {p_spam_given_kw:.4f}")

# 3. Train-Test Split & Multinomial Naive Bayes
X_train, X_test, y_train, y_test = train_test_split(
    df["Text"], df["Label"], test_size=0.3, random_state=42, stratify=df["Label"]
)

vectorizer = CountVectorizer(stop_words="english")
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

nb_model = MultinomialNB(alpha=1.0)
nb_model.fit(X_train_vec, y_train)
y_pred = nb_model.predict(X_test_vec)
y_prob = nb_model.predict_proba(X_test_vec)[:, 1]

# 4. Classification Metrics
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
cm = confusion_matrix(y_test, y_pred)

print("\n--- 2. Naive Bayes Classification Metrics ---")
print(f"Accuracy  : {acc:.4f}")
print(f"Precision : {prec:.4f}")
print(f"Recall    : {rec:.4f}")
print(f"F1-Score  : {f1:.4f}")
print("\nConfusion Matrix (Rows: Actual [Ham, Spam], Cols: Predicted):")
print(cm)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Ham", "Spam"], zero_division=0))

# 5. Test on unseen custom messages
custom_msgs = [
    "Congratulations! Claim your free cash prize now",
    "Hey, can we reschedule our meeting to 4 pm?",
]
custom_preds = nb_model.predict(vectorizer.transform(custom_msgs))
custom_probs = nb_model.predict_proba(vectorizer.transform(custom_msgs))[:, 1]
print("--- 3. Custom Message Predictions ---")
for msg, pred, prob in zip(custom_msgs, custom_preds, custom_probs):
    label_str = "SPAM" if pred == 1 else "HAM"
    print(f"Message: '{msg}' -> {label_str} (P(Spam)={prob:.4f})")

# 6. Confusion Matrix Plot
fig, ax = plt.subplots(figsize=(5, 4))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(["Ham", "Spam"])
ax.set_yticklabels(["Ham", "Spam"])
ax.set_xlabel("Predicted Label")
ax.set_ylabel("True Label")
ax.set_title("Naive Bayes Spam Detection - Confusion Matrix")
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
plt.tight_layout()
plot_path = os.path.join(OUTPUT_DIR, "OpenEnded_Program2_Output_1.png")
plt.savefig(plot_path, dpi=150)
plt.close()
print(f"\nPlot saved to: {plot_path}")
