import tkinter as tk
from tkinter import messagebox
import pickle

# Load saved model and vectorizer
model = pickle.load(open("model/spam_model.pkl", "rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))

# Function to predict
def predict_spam():
    email_text = text_entry.get("1.0", tk.END).strip()
    if email_text:
        vec = vectorizer.transform([email_text])
        prediction = model.predict(vec)[0]
        result = "Spam" if prediction == 1 else "Not Spam"
        messagebox.showinfo("Prediction Result", f"The email is: {result}")
    else:
        messagebox.showwarning("Input Error", "Please enter the email text!")

# GUI window
root = tk.Tk()
root.title("Spam Email Classifier")

tk.Label(root, text="Enter Email Text:", font=("Arial", 14)).pack(pady=10)
text_entry = tk.Text(root, height=10, width=50)
text_entry.pack(pady=10)

tk.Button(root, text="Check Spam", command=predict_spam, font=("Arial", 12), bg="green", fg="white").pack(pady=10)

root.mainloop()
