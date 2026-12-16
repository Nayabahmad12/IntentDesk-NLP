# IntentDesk

Classify English support tickets into Account, Billing, Delivery or Returns. The app runs locally and assigns tickets to local queues.

## Run on this Windows computer

1. Open the IntentDesk folder in VS Code.
2. After setup, double-click Start-IntentDesk.cmd to start Streamlit. If it is already running, use the URL in the terminal.
3. Select **Classify & route**. Try "Please reset my password" or "My package is late".
4. Open **Model evaluation** to inspect, filter or download examples.
5. Stop a terminal session with Ctrl+C.

The bundled synthetic dataset yields 77.1% accuracy in four-fold cross-validation (37 of 48 tickets). This small sample is for demonstration.

## Fresh installation on Windows

Install Python 3.14 and VS Code. Clone this repository or extract the ZIP, open the folder containing app.py and choose Terminal > New Terminal. Run each line in PowerShell with internet access for installation.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe test_app.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## How it works

1. pandas reads tickets.csv, an original synthetic dataset of 12 messages per team.
2. TF-IDF gives a numerical weight to words and two-word phrases after removing common English words.
3. Logistic regression learns which features predict each team. Four-fold stratified cross-validation refits the entire pipeline on each training fold before scoring unseen rows.
4. The app trains a final model on all rows. A top score below 50% prompts review. This is a demonstration threshold. Scores are uncalibrated and unrelated messages can still match familiar words.

To improve the model, append diverse anonymized examples using the same two columns and restart the app. Keep at least four examples per class. Update the total in test_app.py if the dataset size changes. Evaluate on independent real tickets before operational use.


## Working with tickets

- Use Batch CSV with sample.csv or your own UTF-8 message column. Each submission creates new records, including repeated tickets. Limits are 5 MB, 1,000 rows and 1,500 characters per message.
- History & queues filters assigned tickets. Reports include all four probabilities as fractions between 0 and 1. Unknown inputs have blank probabilities. Intent names describe each department broadly.
- Analytics counts all saved assignments. Model evaluation uses the separate labeled training data.
- Messages are stored in plain text in history.sqlite across restarts. Anyone with access to this app or database can read them. Use anonymized messages. No external help desk receives data.
- Restart Streamlit from this folder to apply the dark theme and local server settings.
On Windows after setup, double-click Start-IntentDesk.cmd or run the Streamlit command above in VS Code. Keep the terminal open while using http://localhost:8512. Start only one copy.


