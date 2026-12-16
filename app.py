from pathlib import Path
from io import BytesIO

import pandas as pd
from sklearn.metrics import confusion_matrix
from routing import classify, history, parse_csv, report, REVIEW
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline

st.set_page_config(page_title="IntentDesk", page_icon="📨", layout="wide")
source = Path(__file__).with_name("tickets.csv")
data = pd.read_csv(source)


@st.cache_resource
def train(rows):
    model = make_pipeline(
        TfidfVectorizer(stop_words="english", ngram_range=(1, 2)),
        LogisticRegression(C=6),
    )
    x, y = rows.message, rows.team
    predictions = cross_val_predict(model, x, y, cv=4)
    return model.fit(x, y), predictions


model, predictions = train(data)
teams = list(model.classes_)
st.html(source.with_name("theme.html"))
colors = {"Account": "#b59aff", "Billing": "#4ae3c1", "Delivery": "#ffbf66",
          "Returns": "#ff86b0", REVIEW: "#8abfff"}


def probability(team, score=None):
    label = "—" if score is None else f"{score:.1%}"
    st.html(f"""
        <section class="id-score" style="--tone:{colors[team]}">
          <div><i></i>{team}<strong>{label}</strong></div>
          <meter aria-label="{team}" min="0" max="1" value="{score or 0}"></meter>
        </section>""")


single, batch, dashboard, archive, evaluation = st.tabs(
    ["Classify ticket", "Batch CSV", "Analytics", "History & queues", "Model evaluation"])


def table(rows, name):
    st.dataframe(rows, hide_index=True, width="stretch",
                 column_config={k: st.column_config.NumberColumn(format="percent")
                                for k in ["confidence", *teams]})
    st.download_button("Download report", report(rows), name + ".csv", "text/csv",
                       key=name, on_click="ignore")


with single:
    left, right = st.columns([1.1, 1], gap="large")
    with left, st.container(key="composer", border=True):
        st.subheader("Customer message")
        message = st.text_area("Customer message", "I was charged twice for my order.",
                               height=155, max_chars=1500, label_visibility="collapsed").strip()
        if st.button("Classify & route", type="primary", icon=":material/send:"):
            if message:
                result = classify(model, [message], "Single")
                history(result)
                st.session_state.latest = result
            else:
                st.warning("Enter a message first.")
        st.caption("Assignments stay in IntentDesk. Avoid sensitive customer information.")
    with right, st.container(key="probabilities", border=True):
        latest = st.session_state.get("latest")
        if latest is None or latest.message.iloc[0] != message:
            st.subheader("Department probabilities")
            st.caption("Classify a ticket to compare the four teams.")
            for team in teams:
                probability(team)
        else:
            row = latest.iloc[0]
            if row.department == "Unknown":
                st.warning("No recognized terms. Assigned to manual review.")
            else:
                st.subheader(f"{row.department} · {row.confidence:.1%}")
                st.write(row.intent)
                st.caption("Assigned queue • " + row.queue)
                for team in sorted(teams, key=lambda t: row[t], reverse=True):
                    probability(team, float(row[team]))
                vector = model[0].transform([message])
                st.caption("Matched terms · " + ", ".join(model[0].get_feature_names_out()[vector.indices]))
            st.download_button("Download prediction", report(latest), "ticket.csv", "text/csv")

with batch:
    st.subheader("Route multiple tickets")
    st.caption("Upload a UTF-8 CSV with a message column. Only this column is processed.")
    st.download_button("Download sample CSV", source.with_name("sample.csv").read_bytes(),
                       "sample.csv", "text/csv")
    upload = st.file_uploader("Ticket CSV", type=["csv"], max_upload_size=5)
    if upload is not None:
        try:
            messages = parse_csv(BytesIO(upload.getvalue()))
        except (ValueError, UnicodeError) as error:
            st.error(str(error))
        else:
            if st.button(f"Route {len(messages)} tickets", type="primary"):
                results = classify(model, messages, "Batch")
                history(results)
                st.session_state.batch_results = results
            saved = st.session_state.get("batch_results")
            if saved is not None and saved.message.tolist() == messages:
                table(saved, "batch")

records = history()
with dashboard:
    st.subheader("Ticket distribution")
    if records.empty:
        st.info("Route your first ticket to see activity here.")
    else:
        a, b, c = st.columns(3)
        a.metric("Tickets", len(records))
        b.metric("Manual review", int((records.queue == REVIEW).sum()))
        mean = pd.to_numeric(records.confidence).mean()
        c.metric("Mean confidence", "—" if pd.isna(mean) else f"{mean:.1%}")
        st.caption("Assigned tickets by queue · All saved predictions")
        counts = records.queue.value_counts().reindex(teams + [REVIEW], fill_value=0)
        chart = counts.rename_axis("Queue").reset_index(name="Tickets")
        chart["Color"] = chart.Queue.map(colors)
        st.bar_chart(chart, x="Queue", y="Tickets", color="Color", height=280)
        st.caption("Mean confidence excludes messages with no recognized terms.")

with archive:
    st.subheader("Prediction history")
    if records.empty:
        st.info("Saved tickets will appear here.")
    else:
        queue = st.selectbox("Assigned queue", ["All queues", *teams, REVIEW])
        view = records if queue == "All queues" else records[records.queue == queue]
        table(view, "history")

with evaluation:
    st.subheader("Model evaluation")
    a, b, c = st.columns(3)
    a.metric("Training examples", len(data))
    b.metric("Departments", len(teams))
    c.metric("4-fold accuracy", f"{(predictions == data.team).mean():.1%}")
    st.subheader("Confusion matrix")
    st.caption("Rows show actual teams. Columns show predicted teams. Diagonal counts are correct predictions.")
    matrix = confusion_matrix(data.team, predictions, labels=teams)
    st.table(pd.DataFrame(matrix, index=teams, columns=teams))
    st.caption("Each synthetic example was evaluated once on a held-out fold before applying the review rule. Probabilities are uncalibrated.")
    with st.expander("Training dataset"):
        team = st.selectbox("Filter by team", ["All teams", *teams])
        subset = data if team == "All teams" else data[data.team == team]
        st.dataframe(subset, hide_index=True)
        st.download_button("Download displayed CSV", subset.to_csv(index=False), "tickets.csv")

