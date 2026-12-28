# When do people repeat themselves to an AI chatbot?

[![tests](https://github.com/ashkan-rouzafzay/ai-chat-repeats-analysis/actions/workflows/tests.yml/badge.svg)](https://github.com/ashkan-rouzafzay/ai-chat-repeats-analysis/actions/workflows/tests.yml)

If a user asks the same thing twice, has the chatbot lost the context? This project looks for that signal in **88,238 real conversations** and shows the results in a Streamlit dashboard for UX designers of chatbots.

Individual project for the Master's Data-Driven Design at HU University of Applied Sciences Utrecht.

![Dashboard](images/dashboard.png)

## Key insights

- **People rarely say "you forgot".** Only 0.08% of English follow-up prompts contain a phrase like this. They just ask again.
- **Repeats become more common later in a conversation.** At the 3rd prompt 0.4% repeat an earlier prompt exactly. From the 21st prompt this is about 1.75%.
- **An answer that stops halfway doubles the repeats.** After a cut-off answer 13.3% of prompts are a repeat, against 6.3% otherwise. That is a reason to repeat, but not lost context.
- **The average misleads.** The mean is 2.8 prompts per conversation, but 49% of users ask only once.

## Approach

1. Load the raw conversations and turn them into one row per message
2. Clean the data and log every step: empty prompts, redacted text and copied templates
3. Define signals: a phrase, the same question asked again, sent twice, or slightly rewritten
4. Compare the signals per prompt, not per conversation, because long conversations have more chances to repeat
5. Test how much the results depend on my own threshold

## Limits

- A repeat is a signal, not proof of lost context.
- The data is one of six parts, from April and May 2023. Toxic conversations were already removed.
- The pattern is a correlation: long conversations are also different kinds of tasks.

## Run the dashboard

```bash
pip install -r requirements.txt
streamlit run app.py
```

To run `analysis.ipynb` as well, download the first Parquet file of [WildChat](https://huggingface.co/datasets/allenai/WildChat) (licence ODC-BY) into `dataset/`.

## Privacy

`outputs/` holds only numbers per prompt, without message text. The example panel uses a small, hand-picked set of harmless conversations. Running the notebook creates a new, larger set, so check it before you share it.

## Tools

Python, pandas, Streamlit, Plotly, seaborn

## Tests

```bash
pip install pytest
pytest
```
