# Natural corpus-evidence study

The current annotation protocol uses `passage_protocol_v4.py` and the
request-bound output adapter `passage_output.py`. The latter keeps request
identity out of the model's answer and validates its judgment against the
original item. `passage_jury.py` supplies the adjudication rules.

## Annotation exchange

The package does not choose an inference service or contain credentials.
Export the exact prompts and JSON schemas for prepared items:

```sh
python -m natural.annotation_exchange export --items prepared-items.jsonl --output requests
```

Use an inference client of your choice to process each request's `prompt` and
`output_schema`. Save one JSON line with `request_id`, `status` and `judgment`.
Valid completion statuses are `completed`, `refused`, `truncated` and `failed`.
Only completed responses contain a judgment. Run initial judges independently;
`passage_output.adjudication_prompt` builds the blinded conditional adjudication
prompt without exposing model names.

```sh
python -m natural.annotation_exchange import --requests requests \
  --responses responses.jsonl --model judge-a --output judgments-a
```

Every response remains tied to its original input hash. Missing, refused,
truncated and invalid outputs remain explicit; no label is inferred from them.
The API transport is independent of the scientific prompt and validation rules.

## Data and analysis

`wikidata_entities.py` acquires candidates; `endpoint_corpus.py` and
`corpus_execution.py` record bounded indexed-corpus searches. `historical_answers.py`
defines historical reference matching. The study does not require external
fact verification as an inclusion criterion. An unattested claim may still
appear elsewhere in the pretraining corpus.

Source queries, model responses and extracted features are separate inputs.
The appendix and accompanying coverage information specify the exact evaluated
models, corpus indexes, annotation decisions and temporal scope.
