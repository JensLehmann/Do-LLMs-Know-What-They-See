# Reproducing training-text variants

`exposurelab.source_variant` creates a separate source tree with an explicit
training format. The base repository keeps its declarative generator. Each
variant records all copied and changed file hashes in `source-variant.json`.
Existing output directories and nested variant construction are rejected.

Supported formats:

| Kind | Target-fact text | Neutral pair text |
| --- | --- | --- |
| `mixed_qa` | Two declarative and two plain question/answer templates | Declarative |
| `native_chat` | Two declarative and two serialized native-chat templates | Declarative |
| `balanced_chat` | Same as `native_chat` | Declarative and native chat |

The unbalanced `native_chat` variant can expose fact dose through chat frequency;
it is retained as a developmental comparison. At C16 and F0/4/16,
`balanced_chat` gives every subject–object pair eight chat presentations,
including distractor pairs. Subject/user and object/assistant roles are fixed.
Other dose schedules are rejected. This construction controls that formatting
cue; it does not establish that the neutral text has no other effect.

## Freeze native-chat templates

Load the tokenizer from an immutable revision and serialize the fixed message
contents. This requires the tokenizer dependencies, but not model weights:

```python
import hashlib
from pathlib import Path
from transformers import AutoTokenizer
from exposurelab.io import atomic_json
from exposurelab.qa_rendering import serialize_pair_qa_templates, serialize_qa_templates

model = "allenai/OLMo-2-1124-7B-Instruct"
revision = "470b1fba1ae01581f270116362ee4aa1b97f4c84"
tokenizer = AutoTokenizer.from_pretrained(model, revision=revision, trust_remote_code=False)
formatter = lambda messages: tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=False
)
record = {
    "schema": 1,
    "model": model,
    "revision": revision,
    "chat_template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
    "qa_templates": serialize_qa_templates(formatter),
    "pair_templates": serialize_pair_qa_templates(formatter),
}
target = Path("outputs/chat-templates.json")
if target.exists():
    raise FileExistsError("Preserve existing templates.")
atomic_json(target, record)
```

Before training, verify that substituting actual entity names into these strings
equals serializing the actual messages. Tokenize with `add_special_tokens=False`
and compare with `apply_chat_template(..., tokenize=True)`. Check that every
training question's token prefix equals its inference prefix generated with
`add_generation_prompt=True`. Record those checks separately. A hash records an
identity; it does not prove these equivalences.

## Materialize and audit

```sh
python -m exposurelab.source_variant \
  --kind balanced_chat --templates outputs/chat-templates.json \
  --output outputs/balanced-source
cd outputs/balanced-source
python -m exposurelab design --config configs/pilot.json --output outputs/pilot
python -m exposurelab render --design outputs/pilot --run 0
```

Use `--kind mixed_qa` without `--templates` for plain question/answer text.
Run each subsequent preparation, audit and training command from the selected
source tree so the renderer, text auditor and provenance recorder agree on the
variant. Record the source identity and the complete rendered and packed-stream
hashes. Audit every intended run.

A newly materialized tree has a new source identity even if its rendered
passages reproduce a historical run exactly. Historical experiments retain
their original identities. These tools do not reproduce training weights by
themselves: tokenizer/runtime versions, replay, packed streams, optimizer
settings, randomness and delivered exposure ledgers also matter.
