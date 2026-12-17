# Campus · How much should each school influence a shared model?

Three schools start from the same TinyLlama adapter, each with a different number of examples. This local research prototype runs real LoRA training, aggregation and evaluation sequentially on **one machine with synthetic data**. The schools simulate separate workspaces.

![Three schools contribute 19, 14 and 10 training examples. Pooled answer loss changes from 4.43093 to 4.28511 and then 4.06142.](docs/project-overview.png)

[Experiment log](docs/verification.md) · [Aggregation method](docs/federation.md) · [Training implementation](backend/ml.py)

## Read the denominators before comparing schools

The first school contributes 19 of 43 training examples, so it supplies **44.19%** of the weight in the aggregate. Evaluation uses another denominator. Each held-out answer token contributes to the pooled loss, regardless of the school that supplied it. The first school's share of those 400 tokens cannot be inferred from its training weight.

The saved September run shows lower pooled loss after two rounds. Two useful comparisons are still missing from that observation alone. How would a single-school model do on the same evaluation set? Did every school improve, or did a gain on longer answers outweigh a loss elsewhere?

## A design compromise in the shared adapter

Averaging the two low-rank factors keeps their shapes fixed across rounds. When the averaged factors are multiplied, cross terms appear. The result can differ from averaging the dense updates directly. The [method notes](docs/federation.md) explain the distinction and the common starting checkpoint required for each round.

## Inspect access without starting a training job

The [access tests](tests/test_federation_api.py) and [verification record](docs/verification.md) cover the guest before sharing, after access is granted and after revocation. For a smaller check with no model download, run `python3 -m unittest discover -s tests -p 'test_data_limits.py'` from the root.

**Keep the app local.** The architecture simulates institutional separation. It provides no secure aggregation or differential privacy. Model outputs can reveal training information. Use synthetic examples. A first live training or chat request downloads approximately 2.2 GB of weights.

<details>
<summary>Start the local lab and switch between school and guest roles</summary>

## Quick start

Requires Node.js 20.9+ and Python 3.10+ (3.12 recommended), or `uv` to provision Python.

```bash
./scripts/setup.sh
./scripts/dev.sh
```

Open [the local app](http://127.0.0.1:3000). For later sessions, run only `./scripts/dev.sh`. Ports 3000 and 8000 must be available.

The first training or chat request downloads approximately 2.2 GB of model weights; later requests use the cache. Tested on Apple M2 Max with 64 GB RAM; CPU and CUDA paths are unverified.

## Try the demo

All demo accounts use the password **`local-lab`**.

| Role        | Workspace                                                | Capabilities                                                |
| ----------- | -------------------------------------------------------- | ----------------------------------------------------------- |
| Contributor | University of Georgia, Georgia Tech, or Emory University | Upload, train, evaluate, and manage sharing                 |
| User        | Research Guest                                           | Try the base model and shared adapters; view shared metrics |

1. Sign in as a Contributor and open **My institution**.
2. Use the synthetic sample dataset or upload a CSV/JSONL file.
3. Select **Quick experiment · 8 steps** and start fine-tuning.
4. Open **Evaluations** to compare measured base/tuned loss, perplexity, and responses.
5. Enable model access in **Sharing & privacy**, then sign in as User to try it in **Model playground**.

For a shared model, open **Federated learning** and create a collaboration. Join with your school's dataset, sign out, and sign in as another school to join the same draft. Return to the coordinating school and **Start rounds**. Inspect round metrics, export the report, and **Try global model**. Guest sharing is managed on this page.

Both training forms include **Base model** and **Fine-tuning method** dropdowns. TinyLlama + LoRA is currently available; alternatives marked **Coming soon** are disabled.

</details>

<details>
<summary>Inspect the data contract, storage limits and software tests</summary>

## Dataset format

Upload UTF-8 CSV or JSONL with `instruction` and `response` fields. A CSV header must name each field once. When instructions differ only in whitespace or case, the first response is retained. Here is one example row:

```json
{
  "instruction": "Explain gravity.",
  "response": "Gravity attracts objects with mass."
}
```

Limits: 6–500 rows with at least 6 unique instructions, 2 MB per file, 1,500 characters per field, and 256 tokens per formatted training example. Use synthetic or approved de-identified data; automated screening is incomplete.

## Model and privacy

School runs train independent LoRA adapters on [TinyLlama 1.1B Chat](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0). Federated rounds start every school from the same global adapter and average LoRA factors by training-example count. One model job runs at a time. Data and adapters stay in ignored `.local/` storage.

This is real training and aggregation simulated on one computer. It shares inference access and numeric metrics, not datasets or adapter downloads. Embedding export is disabled. Model outputs can still reveal training data. Remote school workers, differential privacy, secure aggregation, and production authentication are not implemented. Keep the demo on localhost. See [the federation method and boundaries](docs/federation.md).

## Checks

```bash
npm run build
npm run format:check
.venv/bin/python -m pytest tests -q
```

See [verification results](docs/verification.md) for model measurements and browser checks, and [backend/ml.py](backend/ml.py) for the pinned model revision and training settings.

</details>
