# RetinaAI · Multimodal diabetic retinopathy screening

**Research prototype** · Python · ResNet50 · Feature fusion · Model calibration

RetinaAI explores how to combine a retinal fundus photograph with measurements extracted from the same image. The model predicts a distribution over five diabetic retinopathy severity grades and combines the probabilities of grades 2–4 into a referral score.

[Model specification](AI_SPEC.md) · [Release manifest](AI_RELEASE_MANIFEST.md) · [Reproducibility record](REPRODUCIBILITY_RECORD.md) · [Training code](aiml/scripts/train_and_calibrate.py)

> **Scope**  
> This repository documents the AI/ML subsystem for a Smart India Hackathon 2026 project. It is intended for research and education. Clinical performance has not been established here. Do not use it for diagnosis or patient referral decisions.

## How the model works

The two branches describe the same image in different ways. ResNet50 learns visual patterns from pixels. The second branch projects 16 engineered image features into a compact representation.

```mermaid
flowchart TD
    A[Fundus image] --> B[ResNet50]
    A --> C[16 engineered features]
    B --> D[2048 pooled features]
    C --> E[32 projected features]
    D --> F[2080 combined features]
    E --> F
    F --> G[128 hidden units]
    G --> H[Five grade probabilities]
```

The classifier produces five logits. Softmax turns them into probabilities for grades 0 through 4. The referral score is **P₂ + P₃ + P₄**. A separate threshold converts that score into a binary research label. The threshold affects the binary output while leaving the five probabilities unchanged.

## Data and evaluation

The [training script](aiml/scripts/train_and_calibrate.py) generates 200 synthetic fundus images representing both eyes of 100 simulated patients. It assigns 70 patients to training, 15 to validation and 15 to testing. This setup tests the pipeline on generated examples. It does not establish performance on real retinal photographs.

| Evaluation question | What to check before interpreting results |
| --- | --- |
| Which images were evaluated? | Identify the source, sample counts and synthetic or real status of each split. |
| Were splits independent? | Check patient identifiers across training, validation and test splits. For generated samples, document how related variants were grouped. |
| Which threshold produced the results? | The script uses 0.17 during epoch validation, then calibrates a threshold for final evaluation. The [release manifest](AI_RELEASE_MANIFEST.md) records 0.19 for the frozen model. |
| Does fusion improve performance? | Compare the fused model with image-only and engineered-feature-only baselines on the same held-out examples. |

For a reproducible comparison, report sensitivity and specificity at the chosen validation threshold alongside the held-out confusion matrix. Keep synthetic and real-image results separate.

## Inspect the project locally

Install Git, Git LFS and Python 3. Copy the current repository URL from GitHub’s **Code** menu. The commands below start in the cloned repository root.

```bash
git lfs install --local
git lfs pull
git lfs ls-files
git rev-parse HEAD
```

Verify the downloaded checkpoint against the SHA-256 digest in the [reproducibility record](REPRODUCIBILITY_RECORD.md). This check reads the file without loading the model.

```python
from hashlib import sha256
from pathlib import Path

checkpoint = Path("aiml/models_weights/resnet50_fusion_v1.0.0.pt")
digest = sha256()
with checkpoint.open("rb") as stream:
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
print(digest.hexdigest())
```

The [root entry point](train_calibrate.py) delegates to the [training and calibration script](aiml/scripts/train_and_calibrate.py). Review its imports, input paths and output locations before running experiments. The steps above verify artifact identity only. They do not reproduce training or validate model performance.

## Repository guide

| Path | Contents |
| --- | --- |
| [aiml/src](aiml/src/) | Core implementation |
| [aiml/training](aiml/training/) | Training and dataset code |
| [aiml/evaluation](aiml/evaluation/) | Evaluation resources |
| [aiml/tests](aiml/tests/) | Test suite |
| [aiml/models_weights](aiml/models_weights/) | Model checkpoints tracked with Git LFS |
| [docs](docs/) | Supporting documentation |

## Reproduction checklist

Record the commit ID, checkpoint digest, Python and dependency versions, dataset provenance, split identifiers, random seeds and threshold with each run. Preserve the original release artifacts and write new results to a separate location.
