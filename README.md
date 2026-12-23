# Generatin-brain-mri-image

**[Open live demo · Synthetic Brain MRI Lab](https://synthetic-brain-mri-lab.vercel.app/)**

Load the fictional example to compare missed cases, false alarms, sensitivity and false-positive rates.
Generating Brain Tumor MRI images for Data Augmentation using Generative Adversarial Networks

## Research conclusion

This project demonstrates synthetic brain MRI image generation using a DCGAN. Its potential application is to supplement training data for tumour-detection research. The benefit remains unmeasured and can be tested by comparing models with and without synthetic augmentation on held-out real patient scans. Clinical use would require separate validation.

## Research and demo workflow

```mermaid
flowchart TD
  A["MRI research inputs"] --> B["DCGAN image generation"]
  B --> C["Synthetic MRI examples"]
  D["Two sets of aggregate model results"] --> E["Demo compares missed cases and false alarms"]
```

The research notebook demonstrates image generation. The separate browser demo compares aggregate outcomes using fictional defaults and performs no diagnosis.

## Interactive app

Open [Synthetic Brain MRI Lab](docs/index.html) locally in a browser after downloading or cloning the repository. The app compares aggregate results for two models and reports missed positive cases, false alarms, sensitivity and the false-positive rate. The built-in example uses fictional numbers. The page performs calculations locally and requires no model checkpoint or dependencies.

### Reproduce the fictional comparison

Choose **Fictional balanced example**. Both sets of results represent 40 positive and 60 negative cases.

| Measure | Real-only training | Real and synthetic training |
| --- | ---: | ---: |
| Missed positives | 10 | 6 |
| False alarms | 6 | 9 |
| Sensitivity | 75% | 85% |
| False-positive rate | 10% | 15% |

The example illustrates a trade-off of four fewer missed positives and three additional false alarms. For an actual experiment, evaluate both models on the same held-out real cases. Equal class totals alone cannot establish that the underlying cases were identical.

## Deploy on Vercel

Import this GitHub repository into Vercel and deploy from the repository root. The checked-in configuration serves the static app from `docs/`. No environment variables are required.


## Local trained-generator inference

The browser app remains a separate aggregate-metrics comparison tool. The new [inference runner](infer.py) actually calls a Keras generator when a trained checkpoint is supplied; it does not use the metrics calculator to generate images. It reads the latent input dimension from the model and writes generated PNG images plus a JSON manifest (model SHA-256, seed, image shape and runtime version).

A trained generator checkpoint is **not currently included**. Export the trained generator object from the original training environment with `generator.save("generator.keras")` (use the actual variable holding the trained generator). Verify the generator's latent distribution and final output activation against the original training code before use; this runner assumes normally distributed latent noise and channel-last output. Keep the model, patient data and output files local unless their provenance and publication permissions are confirmed.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-inference.txt
python infer.py /path/to/generator.keras --output-range tanh --count 8 --seed 42 --out inference-output
python -m unittest discover -s tests -v
```

Use `--output-range tanh` only for a generator trained to output [-1, 1]; `unit` and `byte` support [0, 1] and [0, 255] respectively. Only load models from a trusted source. Local tests use an explicitly artificial fixture generator for input/output validation. No new trained MRI checkpoint was available or run in this update. Generated samples are synthetic research outputs, not real patient scans, and cannot be used for diagnosis.
