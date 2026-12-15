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

## Deploy on Vercel

Import this GitHub repository into Vercel and deploy from the repository root. The checked-in configuration serves the static app from `docs/`. No environment variables are required.
