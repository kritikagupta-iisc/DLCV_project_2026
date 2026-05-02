# Activation Steering for Contextual Faithfulness in VLMs

This repository contains the code and experiments for the project **"Activation Steering for Contextual Faithfulness in VLMs"**, implemented on the BLIP vision–language model using COCO-QA color questions.

The core idea is to build **contrastive steering vectors** from internal activations and inject them into selected layers of BLIP’s encoders at inference time, without any finetuning, in order to encourage context-faithful, grounded answers.

## Project Structure

- `blip-vision-only-steering-cocoqa-experiment-color.ipynb`
  - Vision-only activation steering for BLIP on COCO-QA color questions.
  - Constructs a **vision steering vector** by contrasting activations for color vs. grayscale images at a chosen vision-encoder layer.
  - Attaches a forward pre-hook on the vision encoder to add the scaled steering vector before the layer processes the features.
  - Sweeps layers and steering strengths (alphas) to find the best intervention point and evaluates exact-match accuracy on the COCO-QA color subset.

- `blip-text-steering-cocoqa-experiment-color-final.ipynb`
  - Text-only activation steering for BLIP on COCO-QA color questions.
  - Implements two text-side modes:
    - **Dynamic steering** – original question as positive, color-stripped (color-neutral) question as negative.
    - **Image-context steering** – image-derived caption context plus question as positive, question-only as negative.
  - Builds text steering vectors from BLIP text-encoder hidden states and injects them via forward hooks at a selected text layer.
  - Runs layer and alpha sweeps (with and without CLS pooling) and evaluates exact-match accuracy on the color subset and larger samples from COCO-QA.

- `blip_joint_vision_text_steering_cocoqa_color_final.ipynb`
  - Joint steering where both **vision** and **text** steering vectors are applied in a single forward pass.
  - Loads or builds:
    - Vision steering vector at the best vision layer (e.g., layer 6, alpha ≈ 0.75).
    - Text steering vector at the best text layer (e.g., layer 7, alpha ≈ 0.25).
  - Uses image-context-based steering on the text side and applies both hooks during BLIP generation to obtain one jointly-steered answer per question.
  - Evaluates baseline vs. joint-steered exact-match accuracy and saves results to CSV.

## Method Overview

The project follows a three-stage pipeline applied separately to the vision and text encoders and then jointly:

1. **Hidden-state extraction**  
   - Run BLIP on images and image–question pairs and collect hidden states at each encoder layer (vision or text).

2. **Contrastive steering vector construction**  
   - Vision-only: contrast color vs. grayscale image representations at a chosen layer.
   - Text-only (dynamic): contrast original question vs. color-neutral question.
   - Text-only (image-context): contrast context-enriched vs. context-free prompts.
   - Normalize the mean difference of pooled hidden states to obtain a **unit steering vector** per setting.

3. **Inference-time intervention**  
   - Attach lightweight PyTorch hooks to the chosen encoder layer(s).
   - For each forward pass, add the scaled steering vector 
     \(h' = h + alpha v\) before the layer processes the activations.
   - Keep the base BLIP weights frozen; only activations are modified at inference time.

Joint steering applies both the vision and text hooks simultaneously so that a single generate call uses both modified representations.

## Dataset and Task

- **Dataset:** COCO-QA color questions (subset of COCO-QA filtered to color-type questions).
- **Task:** Visual question answering – predict the correct color answer given an image and a color question 
- **Metric:** Exact-match accuracy on the color answers, after cleaning and normalizing predicted and gold strings.


## Dependencies

All notebooks are written for Python 3 and use PyTorch and Hugging Face Transformers:

- `torch`, `torchvision`, `torch.nn.functional`
- `transformers` (BLIP models: `Salesforce/blip-vqa-base`, `Salesforce/blip-image-captioning-base`)
- `pillow` (`PIL`), `matplotlib`
- `pandas`, `numpy`
- `tqdm`, `scikit-learn` (for metrics like `accuracy_score`, `f1_score`)

The notebooks are designed to run on GPU (e.g., CUDA, T4) but can fall back to CPU with reduced speed.

## How to Run

1. **Set up environment**
   - Create a Python 3 environment and install the required libraries:

     ```bash
     pip install transformers torch torchvision pillow pandas tqdm scikit-learn matplotlib
     ```

2. **Prepare COCO-QA data**
   - Download the COCO-QA dataset (or the provided color-question CSV) and ensure that:
     - The CSV has columns `imageid`, `question`, `answer` (and optionally `questiontype` / `task`).
     - Image files from COCO are accessible (e.g., via local folder or COCO image URLs).
   - Update the `DATA_RAW_CSV`, `DATA_CLEANED_CSV`, `VECTOR_DIR`, and image-path configuration cells at the top of each notebook to match your file layout.

3. **Run individual experiments**
   - **Vision-only:** `blip-vision-only-steering-cocoqa-experiment-color.ipynb` and run all cells.
     - First it will clean the dataset, then sweep layers and alphas, and finally run full-dataset evaluation with the best layer and alpha.
   - **Text-only:** `blip-text-steering-cocoqa-experiment-color-final.ipynb`.
     - Run the dynamic and image-context experiments, inspect `layerresults` tables, and (optionally) save `blip_text_only_steering_results.csv`.
   - **Joint steering:** `blip_joint_vision_text_steering_cocoqa_color_final.ipynb`.
     - Ensure that the best vision and text vectors (e.g., `best_layer_6_vision.pt`, `best_layer_7_text.pt`) exist in `data/vectors/`.
     - Run the notebook to compute or load vectors, perform joint inference, and write `blip_joint_vision_text_steering_results.csv`.
