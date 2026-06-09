# Selected Assignment: Assignment 1 from `sp_problem_1.docx`

## Summary

Pick **Assignment 1: Feature Extraction and HMM-GMM Based Speech Recognition**.

Reason: it is the safest choice for **ease + marks**. It has the clearest grading surface and avoids the extra risk of DNN alignment, language-model integration, triphone modeling, beam search-heavy continuous recognition, and multilingual data preparation.

Important implementation correction: TIMIT is a continuous-speech corpus, not a pre-isolated-word corpus. To make Assignment 1 work as an isolated-word recognizer, use TIMIT `.WRD` word-boundary files to slice utterances into per-word audio segments.

## Comparison

- **Assignment 1:** Best choice. Moderate implementation, clear rubric, easiest to demonstrate marks if TIMIT word boundaries are handled correctly.
- **Assignment 2:** Harder because DNN-HMM needs training labels/alignment and model tuning.
- **Assignment 3:** More analysis marks, but requires acoustic + language model integration and N-gram comparisons.
- **Assignment 4:** Harder than Assignment 1 because triphone modeling, beam search, and continuous speech increase complexity.
- **Assignment 5:** Hardest because multilingual data preparation, multiple language models, and language-wise evaluation add risk.

## Implementation Stack

- `librosa`: audio loading and MFCC extraction.
- `scipy`: signal processing and preprocessing utilities.
- `hmmlearn.GMMHMM`: HMM-GMM training with Baum-Welch internally.
- `matplotlib`: waveform, spectrogram, and MFCC visualizations.
- `sklearn`: optional metrics, confusion matrix, or initialization support.
for dataset

Option for dataset
import kagglehub
path = kagglehub.dataset_download("nltkdata/timitcorpus")

print("Path to dataset files:", path)


## Output / Notebook Outline
Leave markdown space to introduce group of coders and their ids. 
Then Start with introducing the problem statement and giving a brief outline.
Each task in assignment should become a sub header in notebook with marks mentioned.
Each task should get a
- intro markdown explaining what is done in this section. justifying any choices made
- code block with inline comments and sections ensuring clean and labeled code
- takeaways block which comments on the output of the code block and what we learnt.

## Task List

1. Set up the TIMIT dataset using the official `TRAIN/` and `TEST/` split.
2. Parse TIMIT `.WRD` files and extract isolated word segments from raw utterances.
   - Each `.WRD` row provides `start_sample end_sample word`.
   - Do not remove silence before this slicing step, because that would invalidate the sample indices.
3. Select a manageable vocabulary.
   - Use the top 20 most frequent words from training `.WRD` files.
   - Keep words with at least 30 training examples where possible.
   - Document the final selected vocabulary and counts.
4. Apply preprocessing to each extracted word segment.
   - Pre-emphasis with `alpha = 0.97`.
   - Framing with a 25 ms window.
   - 10 ms hop.
   - Hamming window.
   - Optional energy-based silence trimming only on extracted word-segment edges.
5. Extract 39-dimensional acoustic features.
   - 13 MFCC coefficients, including `c0-c12`.
   - Delta coefficients.
   - Delta-delta coefficients.
6. Create required visualizations for one representative word sample.
   - Raw waveform.
   - Pre-emphasized waveform.
   - Log-magnitude spectrogram.
   - MFCC heatmap.
   - Every figure must include a title and a 1-2 sentence interpretation.
7. Train HMM-GMM models.
   - Train one word-level HMM per selected vocabulary word.
   - Use a 5-state left-to-right/Bakis topology.
   - Use 4 GMM components per state by default.
   - Try 8 GMM components only if time permits and the training data is sufficient.
   - Train using `hmmlearn.GMMHMM`; explain Baum-Welch training in the report.
8. Decode test samples.
   - Score each test word against every trained word model.
   - Predict the word whose model gives the best log-likelihood.
   - Use Viterbi decoding via `model.decode()` from `hmmlearn`.
   - Explain the Viterbi recurrence in the report.
9. Evaluate results.
   - Recognition accuracy.
   - Word Error Rate.
   - Confusion matrix.
   - Per-word accuracy table.
   - Note that for isolated single-word recognition, `WER = 1 - accuracy` when insertions/deletions are not modeled separately.
10. Prepare the final submission.
    - Code or notebook that runs end-to-end.
    - Pipeline explanation.
    - Algorithm notes for MFCC, HMM-GMM, Baum-Welch, and Viterbi.
    - Required plots with interpretations.
    - Final metrics table.
    - Limitations, such as small vocabulary size or limited subset size.

## Rubric Mapping

- **Speech Preprocessing, 2 marks:** pre-emphasis, framing, Hamming windowing, and silence removal/edge trimming are implemented and shown.
- **Feature Extraction, 2 marks:** MFCC, delta, and delta-delta features are extracted; spectrogram and MFCC maps are included.
- **HMM-GMM Acoustic Modeling, 3 marks:** 5-state left-to-right HMM topology is stated, GMM emissions are trained, and Baum-Welch transition/emission estimation is covered through `hmmlearn.GMMHMM`.
- **Decoding, 2 marks:** Viterbi decoding is performed with `model.decode()` and explained in the report.
- **Evaluation, 2 marks:** recognition accuracy and WER are reported, with confusion matrix and per-word accuracy as supporting diagnostics.

## QC Checklist

- TIMIT is described as continuous speech, and isolated words are created using `.WRD` boundary files.
- Official TIMIT `TRAIN/` and `TEST/` split is used; no random speaker-mixing split.
- Vocabulary selection rule is documented: top 20 frequent words, minimum 30 training examples where possible.
- Final selected vocabulary and train/test counts are included.
- Preprocessing parameters are stated: `alpha = 0.97`, 25 ms frame, 10 ms hop, Hamming window.
- Silence trimming is applied only after `.WRD` extraction or clearly described as word-edge cleanup, not before boundary slicing.
- MFCC setup is stated: 13 MFCCs + delta + delta-delta = 39-dimensional features.
- HMM topology is stated: 5-state left-to-right/Bakis HMM per word.
- GMM setting is stated: 4 components per state by default.
- Baum-Welch training is covered through `hmmlearn.GMMHMM` and explained in the writeup.
- Viterbi decoding is performed and explained.
- Accuracy, WER, confusion matrix, and per-word accuracy are included.
- Report explicitly notes that isolated single-word WER is equivalent to `1 - accuracy` under the simplified setup.
- All required plots have titles and short interpretations.
- Dataset paths and execution steps are documented.
- Code or notebook runs end-to-end without hidden manual steps.
- Notebook doesn't look like it is written with LLMs (no unnecessary edit comemnts, emoticons)
- check if the output clearly shows with print outs all decision points as well as each question asked in assignment
