# Intelligent Document Processing — National ID OCR

An AI-powered document understanding system combining computer
vision, field-aware optical character recognition, and structured
information extraction from national identity documents.

The project demonstrates an end-to-end applied AI pipeline,
from visual field localization to text recognition, normalization,
structural validation, and an interactive application interface.

## Engineering Overview

Identity documents contain heterogeneous information that
requires different recognition and processing strategies.

Rather than applying generic OCR to an entire document,
this system localizes individual fields and applies
field-specific recognition and post-processing techniques.

## System Architecture

```mermaid
flowchart TD
    A[Document Image] --> B[In-Memory Image Decoding]
    B --> C[YOLO Field Detection]
    C --> D[Region Extraction]
    D --> E[Field-Aware Preprocessing]
    E --> F[EasyOCR Recognition]
    F --> G[Candidate Selection]
    G --> H[Text Normalization]
    H --> I[Structured Information Parsing]
    I --> J[Streamlit Application]
    C --> K[Detection Visualization]
    K --> J
```

## Core Capabilities

| Component | Implementation |
|---|---|
| Document field localization | YOLO object detection |
| Text recognition | Arabic and English EasyOCR |
| Image preprocessing | OpenCV and NumPy |
| Numeric recognition | Multi-pass OCR candidate selection |
| Text normalization | Arabic digit and text processing |
| Date extraction | Calendar-aware date validation |
| Information parsing | Egyptian national ID structure |
| Visualization | Field bounding boxes and confidence scores |
| Runtime | CPU-based inference |
| Application | Interactive Streamlit interface |

## Field-Aware OCR Pipeline

The detector identifies five document field categories:

- Full name
- National ID number
- Birth date
- Address
- Country

Each detected region is processed independently.

For numeric fields, the recognition pipeline evaluates
multiple image representations rather than relying on
a single preprocessing strategy.

```mermaid
flowchart TD
    A[Detected Numeric Region] --> B[Grayscale and Upscaling]
    B --> C[Original Grayscale]
    B --> D[Bilateral Filtering]
    B --> E[Adaptive Thresholding]
    B --> F[Morphological Opening]
    C --> G[OCR Candidates]
    D --> G
    E --> G
    F --> G
    G --> H[Confidence and Length Scoring]
    H --> I[Selected Candidate]
    I --> J[Structural Validation]
```

The selection strategy combines recognition confidence
with expected field-length constraints.

This approach is designed to improve robustness against
variations in image quality and document presentation.
Its accuracy improvement has not yet been quantified
on a representative evaluation dataset.

## Engineering Improvements

The application includes:

- In-memory document image processing.
- Portable model path resolution.
- Cached model initialization.
- Input size and image dimension checks.
- Arabic numeral normalization.
- Calendar-aware date validation.
- Rejection of unsupported national ID century prefixes.
- Separation of application execution from module imports.
- Automated regression tests for information parsing.

Structural validation does not establish document
authenticity or verify an individual's identity.

## Technology Stack

| Layer | Technologies |
|---|---|
| Programming language | Python |
| Object detection | Ultralytics YOLO |
| Deep learning runtime | PyTorch, Torchvision |
| Optical character recognition | EasyOCR |
| Image processing | OpenCV, NumPy |
| Application interface | Streamlit |
| Automated testing | Pytest |

## Repository Structure

```text
.
├── app.py
├── best.pt
├── requirements.txt
├── tests/
│   └── test_ocr_logic.py
├── ID_Card(4)(1).ipynb
├── ID_Card_final.ipynb
├── LICENSE
└── README.md
```

The notebooks preserve earlier experimentation.
The application entry point contains the current
inference implementation.

Private document datasets are not required for inference
and are not included in the current repository tree.

## Getting Started

### Prerequisites

- Python 3.10
- pip
- Internet access for initial EasyOCR model downloads

Create an isolated environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Start the application:

```bash
streamlit run app.py
```

The application uses the local `best.pt` checkpoint
and runs inference on the CPU.

The dependency versions were validated in an existing
Python environment. A fresh-environment installation
has not yet been independently verified.

## Testing

Install the test dependency:

```bash
pip install pytest
```

Run the automated tests:

```bash
python -m pytest tests/ -q
```

### Validation Results

| Validation | Result |
|---|---|
| Automated unit tests | 20 passed |
| Detector checkpoint loading | Passed |
| Detector class mapping | 5 matching classes |
| CPU detection smoke test | Passed |
| EasyOCR initialization | Passed |
| Synthetic numeric recognition | Passed |
| Pipeline smoke test | Passed |

### Preliminary Runtime Measurement

A single CPU detection run using a synthetic
640 × 640 image produced the following timings:

| Stage | Time |
|---|---:|
| Preprocessing | 16.26 ms |
| Model inference | 153.11 ms |
| Post-processing | 7.35 ms |
| Total detector processing | 176.72 ms |

These measurements exclude OCR processing and
application overhead.

They are preliminary smoke-test observations,
not a comprehensive performance benchmark.

## Privacy and Responsible Use

National identity documents contain sensitive personal
information.

The current application processes uploaded images
in memory without explicitly writing uploaded
documents to temporary image files.

Use synthetic or appropriately authorized documents
for testing and demonstrations.

The application is intended for controlled local
evaluation. Public deployment would require additional
privacy, security, access-control, and data-governance
measures.

## Current Scope and Limitations

- Egyptian national ID structural parsing is implemented.
- Full Kuwaiti ID support has not been validated.
- OCR confidence is not equivalent to recognition accuracy.
- Representative field-level accuracy benchmarks
  are not currently available.
- The system does not authenticate identity documents.
- The current implementation is a research and
  engineering demonstration, not a certified
  identity verification solution.

## License

See the repository LICENSE file.

Third-party frameworks, pretrained components,
model checkpoints, and training data may have
separate licensing and usage requirements.

## Author

**Mirna Nageh**

AI Software Engineer — Applied AI & Intelligent Systems

- [Professional Portfolio](https://mirna-2nageh.github.io/MY_Portofolio/)
- [GitHub](https://github.com/Mirna-2Nageh)
- [LinkedIn](https://www.linkedin.com/in/mirna-nageh-botros/)
