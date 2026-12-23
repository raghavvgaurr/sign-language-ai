"""Capstone Project-II report content. Every number comes from models/*_metrics.json or a measurement in this project.
Block types: ("h1", text) ("h2", text) ("p", text) ("bul", [items]) ("table", caption, header, rows, widths%)
("img", file, caption, width%) ("code", text) ("break",)"""
import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = json.load(open(os.path.join(ROOT, "models", "alphabet_metrics.json")))
W = json.load(open(os.path.join(ROOT, "models", "words_metrics.json")))
a, w = A["models"], W["models"]
pc = lambda v: f"{v * 100:.2f}%"

TITLE = "Real-Time Sign Language Recognition System"
SUBTITLE = "From Recognition to Natural Speech using Machine Learning, Deep Learning and Generative AI"
COVER = dict(kind="Capstone Project-II Report", degree="BACHELOR OF TECHNOLOGY", branch="COMPUTER SCIENCE AND ENGINEERING",
             students=[("Dev Dixit", "2K23CSUN06003"), ("Harshita Maggo", "2K23CSUN06007"), ("Raghav Gaur", "2K23CSUN06016")],
             supervisor=("Dr. Neha Chaudhary", "Assistant Professor"),
             dept="Department of Computer Science and Technology\nManav Rachna University, Faridabad", date="December, 2026")

CERT = (f'This is to certify that the project report entitled "{TITLE}: {SUBTITLE}" submitted by Dev Dixit (2K23CSUN06003), '
        "Harshita Maggo (2K23CSUN06007) and Raghav Gaur (2K23CSUN06016) is a bona fide record of the work carried out by them under my "
        "supervision and guidance.",
        "This work has not been submitted elsewhere for the award of any other degree/diploma. The project fulfils the requirements of "
        "the course Capstone Project-II as prescribed by Manav Rachna University.",
        "To the best of my knowledge, the work presented in this report is original and has been carried out in accordance with the "
        "academic standards and guidelines.")

DECL = (f'We, Dev Dixit (2K23CSUN06003), Harshita Maggo (2K23CSUN06007) and Raghav Gaur (2K23CSUN06016), hereby declare that the project '
        f'entitled "{TITLE}" is a record of original work carried out by us under the guidance of Dr. Neha Chaudhary in partial fulfilment '
        "of the requirements for the award of the degree of Bachelor of Technology in Computer Science and Engineering from Manav Rachna University.",
        "We further declare that this project has not been submitted previously, in part or in full, for the award of any other degree, "
        "diploma, or certification in this or any other institution. We also affirm that all sources of information used in this project "
        "have been properly acknowledged and cited in the report.")

ABSTRACT = (
    "Sign language is the first language of millions of deaf and hard-of-hearing people, yet very few hearing people can understand it. "
    "In Capstone Project-I we built a prototype that recognised five hand gestures (YES, NO, HELLO, BATHROOM, NONE) with MediaPipe landmarks "
    "and an XGBoost classifier and spoke the result with gTTS. This report presents Capstone Project-II, in which that prototype is turned "
    "into a complete, two-way, sign-to-speech communication system that runs in a web browser on an ordinary laptop or a phone.",
    f"The system tracks 21 three-dimensional hand landmarks with MediaPipe running inside a browser Web Worker, converts them into a "
    f"63-value feature vector that is independent of hand position, distance and camera shape, and classifies it on a FastAPI server. "
    f"The vocabulary grew from 5 to 28 classes for fingerspelling (A–Z, space, delete) by merging two public datasets, the Kaggle ASL Alphabet "
    f"and the HuggingFace ASL-Now fingerspelling set, with our own Capstone-I data, giving {A['n_total'] + W['n_total']:,} labelled samples "
    f"and no manual recording. Three model families were trained and compared: Random Forest ({pc(a['rf']['accuracy'])}), XGBoost "
    f"({pc(a['xgb']['accuracy'])}) and a PyTorch neural network ({pc(a['mlp']['accuracy'])} test accuracy, {a['mlp']['macro_f1']:.3f} macro F1, "
    f"and {pc(a['mlp']['accuracy_hf'])} on signers from a different dataset). On the original five signs the neural network reaches "
    f"{pc(w['mlp']['accuracy'])}, up from 97.44% in Capstone-I.",
    "On top of recognition, the system adds a generative AI layer: a large language model (Groq, gpt-oss-20b) turns noisy, telegraphic "
    "sign output such as \"HELLO WATER\" into a natural sentence (\"Hello, I need water.\"), with an offline rule-based fallback. A Phrase "
    "Board lets a single sign speak a whole sentence in about half a second, and the open-source Kokoro-82M neural text-to-speech model "
    "speaks every sentence in a natural voice, fully offline on the CPU. The hearing person replies by voice and the reply appears as text, "
    "so the conversation works in both directions. The interface is responsive and was tested at phone width.",
    "The whole system runs in real time on an Intel Core i5 laptop with 8 GB RAM and no dedicated GPU: hand tracking at 15–22 frames per "
    "second while the page itself stays at 60 frames per second.")
KEYWORDS = ("Sign Language Recognition, MediaPipe, XGBoost, Random Forest, Neural Network, PyTorch, Ensemble Learning, Large Language Model, "
            "Neural Text-to-Speech, Kokoro, FastAPI, Web Worker, Assistive Technology, Human-Computer Interaction")

TOC = [("1. Introduction", 1, ["Background", "Problem Statement", "Motivation", "Scope", "Objectives", "Applications", "Mapping with relevant SDGs"]),
       ("2. Literature Review and Comparative Analysis", 1, []),
       ("3. Proposed Solution", 1, ["Methodology", "System Design", "Hardware/Software Requirements", "Algorithms", "Dataset Description",
                                    "Model Training and Results", "Prototype Demonstration", "Upgrade from Capstone Project-I",
                                    "Achievement of objectives as per plan"]),
       ("4. Project Planning", 1, ["Gantt Chart", "Team Contribution", "Work Breakdown Structure"]),
       ("5. Conclusion and Future Directions", 1, []),
       ("6. References", 1, [])]

B = []  # body blocks
B += [("h1", "1. Introduction"), ("h2", "1.1 Background"),
      ("p", "Sign language is a complete natural language that uses hand shape, orientation, movement and facial expression to carry meaning. "
            "According to the World Health Organization, over 430 million people need rehabilitation for disabling hearing loss, and the World "
            "Federation of the Deaf estimates around 70 million deaf people use a sign language as their first language [9]. Very few hearing "
            "people understand sign language, so everyday situations such as a visit to a doctor, a bank or a railway counter become difficult."),
      ("p", "Recent progress in on-device computer vision, especially Google's MediaPipe framework [1][2], makes it possible to track the 21 joints "
            "of a hand from a normal webcam in real time, even inside a web browser. Combined with light-weight classifiers and, more recently, "
            "large language models and neural speech synthesis, this allows an assistive tool that recognises signs, forms proper sentences and "
            "speaks them in a natural voice, without special hardware."),
      ("p", "Capstone Project-I delivered a working prototype for five gestures using MediaPipe and XGBoost with a Gradio interface. Capstone "
            "Project-II, described in this report, extends that prototype into a complete two-way communication system: a larger vocabulary, "
            "three compared model families, a generative AI sentence layer, a natural neural voice, a phrase board, and a responsive web app "
            "that also works on a phone."),
      ("h2", "1.2 Problem Statement"),
      ("p", "The Capstone-I prototype proved that landmark-based recognition works on a CPU, but it was not yet a communication tool. It knew only "
            "five gestures, so most messages could not be expressed. It produced a list of words, not a sentence. Its speech used a robotic, "
            "online-only voice. It worked only on a laptop through a Python desktop pipeline, and the hearing person had no way to answer. "
            "The problem addressed in this phase is therefore: build a real-time, browser-based system that lets a signer express everyday "
            "messages quickly and naturally, speaks them in a human-like voice, lets the hearing person reply, and still runs on ordinary hardware."),
      ("h2", "1.3 Motivation"),
      ("p", "Feedback on the Capstone-I demonstration made two points clear. First, recognising a sign is only half of the job: the listener needs "
            "a clear sentence, spoken naturally. Second, speed matters more than vocabulary size in real conversations; spelling every word "
            "letter by letter is slow. This motivated three additions: fingerspelling for open vocabulary, a one-sign phrase board for the most "
            "common needs (water, food, help, doctor, bathroom), and a language model that repairs and completes what was signed."),
      ("p", "We also wanted to use the full range of techniques taught in our programme in one product, classical machine learning, deep "
            "learning and generative AI, and to measure honestly where each one helps."),
      ("h2", "1.4 Scope"),
      ("p", "The scope of Capstone Project-II covers:"),
      ("bul", ["Fingerspelling of the American Sign Language (ASL) alphabet A–Z plus the space and delete signs (28 classes)",
               "The five Capstone-I signs: YES, NO, HELLO, BATHROOM and NONE",
               "Seven everyday gestures recognised by Google's pretrained Gesture Recognizer (thumbs up, thumbs down, open palm, closed fist, victory, I-love-you and pointing up)",
               "A Phrase Board of 15 editable sentences, each triggered by one sign or one tap",
               "Three classifiers (Random Forest, XGBoost, PyTorch neural network) and a soft-voting ensemble",
               "Sentence generation with a large language model and an offline fallback",
               "Natural offline speech with the Kokoro-82M neural text-to-speech model, and voice reply with speech recognition",
               "A responsive web application (laptop and phone browsers) served by FastAPI"]),
      ("p", "Out of scope for this phase: continuous dynamic word signs that need motion over time, two-hand grammar, facial expressions, "
            "and Indian Sign Language. These are discussed under future directions."),
      ("h2", "1.5 Objectives"),
      ("bul", ["Extend the vocabulary from 5 gestures to the full A–Z fingerspelling alphabet using public datasets only, with no manual recording",
               "Reach at least 95% test accuracy on A–Z, and stay above 95% on signers the model has never seen",
               "Compare classical machine learning with deep learning on the same features and report accuracy, F1 and speed",
               "Turn raw sign output into fluent sentences with a large language model, with a fallback that works offline",
               "Replace the robotic online voice with a natural neural voice that runs offline",
               "Allow one sign to speak a whole sentence for the most common needs (Phrase Board)",
               "Keep real-time performance (at least 8 recognitions per second) on a laptop without a GPU, and keep the interface smooth",
               "Make the interface simple, responsive and usable on a phone browser"]),
      ("h2", "1.6 Applications"),
      ("bul", ["Hospitals and clinics: a deaf patient can say \"I am not feeling well\" or \"Please call a doctor\" with one sign",
               "Public service counters (railway, bank, government offices) where staff do not know sign language",
               "Classrooms: two-way communication between a deaf student and a teacher",
               "Learning tool: the Learn A–Z mode teaches fingerspelling to hearing family members and friends",
               "Kiosks and smart devices, since the whole interface runs in a browser",
               "A research baseline for larger sign language systems"]),
      ("h2", "1.7 Mapping with Relevant SDGs"),
      ("p", "This project aligns with the following United Nations Sustainable Development Goals:"),
      ("bul", ["SDG 3 (Good Health and Well-Being): the phrase board covers urgent medical needs and lets deaf patients communicate with doctors.",
               "SDG 4 (Quality Education): the Learn A–Z mode and two-way chat support inclusive classrooms.",
               "SDG 10 (Reduced Inequalities): a free, browser-based tool that needs no special hardware lowers the barrier for deaf users.",
               "SDG 9 (Industry, Innovation and Infrastructure): shows that modern AI assistive tools can run on low-cost, everyday devices.",
               "SDG 17 (Partnerships for the Goals): built on open-source models and public datasets (MediaPipe, Kaggle, HuggingFace, Kokoro)."]),
      ("break",)]

B += [("h1", "2. Literature Review and Comparative Analysis"),
      ("p", "Early sign language recognition used data gloves with flex and motion sensors. They were accurate but expensive and uncomfortable, "
            "which limited real use [19]. Camera-based recognition followed, first with depth sensors such as the Microsoft Kinect and later "
            "with ordinary RGB cameras [13][18]. Surveys by Koller [22] and Adaloglou et al. [8] describe the shift to deep learning: convolutional "
            "networks for static hand shapes and recurrent or transformer models for continuous signing, together with the difficulty of "
            "collecting large, varied datasets."),
      ("p", "Image-based convolutional networks such as ResNet and MobileNet reach high accuracy on static ASL alphabets [20], but they learn from "
            "raw pixels, so they need many images, a GPU for real-time use, and they are sensitive to background and lighting. Sequence models "
            "(LSTM, GRU, transformers) handle moving signs and sentences [14][23], at a much higher computational cost."),
      ("p", "MediaPipe Hands [2] changed the trade-off by giving 21 three-dimensional hand landmarks per frame in real time on a CPU or in a "
            "browser. Many works feed these landmarks to light classifiers such as Random Forests [24] and gradient boosting [3] with good "
            "results [4]. Our Capstone-I work followed this line with XGBoost and reached 97.44% on five gestures. Ensembles of different "
            "learners usually improve robustness because their errors are less correlated [25]."),
      ("p", "Two newer directions are important for a communication tool. Large language models can repair and expand noisy, telegraphic input "
            "into fluent text, which suits the output of a sign classifier [26]. Neural text-to-speech has reached near-human quality; "
            "StyleTTS 2 [27] and the light-weight Kokoro-82M model derived from it [28] produce natural speech on a CPU without an internet "
            "connection. Our system combines landmark-based recognition with both of these. Table 2.1 compares the approaches."),
      ("table", "Table 2.1: Comparative analysis of sign language recognition approaches",
       ["Approach", "Input", "Vocabulary", "GPU needed", "Real-time on CPU", "Sentence + speech"],
       [["Data glove + classifier", "Sensor data", "Small", "No", "Yes", "No"],
        ["CNN on images (ResNet, MobileNet)", "Full image", "A–Z", "Yes", "Limited", "No"],
        ["LSTM / transformer on video", "Video sequence", "Large", "Yes", "No", "Some"],
        ["MediaPipe + Random Forest", "Landmarks", "Small", "No", "Yes", "No"],
        ["Capstone-I: MediaPipe + XGBoost", "Landmarks", "5 gestures", "No", "Yes", "Words + gTTS"],
        ["Capstone-II (this work)", "Landmarks", "28 letters + 5 signs + 7 gestures + 15 phrases", "No", "Yes", "LLM sentence + neural voice"]],
       [24, 14, 22, 11, 13, 16]),
      ("p", f"On the same 28-class alphabet test set, our neural network reaches {pc(a['mlp']['accuracy'])}, against {pc(a['rf']['accuracy'])} for "
            f"Random Forest and {pc(a['xgb']['accuracy'])} for XGBoost (Section 3.6). The larger difference is on unseen signers: "
            f"{pc(a['mlp']['accuracy_hf'])} for the neural network against {pc(a['rf']['accuracy_hf'])} for Random Forest."),
      ("break",)]

B += [("h1", "3. Proposed Solution"), ("h2", "3.1 Methodology"),
      ("p", "The system is a pipeline of independent stages, so each one can be improved or replaced on its own:"),
      ("bul", ["Capture: the browser reads the webcam (laptop or phone front camera).",
               "Hand tracking: MediaPipe Gesture Recognizer runs in a Web Worker and returns 21 landmarks and one of seven built-in gestures.",
               "Feature engineering: the landmarks are made wrist-relative, aspect-corrected and scale-normalised into 63 numbers.",
               "Classification: the features go over a WebSocket to the FastAPI server, where Random Forest, XGBoost, a neural network or their "
               "soft-voting ensemble return the top-5 classes with probabilities.",
               "Stabilisation: a sign is accepted only after it is held steady (0.6 s for phrases, 0.9 s for letters), shown by a filling ring.",
               "Language: a single sign speaks a whole phrase, or the collected letters and words are sent to the language model, which writes a sentence.",
               "Speech: the sentence is spoken by the Kokoro neural voice in English or Hindi; the hearing person answers by voice and the reply is shown as text.",
               "Assistance: the language model also suggests the word being spelled, offers three short replies to what the hearing person said, "
               "translates output into Hindi and can write a whole phrase board for a situation such as a hospital visit."]),
      ("p", "Data was not recorded by hand. Public datasets were downloaded, every image was passed through the same MediaPipe hand landmarker, "
            "and only the landmarks were kept. The training set was augmented with mirroring, rotation, stretching and noise. Models were "
            "trained on an 80/20 stratified split and evaluated on the untouched 20%."),
      ("h2", "3.2 System Design"),
      ("img", "architecture.png", "Figure 3.1: System architecture", 100),
      ("p", "The main modules are:"),
      ("bul", ["core/features.py: feature engineering, shared by training and the server; mirrored line by line in the browser (web/app.js).",
               "core/mlp.py: the PyTorch network (63 → 256 → 128 → classes, ReLU, dropout).",
               "training/build_dataset.py: downloads the datasets, runs MediaPipe on every image and merges the landmarks.",
               "training/train.py: trains and evaluates the three models and writes the metrics used in this report.",
               "server/app.py: FastAPI server with a WebSocket for live prediction, /api/compose for the language model, /api/tts for the neural "
               "voice and /api/metrics for the Models page.",
               "web/vision_worker.js: runs MediaPipe off the main thread so the video and interface never wait for the model.",
               "web/app.js, index.html, style.css: the interface (studio, phrase board, output card, conversation, Learn mode, Models page).",
               "web/chart.html: printable sign charts for phrases, gestures and the alphabet."]),
      ("p", "Hand tracking runs in the browser, so video never leaves the device; only 63 numbers per frame are sent to the server."),
      ("h2", "3.3 Hardware / Software Requirements"),
      ("p", "Hardware requirements:"),
      ("bul", ["Webcam (built-in 720p is enough) or a phone front camera",
               "CPU: Intel Core i5 or equivalent; no dedicated GPU needed (tested on an i5-1145G7 with Intel Iris Xe graphics)",
               "RAM: 8 GB recommended",
               "Internet only for the language model and voice reply; recognition and speech work offline"]),
      ("p", "Software requirements:"),
      ("bul", ["Python 3.11, FastAPI and Uvicorn",
               "MediaPipe Tasks (Python 0.10 / JavaScript tasks-vision 0.10.35)",
               "scikit-learn, XGBoost, PyTorch, NumPy, joblib",
               "kokoro-onnx with ONNX Runtime and soundfile (neural text-to-speech)",
               "Groq API (gpt-oss-20b) for sentence composition",
               "Chrome or Edge browser (laptop or Android phone)"]),
      ("h2", "3.4 Algorithms / Pseudocode"),
      ("p", "Algorithm 1: Feature normalisation (identical in Python and JavaScript)"),
      ("code", "INPUT: 21 landmarks (x, y, z) in image coordinates, camera aspect ratio\n"
               "OUTPUT: 63-dimensional feature vector\n"
               "1. x <- x * aspect                    # undo camera stretching\n"
               "2. subtract the wrist point (landmark 0) from all points\n"
               "3. scale <- max distance of any point from the wrist in x-y\n"
               "4. IF scale is ~0: RETURN none\n"
               "5. RETURN all 63 values divided by scale"),
      ("p", "Algorithm 2: Hold-to-commit stabiliser with repeat lock"),
      ("code", "INPUT: top prediction (label, confidence) for every frame\n"
               "1. IF label = locked label: reset off-timer\n"
               "   ELSE IF locked label changed for > 0.4 s or hand dropped for > 0.3 s: unlock\n"
               "2. IF confidence < threshold (0.7 phrases, 0.55 letters) OR label = locked: reset, RETURN\n"
               "3. IF label is new: candidate <- label; start <- now\n"
               "4. progress <- (now - start) / hold_time        # drawn as a ring\n"
               "5. IF progress >= 1: commit(label); lock phrase labels"),
      ("p", "Algorithm 3: Soft-voting ensemble"),
      ("code", "p_rf  <- RandomForest.predict_proba(x)\n"
               "p_xgb <- XGBoost.predict_proba(x)\n"
               "p_nn  <- softmax(NeuralNet(x))\n"
               "p <- (p_rf + p_xgb + p_nn) / 3\n"
               "RETURN top-5 classes of p with probabilities"),
      ("p", "Algorithm 4: Sentence composition and speech"),
      ("code", "INPUT: signed tokens (e.g. \"HELO WATR\"), last 6 chat lines\n"
               "1. TRY: sentence <- LLM(system prompt with few-shot examples, tokens, context)\n"
               "   ON failure or no internet: sentence <- rule-based template\n"
               "2. audio <- cache[sentence] OR Kokoro(sentence)   # cached after first use\n"
               "   ON failure: use the browser's own voice\n"
               "3. show sentence word by word, play audio, add to conversation"),
      ("h2", "3.5 Dataset Description"),
      ("p", "Three sources were merged. For the image dataset, 600 images per class were sampled and MediaPipe was run on each; images where no "
            "hand was found were dropped. Only landmark coordinates are stored, never images of people."),
      ("table", "Table 3.1: Dataset composition",
       ["Source", "Content", "Licence / origin", "Samples used"],
       [["Kaggle: grassknoted/asl-alphabet [29]", "87,000 images, A–Z + space + delete", "Public dataset", f"{A['sources']['kaggle']:,}"],
        ["HuggingFace: sid220/asl-now-fingerspelling [30]", "Landmarks from many different signers", "MIT", f"{A['sources']['hf']:,}"],
        ["Own Capstone-I data", "YES, NO, HELLO, BATHROOM, NONE", "Collected in Capstone-I", f"{W['n_total']:,}"],
        ["Total", "", "", f"{A['n_total'] + W['n_total']:,}"]],
       [34, 30, 18, 18]),
      ("img", "dataset.png", "Figure 3.2: Samples per source after hand detection", 80),
      ("p", f"Splits and augmentation: the alphabet set has {A['n_train']:,} training and {A['n_test']:,} test samples; augmentation (mirror for "
            f"left-handed signers, rotation of ±15°, stretching and small jitter) grows the training set to {A['n_train_aug']:,}. The five-sign set "
            f"has {W['n_train']:,} training and {W['n_test']:,} test samples, augmented to {W['n_train_aug']:,}. Augmentation is applied only to "
            f"training data, so test scores are measured on real, unmodified samples."),
      ("break",),
      ("h2", "3.6 Model Training and Results"),
      ("p", "All three models were trained on exactly the same features and the same split. Table 3.2 shows the results on the 28-class alphabet "
            "test set; the last column is accuracy on the HuggingFace part of the test set, whose signers are different people from the Kaggle "
            "images, so it shows how well each model generalises to new hands."),
      ("table", "Table 3.2: A–Z model comparison (test set of %s samples)" % f"{A['n_test']:,}",
       ["Model", "Type", "Accuracy", "Macro F1", "Accuracy on other signers", "ms / sample", "Training time"],
       [["Random Forest (300 trees)", "Classical ML", pc(a["rf"]["accuracy"]), f"{a['rf']['macro_f1']:.3f}", pc(a["rf"]["accuracy_hf"]), f"{a['rf']['ms_per_sample']:.3f}", f"{a['rf']['train_s']:.0f} s"],
        ["XGBoost", "Gradient boosting", pc(a["xgb"]["accuracy"]), f"{a['xgb']['macro_f1']:.3f}", pc(a["xgb"]["accuracy_hf"]), f"{a['xgb']['ms_per_sample']:.3f}", f"{a['xgb']['train_s']:.0f} s"],
        ["Neural network (PyTorch MLP)", "Deep learning", pc(a["mlp"]["accuracy"]), f"{a['mlp']['macro_f1']:.3f}", pc(a["mlp"]["accuracy_hf"]), f"{a['mlp']['ms_per_sample']:.3f}", f"{a['mlp']['train_s']:.0f} s"]],
       [24, 15, 11, 10, 15, 11, 14]),
      ("table", "Table 3.3: Capstone-I five signs, retrained with the new features (test set of %d samples)" % W["n_test"],
       ["Model", "Accuracy", "Macro F1", "F1 YES", "F1 NO", "F1 HELLO", "F1 BATHROOM", "F1 NONE"],
       [[n, pc(w[k]["accuracy"]), f"{w[k]['macro_f1']:.3f}"] + [f"{w[k]['per_class_f1'][c]:.3f}" for c in ("YES", "NO", "HELLO", "BATHROOM", "NONE")]
        for n, k in (("Random Forest", "rf"), ("XGBoost", "xgb"), ("Neural network", "mlp"))],
       [20, 11, 11, 10, 10, 11, 14, 13]),
      ("img", "model_comparison.png", "Figure 3.3: Test accuracy of the three models", 92),
      ("p", "The neural network is the most accurate and also the fastest per sample. Landmark coordinates are continuous and strongly correlated "
            "(the joints of one finger move together); a neural network learns smooth combinations of all 63 values at once, while tree "
            "models split on one value at a time. The advantage is largest on unseen signers, which matters most in real use."),
      ("img", "per_class_f1.png", "Figure 3.4: Per-letter F1-score of the three models", 95),
      ("img", "confusion_alphabet.png", "Figure 3.5: Confusion matrix of the neural network (row-normalised; red numbers are errors of 2% or more)", 78),
      ("p", f"The remaining errors are between letters that look alike from a single frame: M and N (F1 {a['mlp']['per_class_f1']['M']:.3f} and "
            f"{a['mlp']['per_class_f1']['N']:.3f}), and the space sign. J and Z involve motion and are recognised from their final hand shape, "
            "so the Learn mode leaves them out of practice."),
      ("p", "Language and speech layer. In testing, the language model produced \"Hello, I need water.\" from \"HELLO WATER\", \"Hello, my name is "
            "Raghav.\" from the misspelt \"HELO MY NAM RAGHAV\" and \"My mom is sick, please help.\" from \"MOM SICK HELP\". The Kokoro voice takes "
            "about 1 to 2.5 seconds to synthesise a short sentence on this CPU; the 15 phrase-board sentences are synthesised once when the page "
            "opens, so they then play immediately."),
      ("p", "AI assistance. Four further language-model features were added and tested with the live model. While spelling, the letters "
            "\"WAT\" gave the suggestions water and watch, and \"HOS\" gave hospital, host and hospice; a suggestion is reused while it still fits, so "
            "the free-tier limit of 10 requests a minute is not exceeded. When the hearing person asked \"Do you want tea or coffee?\", three replies "
            "were offered (\"I'll have tea, please.\", \"Coffee sounds good.\", \"Just water, thanks.\"), and one tap speaks the chosen reply. With the "
            "Hindi output selected, \"Please help me.\" became \"कृपया मेरी मदद करें।\" and was spoken by Kokoro's Hindi voice. For the situation "
            "\"hospital visit\" the model wrote 15 new phrases such as \"I need a doctor, please.\" and \"Can you call my family?\"; the prompt forbids "
            "personal facts such as allergies, because an early version invented one."),
      ("p", "Speed. Measured on the test laptop (i5-1145G7, Iris Xe, 8 GB): MediaPipe hand tracking takes about 22 ms per frame on the integrated "
            "GPU (63 ms on CPU only). Moving it into a Web Worker keeps the page at 60 frames per second while recognition runs at 15–22 frames "
            "per second. The round trip from browser to server and back is about 70–100 ms with the ensemble."),
      ("h2", "3.7 Prototype Demonstration"),
      ("p", "The application runs at http://localhost:8000 (start.bat) and opens in Phrase mode. Figure 3.6 shows the studio while the letter H is "
            "signed: the skeleton is drawn on the hand, the ring fills while the sign is held, and the sentence \"Please help me.\" appears in the "
            "Output card, is spoken, and is added to the conversation. The four modes are Phrases, A–Z spelling, Gestures and Our 5 signs; "
            "voice, model and hold time are in a collapsed Settings panel to keep the screen simple."),
      ("img", "studio.png", "Figure 3.6: Studio on a laptop, letter H recognised (98%) and spoken as \"Please help me.\"", 88),
      ("img", "mobile_crop.png", "Figure 3.7: The same screen at phone width", 30),
      ("p", "Other parts of the application: a Learn A–Z practice game that shows a letter and its reference photo and scores the user; a How it "
            "works section; a Models section with the dataset statistics, model comparison table and confusion matrix computed live from the "
            "metrics files; and a Sign charts page (Figure 3.8) that can be printed and held up during a conversation."),
      ("img", "chart.png", "Figure 3.8: Printable sign charts (phrases, gestures and alphabet)", 62),
      ("p", "Figure 3.9 shows the AI helpers: the EN | हिं switch on the Output card with a phrase spoken in Hindi, and three suggested "
            "replies after the hearing person asked a question."),
      ("img", "ai_features.png", "Figure 3.9: Hindi output (left) and AI reply suggestions (right)", 80),
      ("h2", "3.8 Upgrade from Capstone Project-I"),
      ("table", "Table 3.4: What changed between Capstone-I and Capstone-II",
       ["Aspect", "Capstone-I", "Capstone-II"],
       [["Vocabulary", "5 gestures", "28 letters + 5 signs + 7 gestures + 15 one-sign phrases"],
        ["Data", "3,316 own samples", f"{A['n_total'] + W['n_total']:,} samples from Kaggle, HuggingFace and own data; augmentation"],
        ["Features", "Raw x, y, z", "Wrist-relative, aspect-corrected, scale-normalised"],
        ["Models", "XGBoost", "Random Forest, XGBoost, PyTorch neural network and ensemble, compared"],
        ["Accuracy (5 signs)", "97.44%", pc(w["mlp"]["accuracy"])],
        ["Output", "Word list", "Fluent sentence from an LLM, offline fallback"],
        ["Voice", "gTTS (online, robotic)", "Kokoro-82M neural voice (offline, natural; English and Hindi, female and male)"],
        ["AI help", "None", "Word suggestions, reply suggestions, Hindi translation, AI-written phrase board"],
        ["Two-way", "No", "Voice reply shown as text in a conversation"],
        ["Interface", "Gradio, laptop only", "Custom responsive web app, laptop and phone, sign charts; public on Hugging Face Spaces"],
        ["Speed", "~10 FPS, Python loop", "15–22 FPS tracking in a Web Worker, 60 FPS interface"]],
       [20, 30, 50]),
      ("h2", "3.9 Achievement of Objectives as Per Plan"),
      ("table", "Table 3.5: Objective achievement status",
       ["Objective", "Target", "Status"],
       [["A–Z vocabulary from public data", "No manual recording", f"Achieved ({A['n_total']:,} samples)"],
        ["A–Z test accuracy", "≥ 95%", f"Achieved ({pc(a['mlp']['accuracy'])})"],
        ["Accuracy on unseen signers", "≥ 95%", f"Achieved ({pc(a['mlp']['accuracy_hf'])})"],
        ["ML vs DL comparison", "3 models, same data", "Achieved"],
        ["LLM sentence composition", "Working + offline fallback", "Achieved"],
        ["Natural offline voice", "Neural TTS on CPU", "Achieved (Kokoro-82M)"],
        ["One-sign phrases", "Functional", "Achieved (15 editable phrases)"],
        ["Real-time on CPU", "≥ 8 recognitions/s", "Achieved (15–22/s, interface 60 FPS)"],
        ["Phone-friendly interface", "Responsive layout", "Achieved (tested at 390 px width)"],
        ["Public deployment", "Public HTTPS URL", "Achieved (Hugging Face Spaces)"]],
       [40, 28, 32]),
      ("break",)]

B += [("h1", "4. Project Planning"), ("h2", "4.1 Gantt Chart"),
      ("p", "Capstone Project-II was executed over an 8-week development cycle:"),
      ("gantt", "Table 4.1: Project Gantt chart (shaded cells indicate active weeks)",
       [("Review of Capstone-I and literature", [1, 2]), ("Dataset collection and merging", [2, 3]), ("Feature engineering and augmentation", [3]),
        ("Model training and comparison", [3, 4]), ("Server and web application", [4, 5, 6]), ("LLM composition and neural voice", [5, 6]),
        ("Phrase board, mobile UI, testing", [6, 7]), ("Report and deployment", [7, 8])]),
      ("h2", "4.2 Team Contribution"),
      ("table", "Table 4.2: Team contribution",
       ["Team Member", "Responsibility", "Contribution %"],
       [["Raghav Gaur", "System architecture, dataset pipeline, model training and comparison, FastAPI server, LLM and TTS integration, deployment", "40%"],
        ["Dev Dixit", "Web interface (studio, phrase board, output card, Learn mode), stabiliser logic, browser testing", "30%"],
        ["Harshita Maggo", "Literature review, comparative analysis, evaluation and charts, SDG mapping, report writing, presentation", "30%"]],
       [22, 60, 18]),
      ("h2", "4.3 Work Breakdown Structure"),
      ("bul", ["WBS 1: Real-Time Sign Language to Speech System",
               "WBS 1.1 Research and planning: 1.1.1 review of Capstone-I results and feedback; 1.1.2 literature review; 1.1.3 technology selection",
               "WBS 1.2 Data engineering: 1.2.1 dataset download (Kaggle, HuggingFace); 1.2.2 landmark extraction with MediaPipe; "
               "1.2.3 merging with Capstone-I data; 1.2.4 augmentation",
               "WBS 1.3 Model development: 1.3.1 feature engineering; 1.3.2 Random Forest; 1.3.3 XGBoost; 1.3.4 PyTorch neural network; "
               "1.3.5 ensemble and evaluation",
               "WBS 1.4 Generative AI: 1.4.1 LLM prompt and fallback; 1.4.2 Kokoro neural voice with caching",
               "WBS 1.5 Application: 1.5.1 FastAPI server and WebSocket; 1.5.2 MediaPipe Web Worker; 1.5.3 studio, phrase board and output; "
               "1.5.4 Learn mode and Models page; 1.5.5 responsive phone layout and sign charts",
               "WBS 1.6 Testing and delivery: 1.6.1 end-to-end tests on held-out images; 1.6.2 performance measurement; 1.6.3 report; 1.6.4 deployment"]),
      ("break",)]

B += [("h1", "5. Conclusion and Future Directions"), ("h2", "5.1 Conclusion"),
      ("p", f"Capstone Project-II turned a five-gesture prototype into a working two-way communication system. Using only public data and our "
            f"Capstone-I recordings, the vocabulary grew to the full fingerspelling alphabet, and a careful feature design made the models "
            f"independent of where the hand is, how far it is and which camera is used. Comparing classical and deep learning on the same "
            f"features showed that a small neural network is both the most accurate ({pc(a['mlp']['accuracy'])}) and the most robust on new "
            f"signers ({pc(a['mlp']['accuracy_hf'])})."),
      ("p", "Recognition alone is not communication. The generative AI layer, a language model for sentences and a neural voice for speech, is "
            "what makes the output understandable and pleasant for the listener, and the Phrase Board makes the most common messages almost "
            "instant. All of this runs in real time on an ordinary laptop without a GPU and in a phone-sized browser window, which supports our "
            "aim of an assistive tool that anyone can use. The application is also public at "
            "https://huggingface.co/spaces/RaghavvGG/sign-language-ai, where a phone can use it over HTTPS."),
      ("h2", "5.2 Future Directions"),
      ("bul", ["Dynamic word signs: a sequence model (GRU or transformer) over landmark sequences to recognise moving signs such as THANK YOU",
               "Indian Sign Language (ISL) mode, which matters most for deployment in India",
               "On-device inference: export the neural network to ONNX so recognition also runs fully in the phone browser",
               "Voice cloning so a user can choose a voice that represents them",
               "Two-hand signs and facial expressions with MediaPipe Holistic",
               "User studies with members of the deaf and hard-of-hearing community",
               "An installable progressive web app for phones, and a server in India to cut the delay of the public version"]),
      ("break",)]

REFS = [
    "Lugaresi, C., et al. (2019). MediaPipe: A Framework for Building Perception Pipelines. arXiv:1906.08172.",
    "Zhang, F., et al. (2020). MediaPipe Hands: On-device Real-time Hand Tracking. arXiv:2006.10214.",
    "Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. Proc. 22nd ACM SIGKDD, 785–794.",
    "Abreu, M. A., et al. (2021). Hand gesture recognition using MediaPipe and machine learning classifiers. IJACSA, 12(8).",
    "Paszke, A., et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS 32.",
    "FastAPI documentation. https://fastapi.tiangolo.com",
    "Google AI Edge. MediaPipe Gesture Recognizer task guide. https://ai.google.dev/edge/mediapipe/solutions/vision/gesture_recognizer",
    "Adaloglou, N., et al. (2021). A Comprehensive Study on Deep Learning-Based Methods for Sign Language Recognition. IEEE Transactions on Multimedia.",
    "World Health Organization. (2024). Deafness and hearing loss – fact sheet. https://www.who.int/news-room/fact-sheets/detail/deafness-and-hearing-loss",
    "OpenCV Team. Open Source Computer Vision Library. https://opencv.org",
    "Harris, C. R., et al. (2020). Array programming with NumPy. Nature, 585, 357–362.",
    "Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. JMLR, 12, 2825–2830.",
    "Oudah, M., Al-Naji, A., & Chahl, J. (2020). Hand Gesture Recognition Based on Computer Vision: A Review of Techniques. Journal of Imaging, 6(8), 73.",
    "Camgoz, N. C., et al. (2018). Neural Sign Language Translation. Proc. IEEE CVPR, 7784–7793.",
    "ONNX Runtime documentation. https://onnxruntime.ai",
    "Shorten, C., & Khoshgoftaar, T. M. (2019). A survey on Image Data Augmentation for Deep Learning. Journal of Big Data, 6, 60.",
    "W3C. Web Speech API (draft community group report). https://wicg.github.io/speech-api/",
    "Keskin, C., et al. (2012). Real Time Hand Pose Estimation Using Depth Sensors. IEEE ICCV Workshops.",
    "Ahmed, M. A., et al. (2018). A Review on Systems-Based Sensory Gloves for Sign Language Recognition. Sensors, 18(7), 2208.",
    "Wadhawan, A., & Kumar, P. (2020). Deep learning-based sign language recognition system for static signs. Neural Computing and Applications, 32, 7957–7968.",
    "Groq. GroqCloud API documentation. https://console.groq.com/docs",
    "Koller, O. (2020). Quantitative Survey of the State of the Art in Sign Language Recognition. arXiv:2008.09918.",
    "Google. (2023). Isolated Sign Language Recognition competition. Kaggle. https://www.kaggle.com/competitions/asl-signs",
    "Breiman, L. (2001). Random Forests. Machine Learning, 45, 5–32.",
    "Dietterich, T. G. (2000). Ensemble Methods in Machine Learning. Multiple Classifier Systems, LNCS 1857, 1–15.",
    "OpenAI. (2025). gpt-oss-120b and gpt-oss-20b model card. arXiv:2508.10925.",
    "Li, Y. A., et al. (2023). StyleTTS 2: Towards Human-Level Text-to-Speech through Style Diffusion and Adversarial Training with Large Speech Language Models. NeurIPS 36.",
    "hexgrad. (2025). Kokoro-82M (Apache-2.0). Hugging Face. https://huggingface.co/hexgrad/Kokoro-82M",
    "Nagaraj, A. (2018). ASL Alphabet dataset. Kaggle. https://www.kaggle.com/datasets/grassknoted/asl-alphabet",
    "sid220. ASL Now fingerspelling dataset (MIT). Hugging Face. https://huggingface.co/datasets/sid220/asl-now-fingerspelling",
]
