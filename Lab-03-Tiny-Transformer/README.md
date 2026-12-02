Lab 03 – Developing a Tiny Transformer Language Model



Category	Details
University	NSBM Green University
Module	PUSL 3205 – Large Language Models and Generative AI
Laboratory	03 – Developing a Tiny Transformer Language Model
Programming Language	Python
Framework	PyTorch
Development Environment	Visual Studio Code – Jupyter Notebook
Dataset	roneneldan/TinyStories
User Interface	Gradio
________________________________________
1. Laboratory Session
In this laboratory session, I developed a small Transformer-based language model capable of learning language patterns through next-character prediction.
The model was developed using PyTorch and trained on a subset of the TinyStories dataset obtained from Hugging Face. TinyStories contains short and relatively simple English stories, making it suitable for experimenting with small language models.
The laboratory covered the fundamental stages of language model development, including dataset exploration, character-level tokenisation, training sequence preparation, Transformer architecture implementation, model training, performance evaluation and text generation.
A Gradio-based chat interface was also developed to allow users to interact with the language model by providing story prompts.
2. Objectives
The main objective of this laboratory was to understand the internal architecture and training process of Transformer-based language models.
The specific objectives were:
•	Load and explore the TinyStories dataset.
•	Perform text preprocessing and character-level tokenisation.
•	Prepare input and target sequences for next-character prediction.
•	Implement a decoder-only Transformer architecture.
•	Understand masked multi-head self-attention.
•	Train the model using cross-entropy loss and the AdamW optimiser.
•	Monitor training and validation losses.
•	Evaluate the model using perplexity.
•	Generate stories using text prompts.
•	Investigate the effects of different model configurations.
•	Save trained model parameters and configuration.
•	Develop an interactive Gradio interface.
3. Tools and Technologies
Tool / Technology	Purpose
Python	Main programming language
Visual Studio Code	Development environment
Jupyter Notebook	Interactive implementation and experimentation
PyTorch	Transformer architecture and model training
Hugging Face Datasets	Loading the TinyStories dataset
NumPy	Numerical calculations
Pandas	Dataset and experiment result management
Matplotlib	Data visualisation and loss curves
TQDM	Training progress monitoring
Gradio	Interactive story generation interface
GitHub	Version control and project documentation
A random seed of 42 was used to improve reproducibility.
4. Tasks and Implementation
4.1 Loading and Exploring the Dataset
The TinyStories dataset was loaded from Hugging Face using the datasets library.
Dataset source: https://huggingface.co/datasets/roneneldan/TinyStories
Streaming was used to avoid downloading the complete dataset, reducing storage and computational requirements.
The initial notebook configuration selected the following subset:
Dataset Split	Number of Stories
Training	1,000
Validation	100
Total	1,100
Several stories were displayed to examine their content, structure and length.
The dataset exploration included:
•	Displaying sample stories.
•	Calculating average story length.
•	Identifying minimum and maximum story lengths.
•	Visualising the distribution of story lengths.
•	Examining common sentence structures and vocabulary.
TinyStories was selected because its simple vocabulary and sentence structures make it suitable for training a small language model.
4.2 Text Preprocessing and Tokenisation
Character-level tokenisation was selected for this implementation because it provides a straightforward approach to understanding language modelling.
Text preprocessing involved:
•	Combining individual stories into continuous text.
•	Normalising quotation marks and punctuation.
•	Removing unsupported or unnecessary special characters in the revised preprocessing pipeline.
•	Creating a character-level vocabulary.
•	Converting characters into integer token IDs.
•	Reserving a special token for unknown characters.
Two dictionaries were created:
Dictionary	Purpose
stoi	Converts characters into integer token IDs
itos	Converts integer token IDs back into characters
For example, the word hello can be represented as a sequence of integer IDs.
The actual token IDs depend on the vocabulary generated from the training dataset.
Character-level tokenisation eliminates the need for a pretrained tokenizer. However, it requires the model to learn spelling, word boundaries and sentence structures from individual characters.
4.3 Preparing Training Data
The model was trained using next-character prediction.
Each input sequence was paired with a target sequence shifted one character forward.
Example:
Position	1	2	3	4
Input	H	e	l	l
Target	e	l	l	o
The model learns to predict the next character using the preceding characters.
Training batches were randomly sampled from the encoded dataset and converted into PyTorch tensors.
This approach allows the model to learn from different text sequences during training without processing the entire dataset at once.
4.4 Transformer Architecture
A decoder-only Transformer architecture was implemented using PyTorch.
The architecture follows the fundamental principles of GPT-style autoregressive language models.
Model architecture:
flowchart TD
    A[Input Character Tokens] --> B[Token Embeddings]
    A --> C[Positional Embeddings]
    B --> D[Combined Embeddings]
    C --> D
    D --> E[Layer Normalisation]
    E --> F[Masked Multi-Head Self-Attention]
    F --> G[Residual Connection]
    D --> G
    G --> H[Layer Normalisation]
    H --> I[Feed-Forward Network]
    I --> J[Residual Connection]
    G --> J
    J --> K[Final Layer Normalisation]
    K --> L[Linear Output Layer]
    L --> M[Next-Character Prediction]
The attention and feed-forward block is repeated according to the configured number of Transformer layers.
Token Embeddings
Token embeddings convert character IDs into continuous numerical vectors that the neural network can process.
Positional Embeddings
Positional embeddings provide information about the order of characters within a sequence.
Masked Multi-Head Self-Attention
Multi-head self-attention allows the model to learn relationships between characters at different positions.
A causal attention mask prevents the model from accessing future characters during training. This ensures that the model predicts each character using only the available preceding context.
Feed-Forward Network
The feed-forward network performs nonlinear transformations on the attention outputs.
The GELU activation function was used to support complex feature learning.
Residual Connections
Residual connections allow information and gradients to flow through Transformer layers more effectively.
Layer Normalisation
Layer normalisation improves numerical stability and supports consistent training.
Dropout
Dropout provides regularisation by randomly disabling selected activations during training, helping reduce overfitting.
Output Layer
The final linear layer converts hidden representations into vocabulary-sized prediction scores.
4.5 Model Initialisation and Configuration
The model parameters were initialised using PyTorch.
The original notebook used the following baseline configuration:
Hyperparameter	Initial Value
Batch size	16
Context length	64
Embedding dimension	128
Attention heads	4
Transformer layers	2
Dropout	0.1
Learning rate	0.001
The configuration was subsequently adjusted to improve training and text generation.
The confirmed training schedule for the completed run was:
Training Setting	Value
Epochs	10
Steps per epoch	250
Total training steps	2,500
Optimiser	AdamW
Loss function	Cross-Entropy Loss
Gradient clipping	1.0
Random seed	42
The final architecture settings can be obtained from the saved model configuration.
Cross-entropy loss measures the difference between predicted character probabilities and actual target characters.
The AdamW optimiser updates the model parameters using calculated gradients while incorporating weight decay.
4.6 Model Training
The model was trained for 10 epochs with 250 randomly sampled training batches per epoch.
The training process consisted of:
1.	Loading input and target sequences.
2.	Performing forward propagation.
3.	Predicting the next character.
4.	Calculating cross-entropy loss.
5.	Clearing previous gradients.
6.	Performing backpropagation.
7.	Applying gradient clipping.
8.	Updating model parameters.
9.	Evaluating training and validation losses.
Training workflow:
flowchart TD
    A[Training Dataset] --> B[Character Tokenisation]
    B --> C[Input and Target Batches]
    C --> D[Transformer Model]
    D --> E[Next-Character Prediction]
    E --> F[Cross-Entropy Loss]
    F --> G[Backpropagation]
    G --> H[Gradient Clipping]
    H --> I[AdamW Optimiser]
    I --> J[Updated Model Parameters]
    J --> D
The complete training process took approximately 19 minutes.
In this implementation, an epoch represents 250 randomly sampled mini-batches rather than a complete pass through the entire dataset.
4.7 Monitoring Training Performance
Training and validation losses were recorded after each epoch.
The following table contains the actual recorded training results.
Epoch	Training Loss	Validation Loss
1	2.3244	2.3343
2	2.1633	2.1585
3	1.9039	1.8928
4	1.7348	1.6919
5	1.5956	1.5390
6	1.5048	1.4574
7	1.4324	1.3928
8	1.3725	1.3445
9	1.3283	1.3040
10	1.3056	1.2559
Training and Validation Loss Curve
The recorded results show a consistent decrease in both training and validation losses.
The training loss decreased from 2.3244 to 1.3056, while the validation loss decreased from 2.3343 to 1.2559.
These results indicate that the model progressively learned character-level language patterns from the dataset.
No obvious signs of overfitting were observed during the recorded training period because validation loss continued to decrease alongside training loss.
4.8 Model Evaluation
The model was evaluated using training loss, validation loss and character-level perplexity.
Perplexity was calculated using:
Perplexity = exp(Validation Loss)
Based on the final recorded validation loss:
Perplexity = exp(1.2559) ≈ 3.51
Evaluation Metric	Result
Initial recorded training loss	2.3244
Final training loss	1.3056
Initial recorded validation loss	2.3343
Final validation loss	1.2559
Character-level perplexity	Approximately 3.51
Training loss reduction	43.83%
Validation loss reduction	46.20%
Total training steps	2,500
Approximate training duration	19 minutes
The decreasing loss values indicate improved next-character prediction.
However, character-level perplexity should not be directly compared with the perplexity of word-level or subword-level language models.
Furthermore, low perplexity does not necessarily guarantee coherent story generation.
4.9 Story Generation
After training, the Transformer was used to generate stories autoregressively.
The model predicts one character at a time and appends the predicted character to the existing sequence.
The following prompts were used or prepared for testing:
•	Once upon a time
•	There was a little girl
•	One day in a forest
•	A little girl had a dog
The revised generation approach incorporates temperature scaling and top-k sampling.
Generation Mechanism	Purpose
Temperature	Controls prediction randomness
Top-k sampling	Restricts sampling to likely characters
Causal attention	Maintains autoregressive prediction
Context window	Limits the preceding sequence considered by the model
Unknown-token filtering	Prevents generation of the unknown-token symbol
During initial chatbot testing, the model generated random characters and unknown tokens.
This highlighted the importance of verifying that the chatbot uses the trained model rather than a newly initialised experimental model.
Following the subsequent training run, the recorded validation loss improved substantially. Final generated-story quality should be assessed separately using the trained checkpoint.
4.10 Experimenting with Model Settings
Different Transformer configurations were proposed to investigate the effects of architectural complexity and training duration.
Experiment	Layers	Attention Heads	Epochs
Baseline configuration	2	4	10
Experiment 1	4	4	10
Experiment 2	2	8	10
Experiment 3	2	4	20
The purpose of these experiments is to understand how changes in model depth, attention heads and training duration influence model performance.
Increasing Transformer Layers
Additional layers may improve the model's ability to learn complex language patterns. However, deeper models require additional computational resources and training time.
Increasing Attention Heads
Multiple attention heads allow the model to learn different relationships between characters within the same context.
Increasing Training Epochs
Additional training iterations may improve prediction accuracy and text generation. Excessive training on a limited dataset may increase the risk of overfitting.
Experiment Results
Configuration	Training Loss	Validation Loss	Perplexity
Completed training run	1.3056	1.2559	3.51
Additional layer experiment	Pending	Pending	Pending
Attention head experiment	Pending	Pending	Pending
Extended training experiment	Pending	Pending	Pending
Additional experiments must be completed before drawing conclusions about which architecture performs best.
4.11 Saving the Trained Model
The notebook includes a PyTorch checkpoint-saving procedure to preserve the trained model for future text generation.
The checkpoint contains:
•	Trained model parameters.
•	Transformer architecture configuration.
•	Vocabulary size.
•	Context length.
•	Number of attention heads.
•	Number of Transformer layers.
•	Character-to-token mappings.
•	Token-to-character mappings.
•	Training and validation loss history.
The following output files are intended for model preservation and reproducibility:
File	Purpose
tiny_transformer_trained.pth	Trained model checkpoint
model_config.json	Model architecture configuration
experiment_results.csv	Model experiment results
loss_curve.png	Training performance visualisation
Saving the model allows it to be reconstructed and reused without repeating the complete training process.
The saved architecture and vocabulary must match the trained model when loading the checkpoint.
5. Gradio Chatbot Interface
An interactive Gradio interface was developed as an additional feature of the laboratory.
The interface allows users to enter story prompts and receive generated text from the custom Transformer.
Interface Features
•	Interactive chat window.
•	Custom story prompt input.
•	Predefined example prompts.
•	Autoregressive text generation.
•	Temperature-controlled sampling.
•	Simple and user-friendly interface.
Chatbot Workflow
flowchart LR
    A[User Prompt] --> B[Character Encoder]
    B --> C[Trained Transformer]
    C --> D[Next-Character Sampling]
    D --> E[Character Decoder]
    E --> F[Generated Story]
    F --> G[Gradio Interface]
The chatbot interface was successfully launched and displayed the predefined story prompts.
Although the application uses a chat-style interface, the underlying model is a story-completion language model rather than an instruction-trained conversational assistant.
6. Results and Evidence
The main laboratory results are summarised below.
Laboratory Task	Result
Dataset loading	TinyStories subset loaded
Dataset exploration	Sample stories and text lengths examined through notebook procedures
Tokenisation	Character-level encoding and decoding implemented
Training data preparation	Shifted input and target sequences implemented
Transformer architecture	Decoder-only Transformer implemented
Model training	10 epochs and 2,500 steps completed
Training loss	1.3056
Validation loss	1.2559
Character-level perplexity	Approximately 3.51
Story generation	Implemented; initial output quality was limited
Architecture experiments	Additional comparisons pending
Model saving	Checkpoint-saving procedure implemented
Gradio interface	Successfully launched
Screenshots of the notebook outputs, training logs, loss curves, model evaluation and Gradio interface can be included in the repository as supporting evidence.
7. Observations and Discussion
The most important observation from this laboratory was the consistent reduction in training and validation losses throughout the training process.
The training loss decreased by approximately 43.83%, while the validation loss decreased by approximately 46.20%.
This demonstrates that the Transformer learned increasingly useful character-level language patterns.
The final validation perplexity of approximately 3.51 indicates improved next-character prediction compared with the earlier stages of training.
However, the initial story-generation output contained random characters and unknown tokens. This demonstrated that a working user interface alone does not guarantee a successfully trained language model.
It also highlighted the importance of preserving trained model checkpoints before initialising new models for architectural experiments.
Character-level tokenisation was useful for understanding the fundamental language modelling process. Nevertheless, it increases the difficulty of generating coherent text because the model must learn spelling, grammar and word boundaries from individual characters.
Increasing model capacity, improving data quality, extending training duration and using more advanced tokenisation techniques could improve future results.
8. Mechanisms Used to Improve Performance
Several architectural, training and generation mechanisms were incorporated into the implementation.
Mechanism	Contribution
Token embeddings	Convert discrete character IDs into learnable numerical representations
Positional embeddings	Preserve information about character order
Multi-head self-attention	Learn relationships between different positions in the input sequence
Causal masking	Prevent access to future characters
Feed-forward networks	Learn nonlinear language representations
GELU activation	Support nonlinear feature transformations
Residual connections	Improve information and gradient flow
Layer normalisation	Improve training stability
Dropout	Reduce the risk of overfitting
AdamW optimiser	Improve parameter optimisation and regularisation
Gradient clipping	Prevent excessively large gradients
Mini-batch training	Improve computational efficiency
Validation monitoring	Identify potential overfitting and monitor generalisation
Text normalisation	Reduce unnecessary character vocabulary complexity
Temperature sampling	Control generation randomness
Top-k sampling	Restrict generation to more probable characters
Model checkpointing	Preserve trained weights for future use
Temperature and top-k sampling improve control over text generation but do not directly improve the trained model's prediction accuracy.
9. Limitations
Despite the successful training process, the model has several limitations:
•	Only a small subset of the complete TinyStories dataset was selected.
•	Character-level tokenisation makes coherent text generation more challenging.
•	The model has limited computational capacity compared with modern LLMs.
•	The fixed context window restricts long-range story understanding.
•	Randomly sampled validation batches can produce slightly different evaluation results.
•	A low validation loss does not guarantee meaningful or grammatically correct stories.
•	Additional architectural experiments are required for reliable comparisons.
•	The chatbot is designed for story generation rather than general conversation.
•	No formal semantic evaluation of generated stories has been completed.
10. Future Improvements
Potential improvements include:
•	Training on a larger TinyStories subset.
•	Increasing the number of training iterations.
•	Using subword tokenisation such as Byte Pair Encoding.
•	Increasing the context window.
•	Implementing learning rate scheduling.
•	Applying early stopping.
•	Saving the best model according to validation loss.
•	Conducting multiple controlled architecture experiments.
•	Evaluating generated stories for coherence and grammatical quality.
•	Improving the Gradio interface.
•	Deploying the trained model using Hugging Face Spaces.
11. Learning Outcomes
Through this laboratory, I gained practical experience in developing a Transformer-based language model from scratch.
The main learning outcomes include:
•	Understanding character-level tokenisation.
•	Preparing autoregressive language modelling datasets.
•	Understanding masked multi-head self-attention.
•	Implementing Transformer blocks using PyTorch.
•	Applying cross-entropy loss and gradient-based optimisation.
•	Monitoring and interpreting training performance.
•	Calculating character-level perplexity.
•	Understanding autoregressive text generation.
•	Recognising the importance of model checkpointing.
•	Developing an interactive AI interface using Gradio.
•	Understanding the difference between prediction accuracy and generated-text quality.
12. Project Structure
The following structure is recommended for organising the GitHub repository.
Tiny-Transformer/
│
├── tiny_transformer.ipynb
│
├── dataset/
│   ├── train.csv
│   ├── validation.csv
│   ├── train.txt
│   └── validation.txt
│
├── screenshots/
│   ├── dataset-exploration.png
│   ├── tokenisation.png
│   ├── model-architecture.png
│   ├── training-output.png
│   ├── model-evaluation.png
│   └── gradio-chatbot.png
│
├── tiny_transformer_trained.pth
├── model_config.json
├── experiment_results.csv
├── loss_curve.png
├── requirements.txt
├── .gitignore
└── README.md
13. Installation and Execution
Clone the Repository
git clone https://github.com/YOUR-USERNAME/Tiny-Transformer.git
cd Tiny-Transformer
Install Dependencies
pip install -r requirements.txt
The required libraries are:
torch
datasets
numpy
pandas
matplotlib
tqdm
gradio
Run the Notebook
1.	Open the project folder in Visual Studio Code.
2.	Install the Python and Jupyter extensions.
3.	Open tiny_transformer.ipynb.
4.	Select the appropriate Python kernel.
5.	Execute the notebook cells in order.
6.	Train or load the saved Transformer model.
7.	Run the Gradio interface cell.
8.	Open the local Gradio URL displayed in the notebook.
14. Conclusion
This laboratory demonstrated the fundamental process of developing a small Transformer language model using PyTorch and the TinyStories dataset.
The model incorporated token embeddings, positional embeddings, masked multi-head self-attention, feed-forward networks, residual connections and layer normalisation to perform next-character prediction.
The completed training run consisted of 10 epochs and 2,500 training steps. Training loss decreased from 2.3244 to 1.3056, while validation loss decreased from 2.3343 to 1.2559.
The final recorded validation loss corresponds to a character-level perplexity of approximately 3.51.
These results demonstrate measurable improvement in next-character prediction. However, further evaluation is required to determine the coherence and quality of generated stories.
The Gradio interface provided an interactive environment for experimenting with the custom language model.
Overall, this laboratory provided valuable practical knowledge of Transformer architecture, language model training, performance evaluation and generative AI application development.
15. References
1.	Hugging Face – TinyStories Dataset
https://huggingface.co/datasets/roneneldan/TinyStories
2.	Eldan, R. and Li, Y. (2023). TinyStories: How Small Can Language Models Be and Still Speak Coherent English?
https://arxiv.org/abs/2305.07759
3.	Vaswani, A. et al. (2017). Attention Is All You Need.
https://arxiv.org/abs/1706.03762
4.	PyTorch Documentation
https://pytorch.org/docs/stable/
5.	Hugging Face Datasets Documentation
https://huggingface.co/docs/datasets/
6.	Gradio Documentation
https://www.gradio.app/docs
