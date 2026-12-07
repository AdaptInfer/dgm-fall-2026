---
layout: distill
title: Lecture Notes from Lecture 1
description: Course Overview and Intro to Machine Learning
date: 2026-09-03

lecturers:
  - name: Ben Lengerich
    url: "https://adaptinfer.org"

authors:
  - name: Erin Bogenschutz
  - name: Tori Bogenschutz
  - name: Natasha Ziman

editors:
  - name: Jingchu Tan
    url: "https://github.com/CasperTan0130"

abstract: >
  This lecture introduced the course and the foundations of machine learning. It covers information from the syllabus including grading, the course webpage, and office hours. It also introduced the definition of machine learning, the different categories of machine learning, and machine learning jargon and notation.
---

## Course Overview

### About the Course
STAT 453 introduces the fundamental concepts, methods, and tools used in machine learning, deep learning, and generative modeling. The course focuses on understanding both the ideas behind machine learning methods and how to apply them in practice. 

Find details on course logistics, schedule, lecture notes, and assignments on the course website at https://adaptinfer.org/dgm-fall-2026.

### Instructors
**Professor Ben Lengerich**

Email: lengerich@wisc.edu

Office Hours: Thursdays from 11:00 am to 12:00 pm in Morgridge 5530

Professor Lengerich's research blends data science with medicine using context-adaptive models to understand diseases and improve precision medicine.


**TA Baiheng Chen**

Email: bchen342@wisc.edu

Office Hours: Wednesdays/Fridays from 2:00-3:00 PM on Zoom


### Grading
- Homework: 20%
- Midterm Exam: 20%
  - On 10/20 (the Lecture 1 slides listed a tentative date of 10/25; the course schedule moved it to 10/20)
  - In-class, open-note; no calculator, phone, or AI
- Final Exam: 30%
  - Saturday, 12/12, 5:05–7:05 PM, Bardeen 140 (scheduled by the registrar after Lecture 1, when the location was still TBA)
  - Open-note (printed notes); no calculator, phone, or AI
- Final Project: 30%
- Lecture Notes: Up to 5% of extra credit
  - 2% of extra credit for signing up to write notes for a lecture
    - Sign up here: https://docs.google.com/spreadsheets/d/1sRF3iMyxBJqUcGnHgSN8OMbAY7Los42bnqg_hYgCMlI/edit?usp=sharing
    - Template here: https://adaptinfer.org/dgm-fall-2026/notes/lecture-notes-template/
  - 3 x 1% of extra credit for a material improvement to a classmate's notes, submitted as a GitHub pull request

Grades will not be curved
- A: 93-100
- AB: 88-92
- B: 83-87
- BC: 78-82
- C: 70-77
- D: 60-69
- F: Below 60

### Homeworks/Project
Late homework submissions via Canvas will incur a penalty of 10% per day for up to three days, then they will not be accepted.

The project is broken down into parts. The proposal (5%), midway report (5%), presentation (5%), and report (15%). Teams of up to four students are allowed (the course webpage asks for teams of 2–4).

---

## What is Machine Learning?

Machine learning (ML) is a way of creating programs that improve their performance at a task through experience. More formally, in Mitchell's definition <d-cite key="mitchell1997machine"></d-cite>, a program is considered to learn from experience $E$ with respect to a task $T$ and performance measure $P$ if its performance at task $T$, as measured by $P$, improves with experience $E$.

This definition can be broken down into three important components:

- **Task ($T$):** What the machine learning system is trying to accomplish.
- **Experience ($E$):** The data or interactions that the system learns from.
- **Performance measure ($P$):** How we determine whether the system is performing well.

Traditional programming and machine learning differ in how the program is created. In traditional programming, the programmer provides a program that takes inputs and produces outputs. In machine learning, the computer uses inputs and outputs to learn a program.

<img src="{{ '/assets/img/notes/traditional-programming-ml.png' | relative_url }}" />

**Figure 1:** Comparison of traditional programming and machine learning.

### AI, Machine Learning, and Deep Learning

The three fields are related but not identical. Machine learning is one way to build artificial intelligence, but **not all AI systems involve machine learning**: a chess engine such as Deep Blue plays well because of hand-designed search, not because it learned from data. Deep learning is a subset of machine learning that uses neural networks with many layers. The difference between the two is in where the features come from. Classical machine learning relies on features designed by hand, while a deep network learns its own representations directly from raw inputs such as pixels or characters, in exchange for needing more data and computation <d-cite key="stevens2020deep"></d-cite>.

### Three Fundamental Questions in Machine Learning

When building a machine learning system, there are three fundamental questions to consider:

1. **Representation:** How do we encode our domain knowledge, assumptions, and constraints, and how do we model uncertainty?
2. **Inference:** Given the representation, how do we answer queries about unknown quantities, such as $P(X_i \mid D)$?
3. **Learning:** How can we use available data or experience to learn the appropriate model? What model is "right" for the data?

The slides then restate each question in probabilistic form, using eight variables $X_1, \ldots, X_8$.

**Representation.** We want the joint distribution

<d-math block>
P(X_1, X_2, \ldots, X_8).
</d-math>

If every variable is Boolean, the joint distribution has $2^8 = 256$ possible configurations. Storing it as one full table takes $2^8 - 1 = 255$ free parameters, because the probabilities must sum to one.

**Inference.** Suppose we want the probability of one variable given another:

<d-math block>
P(X_8 \mid X_1) = \frac{P(X_8, X_1)}{P(X_1)}.
</d-math>

If the other variables are unobserved, we marginalize over them:

<d-math block>
P(X_8 \mid X_1) = \frac{\sum_{X_2,\ldots,X_7} P(X_1,\ldots,X_8)}{P(X_1)}.
</d-math>

For Boolean variables, the sum runs over $2^6 = 64$ configurations of the six unobserved variables. At the opposite extreme, if all of the variables were independent, the answer would simply be $P(X_8 \mid X_1) = P(X_8)$. Graphical models sit between these two extremes.

**Learning.** We choose the model with the best score in a hypothesis space:

<d-math block>
M = \underset{M \in \mathcal{H}}{\mathrm{argmax}} \; F(D; M),
</d-math>

where:

- $M$ is the selected model.
- $\mathcal{H}$ is the hypothesis space, or set of possible models.
- $D$ is the available data.
- $F(D; M)$ is a function that evaluates how well model $M$ fits or performs on the data.

The argmax returns the model, not its score. An important question in learning is how to constrain the hypothesis space $\mathcal{H}$ so that the search for the argmax is efficient, rather than considering every possible model.

### An Example: Structure Simplifies Representation

The lecture's example is a possible world for cellular signal transduction, in which the eight variables are connected by a graph of dependencies. If the variables satisfy the conditional independences encoded by that graph, the joint distribution factorizes into one small term per variable:

<d-math block>
P(X_1,\ldots,X_8) = P(X_1)\,P(X_2)\,P(X_3 \mid X_1)\,P(X_4 \mid X_2)\,P(X_5 \mid X_2)\,P(X_6 \mid X_3, X_4)\,P(X_7 \mid X_6)\,P(X_8 \mid X_5, X_6).
</d-math>

For Boolean variables, a term with $k$ parents needs one probability for each of the $2^k$ settings of its parents. Adding these up gives

| Term | Parents | Parameters |
|---|---|---|
| $P(X_1)$, $P(X_2)$ | none | 1 + 1 |
| $P(X_3 \mid X_1)$, $P(X_4 \mid X_2)$, $P(X_5 \mid X_2)$, $P(X_7 \mid X_6)$ | one | 2 + 2 + 2 + 2 |
| $P(X_6 \mid X_3, X_4)$, $P(X_8 \mid X_5, X_6)$ | two | 4 + 4 |
| **Total** | | **18** |

So imposing structure reduces the representation from $2^8$ configurations (255 free parameters) to 18 parameters.

---

## The Broad Categories of ML

### 1. Supervised Learning

- Labeled data
- Direct feedback
- Trying to predict some outcome

#### Regression

- Function that predicts Y from X

#### Classification

- Observe examples from different classes
- Learn a boundary/rule that separates them

#### Definition

**Task (T):**
- Learn a function $h: \mathcal{X} \to \mathcal{Y}$

**Experience (E):**
- Labeled samples $(\mathbf{x}_i, y_i)$, $i = 1, \ldots, n$, containing both X and Y

**Performance (P):**
- A measure of how good $h$ is

### 2. Unsupervised Learning

- There are no Y/labels, only inputs (X)
- **Goal:** Find hidden structure or patterns in the data
- **Examples:** PCA, clustering, autoencoders

#### Definition

**Task (T):**
- Discover structure in the data

**Experience (E):**
- Unlabeled samples $\mathbf{x}_i$, $i = 1, \ldots, n$, with no Y labels

**Performance (P):**
- A measure of fit or utility

### 3. Reinforcement Learning

- Instead of every X being mapped to a Y, the goal is to learn which actions lead to the best expected reward

#### Example: LLM Feedback

- A model generates outputs/conversations
- Humans provide feedback such as a thumbs-up/down or preference
- That feedback provides a reward signal

#### Definition

**Task (T):**
- Learn a policy $\pi: S \to A$ mapping states to actions

**Experience (E):**
- Interaction with the environment

**Performance (P):**
- Expected reward

### Beyond the Three Categories

The lecture also introduced two settings that combine ideas from the categories above.

- **Semi-supervised learning** is a mix of supervised and unsupervised learning: some training examples have labels and some do not. The unlabeled examples can still change the decision boundary, because they show where the data actually lie.
- **Self-supervised learning** derives the labels directly from the data instead of from human annotation. The slide's example is context prediction: take a random patch of an image and one of its eight neighbors, and train the model to predict where the neighbor sits relative to the center patch. Predicting the next word of a sentence is another example.

---

## The Supervised Learning Workflow

### Training vs. Testing Data

In supervised learning:

#### Training Data

- Contains observed inputs and outputs
- Used to learn the model's parameters

#### Testing Data

- Kept separate from training
- Used to evaluate how well the learned parameters model real phenomena

### Structured vs. Unstructured Data

#### Structured Data

Usually organized into:
- Tables, such as databases, spreadsheets, and CSV files
- Matrices

#### Unstructured Data

- Images (pixels)
- Audio signals
- Natural language (text sentences)

---

## Necessary ML Notation and Jargon
- **Training a model** = fitting a model = parameterizing a model = learning from data
- **Training example** = training record = training instance = training sample
    - "Sample" can also refer to a whole collection of training examples.
- **Feature** = observation = predictor = variable = independent variable = input = attribute = covariate
    - A feature is an individual measurable input that is used by a model to make a prediction.
- **Target** = outcome = ground truth = output = response variable = dependent variable = class label (in classification)
    - The target is the correct value that the model is trying to predict. 
- **Output/Prediction** = the value produced by the model for a given input
    - The **Target** is the correct answer, while the **prediction** is the model's estimated answer
 
For a given training example: 

Input/features -> model -> prediction

The **prediction** is compared with the **target** to evaluate how well the model performed. 

### More Formal Notation

The training set is a collection of $n$ labeled examples,

<d-math block>
D = \left\lbrace \left(\mathbf{x}^{[i]}, y^{[i]}\right) \right\rbrace_{i=1}^{n}.
</d-math>

The targets come from an unknown function $f(\mathbf{x}) = y$, and the model is a hypothesis $h$ that approximates it, $h(\mathbf{x}) = \hat{y}$. With $m$ features per example,

- **classification** uses $h: \mathbb{R}^m \to \mathcal{Y}$ with $\mathcal{Y} = \{1, \ldots, k\}$, and
- **regression** uses $h: \mathbb{R}^m \to \mathbb{R}$.

### Data Representation

For structured data, the examples are stacked into a **design matrix** with one example per row and one feature per column:

<d-math block>
\mathbf{X} =
\begin{bmatrix}
x_1^{[1]} & x_2^{[1]} & \cdots & x_m^{[1]} \\
x_1^{[2]} & x_2^{[2]} & \cdots & x_m^{[2]} \\
\vdots & \vdots & \ddots & \vdots \\
x_1^{[n]} & x_2^{[n]} & \cdots & x_m^{[n]}
\end{bmatrix}
\in \mathbb{R}^{n \times m},
\qquad
\mathbf{y} =
\begin{bmatrix} y^{[1]} \\ y^{[2]} \\ \vdots \\ y^{[n]} \end{bmatrix}.
</d-math>

The superscript $[i]$ indexes the training example and the subscript $j$ indexes the feature, so $x_j^{[i]}$ is feature $j$ of example $i$.

Unstructured data such as images are stored as higher-order arrays. A batch of images in PyTorch has shape $(N, C, H, W)$: the number of images, the number of color channels, the height, and the width. For example, a batch of 128 grayscale MNIST digits of size $28 \times 28$ has shape `[128, 1, 28, 28]`.

---

## About the Practical Aspects and Tools

The primary tools used throughout this course will be: 

  - PyTorch
  - Python
  - Jupyter Notebooks
  - Matplotlib

We will also use additional machine learning libraries and tools including
  - MLxtend
  - scikit-learn
  - Hugging Face

### Further Reading

The lecture recommended three resources for this material:

- Sebastian Raschka, [*Introduction to Machine Learning and Deep Learning*](https://sebastianraschka.com/blog/2020/intro-to-dl-ch01.html).
- STAT 451 (Fall 2020) lecture notes, [*Intro to Machine Learning*](https://github.com/rasbt/stat451-machine-learning-fs20/blob/master/L01/01-ml-overview__notes.pdf).
- *Python Machine Learning*, 3rd edition, Chapter 1 <d-cite key="raschka2019python"></d-cite>.
