---
layout: distill
title: "Lecture 15: Diffusion Models"
description: "Why adding noise can help us learn to generate images."
date: 2026-10-29
permalink: /notes/lecture-15-moyang/
lecturers:
  - name: Ben Lengerich
    url: "https://adaptinfer.org"
authors:
  - name: Moyang Wang
editors: []
abstract: >
  Diffusion models turn image generation into a sequence of smaller denoising
  problems. These notes explain why this is useful, what the forward and reverse
  processes do, where training targets come from, and how the same idea extends
  to latent representations and text-conditioned generation.
---

## 1. Why build an image gradually?

In the previous lecture, VAEs and GANs gave us ways to turn a simple random input into a complex image. This lecture asks a different question: **could we make generation easier to learn by breaking it into many small steps?** Rather than asking a network to produce a complete image immediately, we can ask it to repeatedly improve a noisy one.

Consider a photograph of a cat. Adding a little random noise is easy: we do not need to understand cats to corrupt the pixels. Repeating this process eventually makes the photograph almost indistinguishable from noise. The difficult direction is the reverse. To make a noisy image more plausible, a model must learn something about the structure of real images.

This gives diffusion its basic plan:

1. Define a simple process that gradually destroys image structure.
2. Learn a model that takes small steps in the opposite direction.
3. Start with fresh random noise and apply the learned steps to generate an image.

The forward process creates the learning problem for us. The reverse process becomes the generator.


## 2. The forward process: deliberately lose information

### What do the symbols mean?

Let $x_0$ be a clean training image, represented as an array of numbers. Let $x_t$ be its noisy version after $t$ steps. Here $t$ measures the noise level along the process, not the number of optimization updates. We use $T$ for the final noising step.

The lecture specifies the transition

<d-math block>
q(x_t\mid x_{t-1})=
\mathcal{N}\!\left(x_t;\sqrt{1-\beta_t}\,x_{t-1},\beta_t I\right).
</d-math>

An equivalent way to read it is as an instruction for constructing the next image:

<d-math block>
x_t=\underbrace{\sqrt{1-\beta_t}\,x_{t-1}}_{\text{retain some signal}}
+\underbrace{\sqrt{\beta_t}\,\epsilon_t}_{\text{add fresh noise}},
\qquad \epsilon_t\sim\mathcal{N}(0,I).
</d-math>

The number $\beta_t$ controls how much noise is introduced at this step. The identity matrix $I$ means the newly sampled noise is independent across coordinates and has the same variance in each coordinate. It does **not** mean that the pixels of the image itself are independent.

For a scalar example, suppose one coordinate is $0.8$, $\beta_t=0.01$, and the sampled noise coordinate is $-0.5$. Its new value is

<d-math block>
\sqrt{0.99}(0.8)+\sqrt{0.01}(-0.5)\approx 0.746.
</d-math>

This is only one coordinate and one step. Across an image, every coordinate receives its own random perturbation. Across many steps, the original structure becomes harder to recognize.

### Why also shrink the image?

If we only added noise repeatedly, its variance would keep accumulating. The factor $\sqrt{1-\beta_t}$ also reduces the previous signal. To check the scale, imagine that a coordinate already has variance 1 and is independent of the fresh noise. After one step its variance is

<d-math block>
(1-\beta_t)\cdot 1+\beta_t\cdot 1=1.
</d-math>

Thus the standard Gaussian is preserved by this transition. With enough accumulated corruption, the dependence on the initial image becomes small, and the terminal distribution can be approximated by $\mathcal{N}(0,I)$. This approximation depends on the noise schedule; choosing an arbitrary small number of steps does not automatically erase the image.

<figure id="forward-noising" class="l-body-outset">
  <div class="row">
    <div class="col three">
      <img src="{{ '/assets/img/notes/lecture-15-moyang/forward-noising.png' | relative_url }}" alt="A synthetic ring gradually loses its visible structure under increasing Gaussian corruption." style="width:100%;height:auto;" />
    </div>
  </div>
  <figcaption><strong>Structure disappears as noise increases.</strong> An original synthetic example illustrating the forward process. The panels are selected states from one simulated trajectory, displayed on a common grayscale range. They are not outputs of a trained generator.</figcaption>
</figure>

### What does the product in the slides say?

The full forward trajectory is written as

<d-math block>
q(x_{1:T}\mid x_0)=\prod_{t=1}^{T}q(x_t\mid x_{t-1}).
</d-math>

This is a Markov chain: to construct the next state, we only need the current state. The product gives the probability density of a complete trajectory, conditioned on its starting image. In the fixed-schedule setup used here, no neural network is needed to run this direction.

## 3. The reverse process: why learning is necessary

### Why not subtract the noise?

If we saved the exact random noise used at every step, we could undo those particular operations. But generation starts from **new** noise. There is no saved photograph and no saved corruption history to recover.

Even for a noisy training image, several clean images could plausibly explain what we see. For example, if a handwritten digit is heavily corrupted, the remaining bright pixels might be compatible with either a 3 or an 8. A reverse step therefore concerns a distribution of plausible less-noisy states, rather than a unique algebraic inverse.

This explains the unknown reverse distribution highlighted on slide 14:

<d-math block>
q(x_{t-1}\mid x_t).
</d-math>

Knowing the forward rule does not directly give us this distribution. Bayes' rule makes the missing ingredient visible:

<d-math block>
q(x_{t-1}\mid x_t)
=\frac{q(x_t\mid x_{t-1})\,q(x_{t-1})}{q(x_t)}.
</d-math>

We know the corruption rule, but the noisy data distributions also depend on the unknown structure of real images. Learning the reverse direction is where the model acquires that structure.

### What does the network predict?

The lecture models a reverse step as

<d-math block>
p_\theta(x_{t-1}\mid x_t)=
\mathcal{N}\!\left(x_{t-1};\mu_\theta(x_t,t),\Sigma_\theta(x_t,t)\right).
</d-math>

The mean $\mu_\theta$ describes where the next state should be centered. The covariance describes uncertainty around that center. Implementations can learn the covariance or prescribe it; we do not need both to be neural-network outputs to understand the mechanism.

The network receives the time $t$ because the same observed pixel value means different things at different noise levels. A nearly clean image calls for small corrections; an almost pure-noise input contains much less evidence about the underlying scene. One network can share its parameters across these levels while using $t$ as an additional input.

A Gaussian reverse transition is a modeling choice justified by sufficiently small diffusion steps. It is not a claim that the exact reverse conditional is Gaussian for any step size or any data distribution. In particular, recovering an entire image from almost pure noise in one jump could require representing many very different possibilities.

## 4. Training: where does the correct answer come from?

The useful trick is that **we create the corruption ourselves**. During training, we have a clean image and can sample noise to corrupt it. The injected noise is therefore a known training target, even though the network only sees the corrupted image and its noise level.

Slide 20 expresses this through a noise-prediction loss:

<d-math block>
\mathbb{E}_{t,x_0,\epsilon}
\left[w_t\,\|\epsilon-\epsilon_\theta(x_t,t)\|^2\right].
</d-math>

Here $\epsilon_\theta$ is the network's predicted noise, $\epsilon$ is the sampled target, and $w_t$ weights the contribution of a noise level. A common simplified objective sets these weights to 1. This is the DDPM formulation associated with Ho et al. (2020), rather than a verbatim description of the 2015 paper.<d-cite key="ho2020ddpm"></d-cite>

Think of one training example as three objects:

| Object | Role |
| --- | --- |
| A clean image $x_0$ | Provides real image structure |
| A randomly corrupted image $x_t$, together with $t$ | Becomes the network input |
| The noise used to make $x_t$ | Provides the target for the prediction loss |

For a tiny numerical illustration, suppose a sampled noise vector is $(0.3,-0.7)$ and the prediction is $(0.1,-0.4)$. The squared-error sum is $0.2^2+(-0.3)^2=0.13$. Backpropagation changes the shared network parameters to reduce errors like this across many images and noise levels.

There is no separate human annotation of the noise. Nor is there a different trained model for every image. Training repeatedly constructs new examples from the dataset and updates the same denoiser.

### Why does predicting noise teach image structure?

Fresh Gaussian noise is independent of the clean image before they are combined. After observing their mixture, deciding which part is likely noise requires knowledge of plausible images. Repeated edges, textures, and shapes give the network statistical evidence for that decision.

There is still ambiguity. A single noisy image generally does not identify the exact noise that produced it. Under squared error, the ideal prediction is the conditional average of the noise given the available input. The training target is known to us, but it is not perfectly recoverable by the model in every example.

### How does this relate to the likelihood objective?

The lecture's final slide also mentions a variational bound. The conceptual goal is to assign high probability to real images. Computing that probability directly requires accounting for all possible intermediate trajectories. A variational bound gives a tractable training objective instead.

For Gaussian transitions with appropriate parameterization, the interior denoising terms become weighted squared errors. This explains why a simple regression loss can train a probabilistic generator. However, the commonly used unweighted noise loss is a simplified, reweighted objective; it is not literally the exact negative log-likelihood. Boundary terms and variance choices matter when deriving the full bound.

## 5. Sampling: use the learned reverse steps

After training, the network parameters are fixed. To generate an image, we use the following process:

1. Sample $x_T\sim\mathcal{N}(0,I)$.
2. Give $(x_T,T)$ to the reverse model and obtain a sample $x_{T-1}$.
3. Repeat at decreasing times until reaching $x_0$.

The joint model on slide 15 summarizes these operations:

<d-math block>
p_\theta(x_{0:T})=p(x_T)\prod_{t=1}^{T}p_\theta(x_{t-1}\mid x_t).
</d-math>

Each individual step is simple to sample. Together, the steps can define a complicated distribution over final images. Integrating out the intermediate states gives the image distribution:

<d-math block>
p_\theta(x_0)=\int p_\theta(x_{0:T})\,dx_1\cdots dx_T.
</d-math>

The distinction between training and generation is essential:

| | Training | Generation |
| --- | --- | --- |
| Starting information | Real images and sampled corruption | Fresh random noise |
| What the network does | Predicts a target used to compute a loss | Determines the next reverse step |
| Parameter updates | Yes | No |
| Need the original clean image? | Yes, to construct training examples | No |

Why can a reverse step still add randomness? Because it samples a conditional distribution rather than merely applying a deterministic cleanup filter. The learned mean directs the process toward plausible structure, while the sampling variance represents uncertainty. Random initialization and stochastic transitions allow different outcomes.

This also reveals a computational cost: a basic diffusion sampler calls its denoiser repeatedly, and each state depends on the preceding one. Training a denoising task and executing an entire sampling chain are different workloads.

## 6. Why move diffusion into a latent space?

Slide 16 asks whether we really need to perform every denoising step on pixels. A high-resolution image contains many coordinates, making repeated network evaluations expensive.

An autoencoder offers a smaller representation:

<d-math block>
z_0=E(x),\qquad \hat{x}=D(z_0).
</d-math>

Latent diffusion applies the noising and denoising process to $z$, then decodes the final clean latent into an image. The encoder is used to prepare training representations; ordinary generation can start from latent noise without encoding an existing image. This is the motivation for the latent diffusion approach of Rombach et al.<d-cite key="rombach2022latent"></d-cite>

As an illustrative dimension count, a $256\times256\times3$ image has 196,608 coordinates. A hypothetical $32\times32\times4$ latent has 4,096, which is 48 times fewer. That does **not** imply a 48-fold runtime improvement: network architecture, channel widths, and decoding also affect cost. It does explain why moving repeated computation into a compact representation is attractive.

Compression has a tradeoff. The decoder must turn the latent back into pixels, and information lost by the representation may limit reconstruction quality. Latent diffusion combines a useful representation with a learned distribution over that representation; the autoencoder alone does not replace the diffusion model.

## 7. Adding text: which images should be plausible?

Slide 17 adds text to the latent diffusion diagram. Unconditional generation asks for a plausible image. Text-conditioned generation asks for a plausible image **given a description**.

Let $c$ denote a representation of the prompt. The reverse model now has the form

<d-math block>
p_\theta(z_{t-1}\mid z_t,c),
</d-math>

or, in a noise-prediction parameterization, $\epsilon_\theta(z_t,t,c)$. The prompt supplies information used throughout denoising. For example, “a red bicycle in the snow” should favor different image content from “a blue boat on a lake.” Training on image-text pairs lets the model learn these associations.

The prompt does not determine every pixel. Different random seeds can produce different compositions for the same description, and conditioning does not guarantee perfect prompt adherence. The key addition in the lecture is the extra information available to the denoiser; understanding that idea does not require following every implementation detail of a particular image-generation product.

## 8. A short bridge to the 2015 reading

Sohl-Dickstein et al. frame the problem as balancing **flexibility** with **tractability**. A simple distribution is easy to work with but cannot describe rich data well. Their construction uses many simple transitions to connect such a distribution to complex data.<d-cite key="sohldickstein2015"></d-cite>

Read Sections 2.1 and 2.2 as the forward and reverse diagrams in the lecture. Section 2.3 then asks how the trajectory defines an image probability; Section 2.4 develops the training bound. The physics motivation explains the gradual destruction and learned restoration of structure. Understanding the lecture does not require first reproducing all of the entropy derivations.

The historical distinction matters: the 2015 paper establishes the diffusion probabilistic framework; the later DDPM paper develops the noise-prediction formulation used above. Latent diffusion and text conditioning are further developments, not claims made by that original paper.

## Optional mathematical bridge: sampling a training input directly

This short derivation expands the forward-process slide; it is not needed for the conceptual sections above.

Define $\alpha_t=1-\beta_t$ and $\bar\alpha_t=\prod_{s=1}^{t}\alpha_s$. Expanding two noising steps gives

<d-math block>
x_2=\sqrt{\alpha_2\alpha_1}\,x_0
+\sqrt{\alpha_2\beta_1}\,\epsilon_1
+\sqrt{\beta_2}\,\epsilon_2.
</d-math>

Because the two noise draws are independent Gaussians, their combined variance is

<d-math block>
\alpha_2\beta_1+\beta_2
=\alpha_2(1-\alpha_1)+(1-\alpha_2)
=1-\alpha_1\alpha_2.
</d-math>

Repeating the argument yields

<d-math block>
x_t=\sqrt{\bar\alpha_t}\,x_0
+\sqrt{1-\bar\alpha_t}\,\epsilon,
\qquad \epsilon\sim\mathcal{N}(0,I).
</d-math>

This equality is in distribution: the single $\epsilon$ represents the accumulated noise, not just the final incremental draw. It lets us construct an input at a selected noise level without simulating every earlier step. A training iteration can sample an image, a time, and a noise array, then form $x_t$ and evaluate the loss directly. Sampling a generated image still requires a reverse procedure.

For a useful sanity check, let $\bar\alpha_t=0.36$. Then $x_t=0.6x_0+0.8\epsilon$. If a single coordinate has $x_0=0.5$ and $\epsilon=-1$, the corrupted value is $-0.5$. Knowing the actual noise would let us recover the original coordinate. The network's job is to estimate the noise from incomplete evidence, which is why this algebra does not make learning unnecessary.

## Check your understanding

**What is fixed, and what is learned?** In this setup, the forward corruption schedule is fixed. The reverse denoising behavior is learned from data.

**Why do we need many noise levels?** The model must handle the range of inputs encountered while traveling from noise back toward images, rather than only cleaning up nearly perfect photographs.

**Why can we generate without an input photograph?** Training teaches a reverse process across the dataset. Generation applies that learned process to a new draw from the simple terminal prior.

**What does latent diffusion change?** It changes the space where denoising occurs. Text conditioning changes the information supplied to that denoiser. Both retain the basic idea of learning to generate through gradual refinement.
