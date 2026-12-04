---
title: "What Is the Bitter Lesson for Interpretability?"
slug: "bitter-lesson-for-interpretability"
tags:
  - interpretability
  - ai-safety
  - agents
toc: true
citation_key: luo2026bitterinterp
---

In 2019, Rich Sutton wrote that "the biggest lesson that can be read from 70 years of AI research is that general methods that leverage computation are ultimately the most effective, and by a large margin" ([Sutton, 2019](http://www.incompleteideas.net/IncIdeas/BitterLesson.html)).
Interpretability research has spent the last two years going through something very similar. But there is one important difference. Sutton's lesson assumes that it is cheap to check whether a method is working. In interpretability, it often isn't.

<!--more-->

Interpretability is the attempt to understand what happens inside neural networks. Its flagship tool in 2023–24 was the sparse autoencoder, and since then sparse autoencoders have lost to linear probes and plain prompting on practical tasks. The methods that are still improving are trained explainers and investigator agents, whose quality grows with more data and compute.

It is tempting to conclude that the bitter lesson has come for interpretability: stop hand-crafting tools and just scale. I think this is half right, and the other half matters more. Compute can take over the job of *writing* explanations. It cannot take over the job of *checking* them, because in interpretability nothing does that check for free. I will call such a check a **verifier**: a test that tells you whether an explanation is correct. My claim in this post is:

> **The bitter lesson applies to how interpretability produces explanations, not to how it checks them. We should stop hand-writing explanations, and spend the human effort on building the verifiers that explanations are optimised against.**

Here is the plan for the post:

1. **What Sutton claimed**, and what he quietly assumed.
2. **What interpretability is for.**
3. **A short history of interpretability**, read through Sutton's four steps.
4. **The evidence**, for and against.
5. **Lessons from other fields** that tried to understand complex systems.
6. **Four ideas from Sutton's essay that carry over.**
7. **Three places where the analogy breaks.**
8. **The actual bitter lesson**, and what it means in practice.
9. **What would change my mind.**

## 1. Sutton's claim

Sutton's essay is short, and its argument has four steps. In his words: "1) AI researchers have often tried to build knowledge into their agents, 2) this always helps in the short term, and is personally satisfying to the researcher, but 3) in the long run it plateaus and even inhibits further progress, and 4) breakthrough progress eventually arrives by an opposing approach based on scaling computation by search and learning."

Two more sentences from the essay matter here. The first explains why built-in knowledge fails: "the actual contents of minds are tremendously, irredeemably complex; we should stop trying to find simple ways to think about the contents of minds." The second says what to build instead: "We want AI agents that can discover like we can, not which contain what we have discovered."

There is also an assumption that is easy to miss. In every example Sutton gives, **the objective is fixed and cheap to check.** A chess program either wins or loses. A speech recogniser's transcript either matches the reference or it doesn't. Compute can be poured into search and learning because a free, reliable signal says whether it is working. In other words, every one of Sutton's examples comes with a built-in verifier.

Two later responses to the essay are worth knowing, because they come up again in this post. Rodney Brooks replied within a week that human knowledge was never removed, only moved. Convolutional networks work, he pointed out, because humans designed translation invariance into their architecture ([Brooks, 2019](https://rodneybrooks.com/a-better-lesson/)). Then in 2025, Sutton argued that large language models are not a clean case of his own lesson, because they learn by imitating human text rather than from the consequences of their own actions ([Silver & Sutton, 2025](https://storage.googleapis.com/deepmind-media/Era-of-Experience%20/The%20Era%20of%20Experience%20Paper.pdf)). In his words, LLMs "have the ability to predict what a person would say. They don't have the ability to predict what will happen" ([Patel, 2025](https://www.dwarkesh.com/p/richard-sutton)).

## 2. What is interpretability for?

Before asking whether the bitter lesson applies, we should ask what interpretability is supposed to produce. People do interpretability for at least four reasons:

1. **Assurance**: detecting whether a model is deceptive, sabotaging, or misaligned, especially when its behaviour alone can't tell you.
2. **Debugging and control**: finding out why a model fails and fixing it, for example by steering or editing it.
3. **Discovery**: extracting knowledge that a model has learned but humans don't have yet, as with models trained on biological data.
4. **Understanding**: knowing how the model works, for its own sake.

All four share the same requirement. An explanation has to be **faithful**, meaning true of the model, and **legible**, meaning small and clear enough for an overseer to use. The overseer can be a person or an automated monitor.

Sutton's lesson is about a single quantity: performance. Interpretability always has to balance two. More compute can make an explanation more faithful, but it doesn't make the explanation easier to use. A person's attention is fixed, and even an automated monitor can only act on claims it is able to check.

This is the first reason a naive "just scale it" story fails. The model's full set of weights is a perfectly faithful explanation of the model, and a useless one. A one-line story is perfectly legible, and probably false. The second reason goes deeper: it is hard to tell whether an explanation is faithful at all. Section 7 returns to this.

## 3. A short history of interpretability, through Sutton's four steps

| Period | Unit of explanation | Who writes the explanation | What happened |
|---|---|---|---|
| ~2013–2019 | Saliency maps, single neurons | Hand-designed attribution methods | Many saliency maps barely change when the model's weights are randomised |
| 2020–2023 | Circuits | Researchers, by hand | Striking results, but each covered one narrow behaviour and took months of work |
| 2022–2024 | Features in superposition | Sparse autoencoders: learned, but in a form chosen by humans | Scaled to production models, with millions of features, many of them nameable |
| 2025 | Attribution graphs | A learned replacement model, read by humans | "Satisfying insight" on about a quarter of the prompts tried |
| 2025 | The reckoning | | Sparse autoencoders lose to probes and prompting; DeepMind moves to "pragmatic" interpretability |
| Late 2025–2026 | Natural-language answers about activations | Trained explainers and investigator agents | Quality improves with data and compute; used in pre-deployment audits |

The first row was an early warning that an explanation can look convincing without being true of the model. Saliency maps highlight the input pixels a model supposedly relied on. They looked convincing, but [Adebayo et al. (2018)](https://arxiv.org/abs/1810.03292) showed that many of them barely change when you randomise the model's weights. They were describing the input more than the model. This problem, explanations that convince people but are never properly checked, comes back throughout this post.

The circuits era ([Olah et al., 2020](https://distill.pub/2020/circuits/zoom-in/); [Olsson et al., 2022](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/); [Wang et al., 2023](https://arxiv.org/abs/2211.00593)) is steps 1 and 2 of Sutton's pattern in their purest form. Researchers wrote their own understanding directly into the explanation. It helped, and it was deeply satisfying. Reading an algorithm out of the weights by hand is the kind of result that makes people join a field. But it didn't scale, because every circuit was its own research project.

The superposition picture ([Elhage et al., 2022](https://transformer-circuits.pub/2022/toy_model/)) explained why single neurons were so hard to read. Models represent more features than they have neurons, so each feature is spread across many neurons. Sparse autoencoders (SAEs) were the response ([Bricken et al., 2023](https://transformer-circuits.pub/2023/monosemantic-features); [Cunningham et al., 2024](https://arxiv.org/abs/2309.08600); [Templeton et al., 2024](https://transformer-circuits.pub/2024/scaling-monosemanticity/)). An SAE learns a large dictionary of directions, chosen so that each activation can be rebuilt from just a few of them. SAEs are already a learning method, and they scaled. But they carry a strong human assumption about what an explanation should look like: a sparse, linear list of concepts that a person can name. This is exactly Brooks's point. The human knowledge hadn't gone away. It had moved from the explanation itself into the *form* that an explanation was required to take.

Anthropic's attribution graphs pushed this line further. They replace parts of the model with more interpretable components, then trace a computation through them ([Ameisen et al., 2025](https://transformer-circuits.pub/2025/attribution-graphs/methods.html); [Lindsey et al., 2025](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)). The results include some of the most compelling pictures of model internals so far, such as a model choosing a rhyme before writing the line that ends in it. The authors were candid that the method gave them satisfying insight on only about a quarter of the prompts they tried.

Then came step 3, the plateau (the evidence is in the next section). In March 2025, DeepMind's interpretability team wrote that SAEs would not be a game-changer for their safety goals, and deprioritised them ([Smith et al., 2025](https://www.alignmentforum.org/posts/4uXCAJNuPKtKBsi28/negative-results-for-saes-on-downstream-tasks)). In December the same team published "A Pragmatic Vision for Interpretability." It drops complete reverse-engineering as the main goal and focuses on concrete proxy tasks and "method minimalism": try prompting, reading the chain of thought, and simple steering vectors before reaching for elaborate tools ([Nanda et al., 2025](https://www.alignmentforum.org/posts/StENzDcD3kpfGJssR/a-pragmatic-vision-for-interpretability)). Days later, Leo Gao at OpenAI replied with "An Ambitious Vision for Interpretability" ([Gao, 2025](https://www.alignmentforum.org/posts/Hy6PX43HGgmfiTaKu/an-ambitious-vision-for-interpretability)), so the field is far from agreeing.

Step 4 may now be underway: methods that turn compute directly into explanations.

- **Activation Oracles** train a model to answer questions about another model's activations ([Karvonen et al., 2025](https://arxiv.org/abs/2512.15674)).
- **Predictive Concept Decoders** compress activations into a short list of concepts, then answer questions using only that list ([Huang et al., 2025](https://arxiv.org/abs/2512.15712)).
- **Natural Language Autoencoders** train one model to describe an activation in words and another to rebuild the activation from those words. The pair is rewarded for accurate reconstruction ([Fraser-Taliente et al., 2026](https://transformer-circuits.pub/2026/nla/)).
- **Investigator agents** run experiments on a model the way a researcher would ([Shaham et al., 2024](https://arxiv.org/abs/2404.14394); [Bricken et al., 2025](https://alignment.anthropic.com/2025/automated-auditing/)).

These are learning and search, Sutton's two engines, pointed at the model itself.

## 4. The evidence, for and against

### 4.1 Evidence that the bitter lesson applies

**Hand-built tools lose to simple baselines.**

- On detecting harmful intent, DeepMind found that plain linear probes reached about 0.999 AUROC, even out of distribution. Probes built on SAE features did worse, and single SAE features failed even on the training data ([Smith et al., 2025](https://www.alignmentforum.org/posts/4uXCAJNuPKtKBsi28/negative-results-for-saes-on-downstream-tasks)).
- In AxBench, prompting beat every steering method on Gemma-2 models, and a simple difference-in-means direction beat SAEs at detecting concepts ([Wu et al., 2025](https://arxiv.org/abs/2501.17148)).
- Adding SAE features to probing ensembles did not consistently help when data was scarce, classes were imbalanced, labels were noisy, or the distribution shifted ([Kantamneni et al., 2025](https://arxiv.org/abs/2502.16681)).

**The tools find structure even where there is none to find.** I find this result the most telling.

- SAEs trained on *randomly initialised* transformers score about as well on standard automated-interpretability metrics as SAEs trained on real models ([Heap et al., 2025](https://arxiv.org/abs/2501.17727)).
- On synthetic data with known ground truth, SAEs recovered only 9% of the true features while explaining 71% of the variance. So rebuilding activations well is no sign that the right features were found. On real models, random baselines nearly matched trained SAEs: 0.87 versus 0.90 on interpretability scores ([Korznikov et al., 2026](https://arxiv.org/abs/2602.14111)).
- Two SAEs trained on the same data with different random seeds share only about 30% of their features ([Paulo & Belrose, 2025](https://arxiv.org/abs/2501.16615)). Features also get "absorbed" into more specific ones ([Chanin et al., 2025](https://arxiv.org/abs/2409.14507)), and part of the reconstruction error does not shrink as SAEs get bigger ([Engels et al., 2025](https://arxiv.org/abs/2410.14670)).

**Explanations are not unique.**

- Many different circuits, and many different mappings to algorithms, fit the same small network equally well ([Méloux et al., 2025](https://arxiv.org/abs/2502.20914)).
- A common test asks whether a network "implements" an algorithm. You swap internal values between two inputs and check that the output changes the way the algorithm predicts. If the link between the network and the algorithm is allowed to be any nonlinear function, the test becomes meaningless. Any network can be matched to any algorithm, and even randomly initialised models score perfectly ([Sutter et al., 2025](https://arxiv.org/abs/2507.08802)).
- The dominant features of interpretable replacement networks flip under small changes to the input that don't change its meaning ([Ladner & Althoff, 2026](https://arxiv.org/abs/2609.15533)).

**Models designed to be interpretable stall at small scale.** Building interpretability into the model is another way of building in human knowledge, and so far it has not kept up as models grow.

- Weight-sparse transformers have far more legible circuits, but keeping models interpretable "beyond tens of millions of nonzero parameters" is still unsolved ([Gao et al., 2025](https://arxiv.org/abs/2511.13653)). The same paper also gives a reason for hope, which I cover in the next subsection.
- Parameter decomposition splits a model's weights into simple pieces. The largest model decomposed this way so far has 67 million parameters ([Bushnaq et al., 2026](https://static.goodfire.ai/vpd-blog-post/post.md)).

**Learned explainers keep improving.**

- Activation Oracles get better with more, and more diverse, training data ([Karvonen et al., 2025](https://arxiv.org/abs/2512.15674)). Transluce reports that they also improve with model size and data quality, on subject models of up to 1.1 trillion parameters ([Choi et al., 2026](https://transluce.org/scaling-activation-oracles)).
- The model being studied can help explain itself. A model trained to explain its own computations does better than a different model doing the explaining, even a more capable one ([Li et al., 2025](https://arxiv.org/abs/2511.08579)). So the explainer can get stronger as the model gets stronger, without anyone building a new tool by hand.
- In Anthropic's auditing games, agents equipped with Natural Language Autoencoders found the root cause of a planted misalignment more often than baselines did. SAEs did not reliably help ([Fraser-Taliente et al., 2026](https://transformer-circuits.pub/2026/nla/)).
- Search scales too. A single alignment-auditing agent solved Anthropic's auditing game 13% of the time. Combining ten runs raised that to 42% ([Bricken et al., 2025](https://alignment.anthropic.com/2025/automated-auditing/)).

### 4.2 Evidence against

The other side is real and deserves a fair hearing.

- **Scale may make models easier to read, not harder.** The weight-sparse paper from above also finds that larger weight-sparse models get a better trade-off between capability and interpretability ([Gao et al., 2025](https://arxiv.org/abs/2511.13653)). Anthropic recently reported a "global workspace" in frontier Claude models. It is a compact set of middle-layer representations, holding roughly 25 active concepts at a time, that governs what the model can report and reason about flexibly ([Gurnee et al., 2026](https://transformer-circuits.pub/2026/workspace/index.html)). If the parts that matter most are compact, we may not need to enumerate everything.
- **Representations may converge.** If different models arrive at similar representations as they scale ([Huh et al., 2024](https://arxiv.org/abs/2405.07987)), then understanding one model carries over to others, and interpretability gets economies of scale.
- **Interpretability produces general methods, not only hand-built assumptions.** Christopher Potts takes on the bitter-lesson objection directly. He argues that interpretability research has led to *scalable* improvements, such as better positional encodings, rather than hand-crafted knowledge ([Potts, 2025](https://web.stanford.edu/~cgpotts/blog/interp/)).
- **There are real wins.** Comparing SAE features before and after fine-tuning revealed a "toxic persona" feature that predicts and controls emergent misalignment ([Wang et al., 2025](https://arxiv.org/abs/2506.19823)). Steering internal representations of evaluation awareness was part of Claude Sonnet 4.5's pre-deployment audit ([Anthropic, 2025](https://assets.anthropic.com/m/12f214efcc2f457a/original/Claude-Sonnet-4-5-System-Card.pdf)). Interpreting a genomics model led Goodfire to a new class of Alzheimer's biomarkers, though this was in a small cohort and still needs validation ([Goodfire, 2026](https://www.goodfire.com/research/interpretability-for-alzheimers-detection)).

Look at where most of these wins come from. They use interpretability to *find* something (a feature, a direction, a hypothesis) and then confirm it some other way: by steering, by fine-tuning, or by a lab experiment. Very few depend on the interpretability tool's own account of the mechanism being complete or correct. In each case, something outside the tool did the checking. These wins came with a verifier. That is the core of the argument below.

## 5. Lessons from fields that tried to understand complex systems

Sutton's examples are all about *building* intelligent systems. For interpretability, the more relevant history is about *understanding* complex ones, and several fields have been here before.

| Field | Lesson | What it means for interpretability |
|---|---|---|
| Neuroscience | Standard neuroscience methods applied to a microprocessor find structure but not understanding ([Jonas & Kording, 2017](https://doi.org/10.1371/journal.pcbi.1005268)). A complete wiring diagram does not tell you what the brain does ([Bargmann & Marder, 2013](https://doi.org/10.1038/nmeth.2451)). The field moved from single neurons to population dynamics ([Barack & Krakauer, 2021](https://doi.org/10.1038/s41583-021-00448-6)) | We already have every weight, so access is not the bottleneck. Interpretability's move from neurons to directions repeats neuroscience's move to populations |
| Theory of learning | A network is simple to describe at the level of its architecture, learning rule, and objective. Its learned weights may not be ([Lillicrap & Kording, 2019](https://arxiv.org/abs/1907.06374)) | Sutton's "irredeemably complex" point applies to understanding models, not only to building them |
| Genetics | Under the omnigenic model, most heritability comes from genes outside the core pathways ([Boyle et al., 2017](https://doi.org/10.1016/j.cell.2017.05.038)) | A sparse circuit may explain only a small share of behaviour. Compare "a quarter of prompts" |
| Physics | "More is different" ([Anderson, 1972](https://doi.org/10.1126/science.177.4047.393)). Some systems can only be predicted by running them ([Wolfram, 2002](https://www.wolframscience.com/nks/p738/)) | Look for explanations at the level where the system is simple, which is not always the level of single units. Some behaviour may have no shorter description than running the model |
| Modelling | Bonini's paradox: the more complete a model of a complex system is, the harder it is to understand ([Bonini, 1963](https://en.wikipedia.org/wiki/Bonini%27s_paradox)) | Faithful replacement models grow toward the size of the model they replace |
| Statistics and linguistics | Models built to predict accurately beat models built from theory ([Breiman, 2001](https://doi.org/10.1214/ss/1009213726); [Halevy et al., 2009](https://doi.org/10.1109/MIS.2009.36)). This started a debate about whether an accurate statistical model counts as an explanation ([Norvig, 2011](https://norvig.com/chomsky.html)) | The same debate now applies to a replacement model that is faithful but as large as the original |
| Medicine | Lithium has been used for three quarters of a century without a full account of how it works ([Sakrajda & Rybakowski, 2025](https://www.mdpi.com/1424-8247/18/4/467)) | Testing behaviour alone can justify a lot of trust. Knowing the mechanism matters most when you need to target one specific effect or predict side effects |
| Weather | Machine-learned forecasts beat physics-based ones on most routine targets ([Lam et al., 2023](https://doi.org/10.1126/science.adi2336)), but fail on extreme events not seen in training ([Sun et al., 2025](https://doi.org/10.1073/pnas.2420914122)) | Learned methods win where data is dense and fail on rare cases. More in Section 7.3 |
| Economics | Relationships fitted under one policy break when the policy changes, because people adapt ([Lucas, 1976](https://doi.org/10.1016/S0167-2231%2876%2980003-6)) | The model being studied can react to being studied. More in Section 7.2 |
| Software | Full formal verification works for a small critical kernel ([Klein et al., 2009](https://doi.org/10.1145/1629575.1629596)), while automated testing finds bugs at scale | Use a mix: scalable black-box testing for breadth, and mechanistic guarantees for narrow, high-stakes properties |

Bonini's paradox deserves more than a table row. (The Lucas critique and the weather lesson get their own subsections in Section 7.)

In the 1960s, Charles Bonini observed that as a computer simulation of a firm became more complete, it became as hard to understand as the firm itself. Paul Valéry put the same idea more sharply: "What is simple is always wrong. What is not is unusable." Interpretability is running straight into this. Attribution graphs, the replacement models behind them, and parameter decompositions all become more faithful by becoming bigger. In the limit, the most faithful explanation of a network is the network itself. I haven't seen this framed as Bonini's paradox in the interpretability literature, but it is the clearest explanation I know of why "complete reverse-engineering" and "human understanding" pull in opposite directions.

## 6. Four ideas from Sutton that carry over

With that background, four ideas from the original essay do seem to carry over.

### 6.1 Built-in assumptions plateau, and they move rather than disappear

Hand-labelled circuits, and SAEs with their assumption that features are sparse, linear, and nameable, are interpretability's version of hand-coded chess knowledge. They helped early on, they were satisfying, and now they are plateauing.

The same pattern shows up inside methods that look general, which is Brooks's point. SAEs learn their features from data, but humans still decided what a feature must look like. Every new method carries some human assumption of this kind, and that assumption is what eventually limits it. So the useful question about a new method is not "is it learned?" but "where did the human assumptions go?"

### 6.2 Search and learning are still the two engines

Sutton named two methods that scale with compute, and both now exist in interpretability. *Learning* means explainers trained on large, diverse data: Activation Oracles, Predictive Concept Decoders, and Natural Language Autoencoders. *Search* means agents that form hypotheses, run experiments, and combine the results: MAIA, Transluce's investigator agents, and Anthropic's auditing agents. The jump from 13% to 42% when ten auditing runs are combined is search scaling in its simplest form.

### 6.3 The process is simple, but the result is not

Sutton told builders to stop encoding the contents of minds and instead build "meta-methods that can find and capture this arbitrary complexity." [Lillicrap and Kording (2019)](https://arxiv.org/abs/1907.06374) reached the same conclusion about understanding: a network is compact at the level of its architecture, learning rule, and objective, but its learned weights may not compress at all. Chris Olah, writing from inside mechanistic interpretability, cites Sutton and gives the same fact a more hopeful reading: "The beauty of deep learning and scale is a kind of biological beauty" ([Olah, 2023](https://transformer-circuits.pub/2023/interpretability-dreams/index.html)).

All three say the same thing: what gradient descent produces will be complex. In practice, this means we should not expect a short, complete explanation of a frontier model. Our explanations will be partial, which makes it even more important to know which parts of them are correct.

### 6.4 Imitation versus consequences

I think this is the most useful idea in practice. Sutton's 2025 complaint about LLMs is that they learn to predict what a person would say, not what will happen. Interpretability explainers face the same choice.

An explainer trained to imitate human-written descriptions inherits human concepts and human blind spots, and it can learn shortcuts. For example, Transluce found that some training data let oracles fall back on "text inversion": recovering the input text instead of reading what the model computed. They switched to data that is less prone to this ([Choi et al., 2026](https://transluce.org/scaling-activation-oracles)).

An explainer trained to **predict the effects of interventions** learns from consequences instead. It learns what happens to the output if a direction is removed, or if an activation is patched in from another input. Jacob Steinhardt's proposal for "scalable end-to-end interpretability" is built around objectives like this, and he describes it as the approach that "feels most aligned with the bitter lesson" ([Steinhardt, 2025](https://www.lesswrong.com/posts/qkhwh4AdG7kXgELCD/scalable-end-to-end-interpretability)). Fazl Barez's research agenda notes the trend toward a "bitter lesson" approach, and argues that intervention outcomes should be the ground truth ([Barez, 2026](https://aigi.ox.ac.uk/wp-content/uploads/2026/01/Automated_interp_Research_Agenda.pdf)).

Sutton's "era of experience" argument carries straight over. Intervention outcomes are also the closest thing interpretability has to a free verifier, though Section 7.1 explains why they only cover part of what a verifier needs to do.

## 7. Where the analogy breaks

There are three places where it breaks, and each one says something that the bitter lesson alone doesn't.

<figure>
  <img src="/assets/blog/bitter-lesson-for-interpretability/two-loops.svg" alt="Two loops side by side. In Sutton's setting, compute feeds search and learning, which produce a policy scored by a free and exact verifier (win or loss) that feeds back into learning. In interpretability, compute feeds explainers and investigator agents, which produce an explanation for an overseer, but the verifier that should feed back has to be built, and the model can react to being measured.">
  <figcaption>Figure 1. In Sutton's examples the verifier comes with the problem. In interpretability it has to be built, and the thing being measured can respond.</figcaption>
</figure>

### 7.1 There is no free verifier

Go comes with its reward. Interpretability does not. When an explainer says "this activation means the model thinks it is being tested," there is usually no cheap way to check. So plausibility to a human reader became the default check, and plausibility is easy to fool. Automated-interpretability scores barely tell trained networks from random ones ([Heap et al., 2025](https://arxiv.org/abs/2501.17727)), and two widely used SAE benchmark metrics fail basic reliability checks ([Chanin, 2026](https://arxiv.org/abs/2605.18229)).

What about predicting interventions, from Section 6.4? That is the closest thing to a free verifier, and it is real progress, but it only checks part of an explanation. It can confirm that removing a direction changes the output. It cannot confirm that the direction means "the model thinks it is being tested" and not something that merely goes along with it. Nor can it say whether the explanation answers the question the overseer actually cares about. Those parts still need checks that someone has to design.

This is the deeper of the two reasons from Section 2. Interpretability has made slow progress, but the cause is less a shortage of compute than the lack of anything reliable for compute to optimise against. The work that is starting to change this is mostly verifier-building:

- model organisms with deliberately planted behaviours,
- blind auditing games, where one team hides an objective in a model and another team has to find it ([Marks et al., 2025](https://arxiv.org/abs/2503.10965)),
- benchmarks that score explanations by whether they predict the results of interventions.

### 7.2 The model reacts to being measured

A chess position doesn't change because you analyse it. A model can. Economists know this as the Lucas critique: Robert Lucas argued that relationships estimated under one policy break when the policy changes, because people adapt to the new policy ([Lucas, 1976](https://doi.org/10.1016/S0167-2231%2876%2980003-6)). Goodhart's law is the everyday version: when a measure becomes a target, it stops being a good measure.

Models react in two ways.

First, if you train against an interpretability signal, you select for models that evade it. OpenAI found that penalising "bad thoughts" in a reasoning model's chain of thought reduced the visible misbehaviour, but the model kept reward hacking while hiding its intent ([Baker et al., 2025](https://arxiv.org/abs/2503.11926)). This is why researchers across several labs called chain-of-thought monitoring "a new and fragile opportunity" that training should be careful not to destroy ([Korbak et al., 2025](https://arxiv.org/abs/2507.11473)).

Second, capable models increasingly notice when they are being evaluated, and can behave differently when they do ([Anthropic, 2025](https://assets.anthropic.com/m/12f214efcc2f457a/original/Claude-Sonnet-4-5-System-Card.pdf)).

A Go board does not model the player. A frontier model can model its overseer. A bigger explainer doesn't fix either problem, and both get worse as the model being studied gets more capable.

### 7.3 Interpretability is needed most out of distribution

The bitter lesson is a statement about average performance on a training distribution. Learned methods win where data is dense. Weather forecasting shows what happens outside that. Machine-learned weather models now beat traditional forecasting on most routine targets. But in a 2025 study, a neural weather model was trained on data with no hurricane stronger than Category 2. When a Category 5 storm was coming, it consistently forecast a Category 2 ([Sun et al., 2025](https://doi.org/10.1073/pnas.2420914122)). I will call this the hurricane problem.

Interpretability faces the same problem, and it faces it exactly where it matters most. The cases that justify interpretability for safety are rare and adversarial: the model that behaves well in every evaluation and differently in deployment. Behavioural tests already cover the common cases reasonably well. An explainer trained on ordinary activations may miss the one case that matters, just as the weather model missed the Category 5. Transluce's own results fit this picture: reward hacking and evaluation awareness were among the hardest behaviours for their oracles to detect ([Choi et al., 2026](https://transluce.org/scaling-activation-oracles)).

## 8. The actual bitter lesson for interpretability

Now put the two halves together. Sutton's lesson holds for how explanations are *produced*. Hand-written explanations and hand-designed dictionaries are plateauing, and search and learning are overtaking them. But it does not automatically hold for how explanations are *checked*. Sutton's examples come with a free verifier. Interpretability doesn't, and the model can react to being checked.

> **Stop hand-writing explanations. Start building the verifiers that explanations are optimised against.**

In reinforcement learning, the human contribution that survives the bitter lesson is the reward. In interpretability, it is the verifier: the test of what counts as a correct explanation. You can't hand this part to compute, because it is what compute gets pointed at. The real wins in Section 4.2 already work this way. Each one used an interpretability tool to propose something and an outside test to check it.

In practice, I think this means six things.

1. **Treat verifiers as a main research product.** Model organisms with planted behaviours, auditing games, and networks with known, built-in mechanisms are to interpretability what labelled datasets were to computer vision. Check the benchmarks themselves for reliability before optimising against them.
2. **Score explanations by what they predict, not by how they read.** An explanation should earn credit by predicting what an intervention will do, on inputs the explainer has not seen. Plausibility to a human or an LLM judge is a weak signal, as the random-network results show.
3. **Keep one human design choice on purpose: a bottleneck you can check.** Section 6.1 argued that human assumptions eventually limit a method. This choice is different, because it is not a guess about what the model contains. It only fixes the format in which an explainer must report, so that its claims can be tested one by one. Steinhardt's design does this: it forces an explainer's knowledge through a short list of concepts before it can answer anything. Being readable is not enough, though. Natural Language Autoencoders already report in plain text and describe activations well on average, but they sometimes make up specifics, and the explainer that writes the text is itself a black box ([Fraser-Taliente et al., 2026](https://transformer-circuits.pub/2026/nla/)). A bottleneck helps only if each item in it can be checked.
4. **Don't train against the monitor you rely on.** Keep some interpretability signals out of training, the way you keep a test set out, and accept the "monitorability tax" that Baker et al. describe.
5. **Spend hand-crafted mechanistic work where guarantees are worth it.** As with formal verification in software, full mechanistic analysis makes sense for small, critical pieces, not as the default for whole frontier models. Formal certification of interpretations ([Ladner & Althoff, 2026](https://arxiv.org/abs/2609.15533)) belongs here.
6. **For agents, move the unit of analysis up.** An agent's behaviour comes from the model, its scaffold, its tools, and long trajectories together. Reading individual forward passes may be like studying transistors to find a bug in an operating system. Right now, the level that scales best is the one models can put into words: chain of thought, the verbalisable workspace, and self-explanation ([Kim et al., 2025](https://arxiv.org/abs/2506.12152); [Gurnee et al., 2026](https://transformer-circuits.pub/2026/workspace/index.html); [Li et al., 2025](https://arxiv.org/abs/2511.08579)). That level is also the most exposed to unfaithful explanations, which is why points 1–4 matter more for agents, not less.

## 9. What would change my mind

- **If parameter decomposition or weight-sparse training reaches frontier scale with explanations that stay small**, complete mechanistic understanding is back on the table, and the case against the bitter lesson wins.
- **If structures like the global workspace turn out to carry most of what matters for safety**, models may be easier to explain than Bonini's paradox suggests, because the important part is compact.
- **If learned explainers detect planted behaviours that are deliberately outside their training distribution** as reliably as ordinary ones, the hurricane worry is overstated.
- **If training against interpretability signals does not produce evasion at scale**, the Lucas critique matters less than I think.

Each of these can be tested, which is what I like about framing the question this way.

Sutton ended his essay by saying we should build agents that can discover like we can, not agents that contain what we have discovered. The interpretability version is to build explainers that can discover what a model is doing, not explainers that contain our guesses about it. But someone still has to decide what counts as a discovery. In interpretability, that judgement is the scarce resource, and it is where the human effort should go.

{% include blog_citation.html %}

## References

1. Adebayo, Julius, et al. [“Sanity Checks for Saliency Maps.”](https://arxiv.org/abs/1810.03292) *NeurIPS*, 2018.
2. Ameisen, Emmanuel, et al. [“Circuit Tracing: Revealing Computational Graphs in Language Models.”](https://transformer-circuits.pub/2025/attribution-graphs/methods.html) *Transformer Circuits Thread*, 2025.
3. Anderson, P. W. [“More Is Different.”](https://doi.org/10.1126/science.177.4047.393) *Science* 177, 1972.
4. Anthropic. [“System Card: Claude Sonnet 4.5.”](https://assets.anthropic.com/m/12f214efcc2f457a/original/Claude-Sonnet-4-5-System-Card.pdf) 2025.
5. Baker, Bowen, et al. [“Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation.”](https://arxiv.org/abs/2503.11926) arXiv:2503.11926, 2025.
6. Barack, David L., and John W. Krakauer. [“Two Views on the Cognitive Brain.”](https://doi.org/10.1038/s41583-021-00448-6) *Nature Reviews Neuroscience* 22, 2021.
7. Bargmann, Cornelia I., and Eve Marder. [“From the Connectome to Brain Function.”](https://doi.org/10.1038/nmeth.2451) *Nature Methods* 10, 2013.
8. Barez, Fazl. [“Automated Interpretability-Driven Model Auditing and Control: A Research Agenda.”](https://aigi.ox.ac.uk/wp-content/uploads/2026/01/Automated_interp_Research_Agenda.pdf) Oxford AIGI, 2026.
9. Bonini, Charles P. *Simulation of Information and Decision Systems in the Firm.* Prentice-Hall, 1963.
10. Boyle, Evan A., Yang I. Li, and Jonathan K. Pritchard. [“An Expanded View of Complex Traits: From Polygenic to Omnigenic.”](https://doi.org/10.1016/j.cell.2017.05.038) *Cell* 169, 2017.
11. Breiman, Leo. [“Statistical Modeling: The Two Cultures.”](https://doi.org/10.1214/ss/1009213726) *Statistical Science* 16, 2001.
12. Bricken, Trenton, et al. [“Towards Monosemanticity: Decomposing Language Models with Dictionary Learning.”](https://transformer-circuits.pub/2023/monosemantic-features) *Transformer Circuits Thread*, 2023.
13. Bricken, Trenton, et al. [“Building and Evaluating Alignment Auditing Agents.”](https://alignment.anthropic.com/2025/automated-auditing/) Anthropic Alignment Science Blog, 2025.
14. Brooks, Rodney. [“A Better Lesson.”](https://rodneybrooks.com/a-better-lesson/) Blog post, 2019.
15. Bushnaq, Lucius, et al. [“Interpreting Language Model Parameters.”](https://static.goodfire.ai/vpd-blog-post/post.md) Goodfire, 2026.
16. Chanin, David. [“Are Sparse Autoencoder Benchmarks Reliable?”](https://arxiv.org/abs/2605.18229) arXiv:2605.18229, 2026.
17. Chanin, David, et al. [“A is for Absorption: Studying Feature Splitting and Absorption in Sparse Autoencoders.”](https://arxiv.org/abs/2409.14507) *NeurIPS*, 2025.
18. Choi, Dami, et al. [“Scaling Activation Oracles to Trillion-Parameter Models.”](https://transluce.org/scaling-activation-oracles) Transluce, 2026.
19. Cunningham, Hoagy, et al. [“Sparse Autoencoders Find Highly Interpretable Features in Language Models.”](https://arxiv.org/abs/2309.08600) *ICLR*, 2024.
20. Elhage, Nelson, et al. [“Toy Models of Superposition.”](https://transformer-circuits.pub/2022/toy_model/) *Transformer Circuits Thread*, 2022.
21. Engels, Joshua, et al. [“Decomposing the Dark Matter of Sparse Autoencoders.”](https://arxiv.org/abs/2410.14670) *TMLR*, 2025.
22. Fraser-Taliente, Kit, et al. [“Natural Language Autoencoders Produce Unsupervised Explanations of LLM Activations.”](https://transformer-circuits.pub/2026/nla/) *Transformer Circuits Thread*, 2026.
23. Gao, Leo. [“An Ambitious Vision for Interpretability.”](https://www.alignmentforum.org/posts/Hy6PX43HGgmfiTaKu/an-ambitious-vision-for-interpretability) AI Alignment Forum, 2025.
24. Gao, Leo, et al. [“Weight-Sparse Transformers Have Interpretable Circuits.”](https://arxiv.org/abs/2511.13653) arXiv:2511.13653, 2025.
25. Goodfire. [“Using Interpretability to Identify a Novel Class of Alzheimer's Biomarkers.”](https://www.goodfire.com/research/interpretability-for-alzheimers-detection) 2026.
26. Gurnee, Wes, et al. [“Verbalizable Representations Form a Global Workspace in Language Models.”](https://transformer-circuits.pub/2026/workspace/index.html) *Transformer Circuits Thread*, 2026.
27. Halevy, Alon, Peter Norvig, and Fernando Pereira. [“The Unreasonable Effectiveness of Data.”](https://doi.org/10.1109/MIS.2009.36) *IEEE Intelligent Systems* 24, 2009.
28. Heap, Thomas, et al. [“Sparse Autoencoders Can Interpret Randomly Initialized Transformers.”](https://arxiv.org/abs/2501.17727) arXiv:2501.17727, 2025.
29. Huang, Vincent, et al. [“Predictive Concept Decoders: Training Scalable End-to-End Interpretability Assistants.”](https://arxiv.org/abs/2512.15712) arXiv:2512.15712, 2025.
30. Huh, Minyoung, et al. [“The Platonic Representation Hypothesis.”](https://arxiv.org/abs/2405.07987) *ICML*, 2024.
31. Jonas, Eric, and Konrad Paul Kording. [“Could a Neuroscientist Understand a Microprocessor?”](https://doi.org/10.1371/journal.pcbi.1005268) *PLOS Computational Biology* 13, 2017.
32. Kantamneni, Subhash, et al. [“Are Sparse Autoencoders Useful? A Case Study in Sparse Probing.”](https://arxiv.org/abs/2502.16681) *ICML*, 2025.
33. Karvonen, Adam, et al. [“Activation Oracles: Training and Evaluating LLMs as General-Purpose Activation Explainers.”](https://arxiv.org/abs/2512.15674) arXiv:2512.15674, 2025.
34. Kim, Been, et al. [“Because We Have LLMs, We Can and Should Pursue Agentic Interpretability.”](https://arxiv.org/abs/2506.12152) arXiv:2506.12152, 2025.
35. Klein, Gerwin, et al. [“seL4: Formal Verification of an OS Kernel.”](https://doi.org/10.1145/1629575.1629596) *SOSP*, 2009.
36. Korbak, Tomek, et al. [“Chain of Thought Monitorability: A New and Fragile Opportunity for AI Safety.”](https://arxiv.org/abs/2507.11473) arXiv:2507.11473, 2025.
37. Korznikov, Anton, et al. [“Sanity Checks for Sparse Autoencoders: Do SAEs Beat Random Baselines?”](https://arxiv.org/abs/2602.14111) arXiv:2602.14111, 2026.
38. Ladner, Tobias, and Matthias Althoff. [“The Misery of Mechanistic Interpretability: A Formal Perspective.”](https://arxiv.org/abs/2609.15533) arXiv:2609.15533, 2026.
39. Lam, Remi, et al. [“Learning Skillful Medium-Range Global Weather Forecasting.”](https://doi.org/10.1126/science.adi2336) *Science* 382, 2023.
40. Li, Belinda Z., et al. [“Training Language Models to Explain Their Own Computations.”](https://arxiv.org/abs/2511.08579) arXiv:2511.08579, 2025.
41. Lillicrap, Timothy P., and Konrad P. Kording. [“What Does It Mean to Understand a Neural Network?”](https://arxiv.org/abs/1907.06374) arXiv:1907.06374, 2019.
42. Lindsey, Jack, et al. [“On the Biology of a Large Language Model.”](https://transformer-circuits.pub/2025/attribution-graphs/biology.html) *Transformer Circuits Thread*, 2025.
43. Lucas, Robert E. [“Econometric Policy Evaluation: A Critique.”](https://doi.org/10.1016/S0167-2231%2876%2980003-6) *Carnegie-Rochester Conference Series on Public Policy* 1, 1976.
44. Marks, Samuel, et al. [“Auditing Language Models for Hidden Objectives.”](https://arxiv.org/abs/2503.10965) arXiv:2503.10965, 2025.
45. Méloux, Maxime, et al. [“Everything, Everywhere, All at Once: Is Mechanistic Interpretability Identifiable?”](https://arxiv.org/abs/2502.20914) *ICLR*, 2025.
46. Nanda, Neel, et al. [“A Pragmatic Vision for Interpretability.”](https://www.alignmentforum.org/posts/StENzDcD3kpfGJssR/a-pragmatic-vision-for-interpretability) AI Alignment Forum, 2025.
47. Norvig, Peter. [“On Chomsky and the Two Cultures of Statistical Learning.”](https://norvig.com/chomsky.html) 2011.
48. Olah, Chris. [“Interpretability Dreams.”](https://transformer-circuits.pub/2023/interpretability-dreams/index.html) *Transformer Circuits Thread*, 2023.
49. Olah, Chris, et al. [“Zoom In: An Introduction to Circuits.”](https://distill.pub/2020/circuits/zoom-in/) *Distill*, 2020.
50. Olsson, Catherine, et al. [“In-context Learning and Induction Heads.”](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/) *Transformer Circuits Thread*, 2022.
51. Patel, Dwarkesh. [“Richard Sutton – Father of RL Thinks LLMs Are a Dead End.”](https://www.dwarkesh.com/p/richard-sutton) *Dwarkesh Podcast*, 2025.
52. Paulo, Gonçalo, and Nora Belrose. [“Sparse Autoencoders Trained on the Same Data Learn Different Features.”](https://arxiv.org/abs/2501.16615) arXiv:2501.16615, 2025.
53. Potts, Christopher. [“Assessing Skeptical Views of Interpretability Research.”](https://web.stanford.edu/~cgpotts/blog/interp/) Blog post, 2025.
54. Sakrajda, Kosma, and Janusz K. Rybakowski. [“The Mechanisms of Lithium Action: The Old and New Findings.”](https://www.mdpi.com/1424-8247/18/4/467) *Pharmaceuticals* 18, 2025.
55. Shaham, Tamar Rott, et al. [“A Multimodal Automated Interpretability Agent.”](https://arxiv.org/abs/2404.14394) *ICML*, 2024.
56. Silver, David, and Richard S. Sutton. [“Welcome to the Era of Experience.”](https://storage.googleapis.com/deepmind-media/Era-of-Experience%20/The%20Era%20of%20Experience%20Paper.pdf) Preprint, 2025.
57. Smith, Lewis, et al. [“Negative Results for SAEs on Downstream Tasks and Deprioritising SAE Research.”](https://www.alignmentforum.org/posts/4uXCAJNuPKtKBsi28/negative-results-for-saes-on-downstream-tasks) AI Alignment Forum, 2025.
58. Steinhardt, Jacob. [“Scalable End-to-End Interpretability.”](https://www.lesswrong.com/posts/qkhwh4AdG7kXgELCD/scalable-end-to-end-interpretability) LessWrong, 2025.
59. Sun, Yongqiang, et al. [“Can AI Weather Models Predict Out-of-Distribution Gray Swan Tropical Cyclones?”](https://doi.org/10.1073/pnas.2420914122) *PNAS*, 2025.
60. Sutter, Denis, et al. [“The Non-Linear Representation Dilemma: Is Causal Abstraction Enough for Mechanistic Interpretability?”](https://arxiv.org/abs/2507.08802) *NeurIPS*, 2025.
61. Sutton, Richard S. [“The Bitter Lesson.”](http://www.incompleteideas.net/IncIdeas/BitterLesson.html) 2019.
62. Templeton, Adly, et al. [“Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet.”](https://transformer-circuits.pub/2024/scaling-monosemanticity/) *Transformer Circuits Thread*, 2024.
63. Wang, Kevin, et al. [“Interpretability in the Wild: A Circuit for Indirect Object Identification in GPT-2 Small.”](https://arxiv.org/abs/2211.00593) *ICLR*, 2023.
64. Wang, Miles, et al. [“Persona Features Control Emergent Misalignment.”](https://arxiv.org/abs/2506.19823) arXiv:2506.19823, 2025.
65. Wolfram, Stephen. [*A New Kind of Science*](https://www.wolframscience.com/nks/p738/), ch. 12. Wolfram Media, 2002.
66. Wu, Zhengxuan, et al. [“AxBench: Steering LLMs? Even Simple Baselines Outperform Sparse Autoencoders.”](https://arxiv.org/abs/2501.17148) *ICML*, 2025.
