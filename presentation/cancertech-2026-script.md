# Give every image a next step

English speaker script for the CancerTech RAKATHON 2026 Showcase, 4 November 2026. Target runtime is 6:30, including the pathology demo. Bracketed directions are stage cues.

## 0:00–1:30 | CLINICAL CHALLENGE

[Slide 1 — She came for screening.]

Imagine Anna.

At Rakathon, we asked how to help someone like her attend breast screening. That became MammoInvite, which we are now taking forward with VZP.

Imagine Anna makes an appointment and goes to screening. The mammogram shows something that needs a closer look. She has a biopsy.

And now she is waiting for an answer.

[Slide 2 — Show tissue, a glass slide, and a microscope.]

Follow her sample. In the lab, the tissue is cut into thin sections, stained, and mounted on glass slides. A pathologist examines them, decides whether more tests are needed, and writes a report.

Pathology capacity is already a bottleneck. More people coming to screening can mean more biopsies to review. Every case needs careful attention, and time pressure can make it easier to miss something.

Scanning the slides changes how a department can work. A colleague can review the same image remotely. Both can look at the same detail, mark a finding, or discuss a difficult case.

It also gives us a way to bring AI into that work.

## 1:30–3:00 | SOLUTION

[Slide 3 — RationAI ↔ AigoPath.]

What could AI do here? Start with a task a pathologist does repeatedly. Find cells. Count them. Measure a feature in the tissue.

At RationAI, our research group at Masaryk University, we already work with MMCI, IKEM, MUG, and other partners on advanced medical imaging research. In pathology, that includes developing methods to identify individual cell nuclei and studying how to make model outputs easier to interpret.

For that research to help in practice, clinicians need to see what a model found, compare it with the tissue, and show us what it missed.

AigoPath gives us the infrastructure to do that. Slides, annotations, and AI results can be reviewed together in the browser. That gives pathologists a way to use their expertise to improve the next version of a model.

The same infrastructure has to fit the department's existing systems and daily work. Once it is in place, the department can use it to evaluate the next tool, too.

## 3:00–4:30 | DEMO

[Open one prepared pathology case. Allow about 40 seconds total for visual actions.]

Here is a tissue slide in AigoPath.

[Open the slide and zoom from the whole sample to individual cells.]

A pathologist can mark a region they want to study.

[Add an annotation. Reveal the precomputed overlay labelled “Research demonstration.”]

Now we can see where the model found cell nuclei.

[Toggle the overlay and zoom into a prepared example.]

Look here. The pathologist can compare the result with the tissue and mark something the model missed.

[Mark the example and pause.]

That gives the research team a specific example to investigate. RationAI can use it to study what went wrong, and the next version can come back into the same workspace for review.

## 4:30–5:15 | IMPACT

[Slide 4 — Time and accuracy.]

Can the department review more cases in the time it has? Can a tool help catch errors? Does it introduce new ones?

We want to measure time and diagnostic quality together, on real tasks and across hospitals. For pathologists, the goal is more time for difficult assessments. For a patient like Anna, it is a timely answer she can rely on.

## 5:15–6:30 | WHAT’S NEXT

[Slide 5 — Show both names and website addresses.]

If you are a pathologist or work with another form of medical imaging, bring us a question from your practice. It might be a measurement that takes too long or a finding that is difficult to assess consistently. RationAI can work with you to turn that question into a research project.

We are also looking for a hospital to deploy AigoPath. We would start with a pathologist, someone from IT, and one workflow worth improving. Together, we can see how the infrastructure would fit, agree what success looks like, and define how to measure it.

[Return to the opening tissue image.]

We began with Anna waiting for an answer. We want to give the people who provide it more time for the decisions that need their expertise.

Thank you.

---

## Delivery and evidence notes

- Use five sparse slides and one continuous pathology demonstration. Give each slide one message. Keep feature lists and architecture details for discussion afterward.
- The script targets six and a half minutes with slide changes and approximately 40 seconds of visual-only demo actions. Rehearse with the actual material and adjust pauses to the speaker's pace.
- MammoInvite is only the opening hook. Do not show its planner, voice assistant, or booking flow in the demo.
- Anna is illustrative. The opening follows one possible screening pathway, not the typical outcome for all attendees. The user identifies VZP as the ongoing MammoInvite collaborator and pathology capacity as an existing bottleneck. The script gives no Czech staffing or error-rate estimate. Increased screening-related demand is a planning inference, not a quantified workload forecast.
- Workload wording links fatigue and time pressure to error risk; it does not assume that every increase in volume necessarily raises the error rate. Digitisation supports access, collaboration, and AI evaluation, but does not itself guarantee faster or more accurate diagnosis.
- RationAI and AigoPath have distinct roles within the connected research and infrastructure story. The script does not assert that they are one legal entity.
- Prepare a cell-nuclei overlay and a genuine example requiring review. Confirm that the selected AigoPath build supports the demonstrated viewing and annotation steps. The demo is a proposed sequence, not a claim that it was tested during script preparation.
- Use precomputed output openly. The demo does not show live inference, automatic retraining, or an already validated diagnostic use. Expert annotations can inform later research and evaluation.
- Impact statements describe aims and proposed evaluation. Greater throughput and fewer errors are research goals, not established outcomes of RationAI models or an AigoPath deployment. Compare assisted and unassisted assessments in a suitable evaluation, including errors introduced by the tools.
- AigoPath's website describes quality-system implementation and an IVDR certification pathway as work in progress. Agree intended use and applicable validation requirements with deployment partners.
- Event format: [CancerTech event brief](https://cncr.tech/events/cancertech-ai-against-cancer-2026/).
- Research examples: [RationAI](https://rationai.fi.muni.cz/).
- Infrastructure capabilities and regulatory roadmap: [AigoPath](https://aigopath.com/).
- Screening follow-up may include biopsy: [NHS — breast screening results](https://www.nhs.uk/tests-and-treatments/breast-screening-mammogram/your-results/).

- Workforce pressure and digital pathology opportunities (UK evidence): [Royal College of Pathologists — pathology workforce](https://www.rcpath.org/discover-pathology/public-affairs/the-pathology-workforce.html).
- Tissue preparation and examination: [Royal College of Pathologists — what is a biopsy?](https://www.rcpath.org/discover-pathology/news/fact-sheets/what-is-a-biopsy.html).
- Fatigue, time pressure, and error risk: [Royal College of Pathologists — best practice recommendations](https://www.rcpath.org/asset/DBBA61EA-D467-4771-AC8F3EDBF9C0B2E9/).
