# Sample images

**Rocket launch** is the public-domain SpaceX photograph of the Falcon 9 carrying DSCOVR at Cape Canaveral. The JPEG was copied byte-for-byte from the scikit-image data distribution. [Image provenance and public-domain notice](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.rocket).

**Landscape** and **Facade** are procedurally rendered original scenes. The facade supplies a clean control with regularly spaced windows. Rebuild both with `python -m backend.experiments.samples --seed 42 --out samples` from the project root. Synthetic benchmarks use fresh seeded procedural families. The launch photo is available for interactive analysis and is excluded from synthetic scores.

The gallery also includes three confirmed edits generated from those originals. The same command rebuilds these JPEGs and their binary masks using the existing simulator.

| Sample | Deliberate edit | White pixels in the mask |
| --- | --- | --- |
| Duplicated rocket | Copy a rocket patch to the right and reduce the pasted region's brightness by 32 levels | Copied region and duplicate |
| Rocket in the mountains | Paste a patch from the launch photo into the generated landscape | Pasted region |
| Brightened facade | Raise the brightness within a rectangle on the facade | Edited rectangle |

The edited samples are saved at JPEG quality 95. The masks describe the edit footprint. The detector's evidence score is an independent measurement. Use **Show known edit mask** in the analysis view to compare the reference with the detector overlays. The sample edits are excluded from benchmark results.

**Elevator mirror selfie** and **Cat on a kitchen chair** were created with the built-in image generation tool. The original PNGs retain their signed Content Credentials. The prompts asked for an ordinary phone selfie of a fictional couple in a worn steel elevator and a candid phone photo of a ginger cat beside a grocery bag in a kitchen. Both used everyday lighting and imperfect framing. The gallery labels their known origin. They are separate from the AI-origin benchmark.
