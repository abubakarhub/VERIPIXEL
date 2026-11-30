"""Built-in image provenance and the reproducible edits used by the sample gallery."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Edit:
    base: str
    kind: str
    roi: tuple[int, int, int, int]
    destination: tuple[int, int]
    donor: str | None = None
    brightness: int = 0


@dataclass(frozen=True)
class Sample:
    filename: str
    name: str
    description: str
    edit: Edit | None = None
    known_ai: bool = False

    @property
    def mask_filename(self):
        return f"{self.filename.rsplit('.', 1)[0]}-mask.png"


SAMPLES = {
    "rocket": Sample("rocket.jpg", "Launchpad at dusk", "Inspect the original Falcon 9 launch photo."),
    "landscape": Sample("landscape.png", "Alpine landscape", "A procedurally generated terrain control."),
    "facade": Sample("facade.png", "Repeating facade", "A generated control with rows of similar windows."),
    "rocket-copy": Sample(
        "rocket-copy.jpg", "Duplicated rocket", "The rocket on the right was copied from the same photo and darkened.",
        Edit("rocket", "copy-move", (279, 111, 94, 270), (467, 111), brightness=-32),
    ),
    "landscape-splice": Sample(
        "landscape-splice.jpg", "Rocket in the mountains",
        "A patch from the launch photograph was pasted into the alpine landscape.",
        Edit("landscape", "splice", (280, 116, 88, 265), (274, 117), donor="rocket"),
    ),
    "facade-brightness": Sample(
        "facade-brightness.jpg", "Brightened facade", "A rectangular patch of windows was deliberately brightened.",
        Edit("facade", "brightness", (234, 131, 180, 142), (234, 131), brightness=65),
    ),
    "ai-elevator-selfie": Sample(
        "ai-elevator-selfie.png", "Elevator mirror selfie",
        "An AI-generated phone photo of a fictional couple in an elevator.", known_ai=True,
    ),
    "ai-kitchen-cat": Sample(
        "ai-kitchen-cat.png", "Cat on a kitchen chair",
        "An AI-generated phone photo of a ginger cat in an everyday kitchen.", known_ai=True,
    ),
}


def reference(name, sample):
    edit = sample.edit
    if edit is None:
        return None
    details = {
        "kind": edit.kind,
        "description": sample.description,
        "original_url": f"/api/samples/{edit.base}",
        "mask_url": f"/api/samples/{name}/mask",
    }
    if edit.kind == "copy-move":
        _, _, width, height = edit.roi
        details["copy_regions"] = {"source": edit.roi, "destination": (*edit.destination, width, height)}
    return details
