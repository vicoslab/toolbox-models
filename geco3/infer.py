import os
import site
import sys

if not (INSTALL_DIR := os.getenv("INSTALL_DIR")):
    raise ValueError("Model definition requires newer toolbox version")
site.addsitedir(INSTALL_DIR)

import modelargs
import torch
from geco import load_model
from inference import iter_source_masks, predict, render
from PIL import Image, ImageOps

args = modelargs.parse("./model.json")
if not (weights := args.get("weights")):
    raise ValueError("Missing weights")

torch.set_num_threads(4)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = load_model(weights, device)
model.eval()


def load(image):
    return ImageOps.exif_transpose(Image.open(image))


if __name__ == "__main__":
    image = load(sys.argv[1])
    drawn_boxes = [[100, 100, 200, 200]]

    result = predict(image, drawn_boxes, True)
    obj, text = render(result, 0.5, True, True)
    if obj and (img := obj.get("image")):
        img.save("result.png")
    print(text)
else:
    import base64
    import json
    from io import BytesIO
    from uuid import uuid4

    import numpy as np
    from flask import request
    from label_studio_ml.api import init_app
    from label_studio_ml.model import LabelStudioMLBase
    from label_studio_ml.response import ModelResponse
    from label_studio_sdk.converter import brush

    class GeCo3(LabelStudioMLBase):
        def get_results(
            self, masks, probs, width, height, from_name, to_name, labels, extra
        ):
            results = []
            total_prob = 0
            for mask, prob in zip(masks, probs):
                # converting the mask from the model to RLE format which is usable in Label Studio
                mask = mask * 255
                rle = brush.mask2rle(mask)
                total_prob += prob
                results.append(
                    {
                        "id": str(uuid4())[:8],
                        "from_name": from_name,
                        "to_name": to_name,
                        "original_width": width,
                        "original_height": height,
                        "image_rotation": 0,
                        "value": {
                            "format": "rle",
                            "rle": rle,
                            "labels": labels,
                        },
                        "origin": "prediction",
                        "score": float(prob),
                        "type": "brushlabels",
                        "readonly": False,
                        **extra,
                    }
                )

            return [
                {
                    "result": results,
                    "model_version": "GeCo3",
                    "score": total_prob / max(len(results), 1),
                }
            ]

        def predict(
            self, tasks: list[dict], context: dict | None = None, **kwargs
        ) -> ModelResponse:
            """Returns the predicted mask for a smart bbox that has been placed."""

            from_name, to_name, value = self.get_first_tag_occurence("Labels", "Image")

            if not context or not (regions := context.get("regions")):
                # if there is no context, no interaction has happened yet
                return ModelResponse(predictions=[])
            if any(region["type"] != "rectangleregion" for region in regions):
                return ModelResponse(predictions=[])

            image_path = tasks[0]["data"][value]
            extra = {}
            if type(image_path) == list:
                idx = regions[0]["item_index"]
                if any(region["item_index"] != idx for region in regions):
                    return ModelResponse(predictions=[])
                image_path = image_path[idx]
                extra["item_index"] = idx
            image = load(self.get_local_path(image_path, task_id=tasks[0]["id"]))

            image_width, image_height = image.size
            print(image_width, image_height, flush=True)

            exemplars = []
            for region in regions:
                x, y, box_width, box_height = [
                    region[k] / 100 for k in ["x", "y", "width", "height"]
                ]
                # geco3 expects topleft and bottomright corners in absolute
                exemplars.append(
                    [
                        x * image_width,
                        y * image_height,
                        (x + box_width) * image_width,
                        (y + box_height) * image_height,
                    ]
                )

            result = predict(model, image, text="", exemplars=exemplars)

            scores = []
            masks = []
            for score, (_, [x1, y1, x2, y2], mask) in zip(
                result["scores"],
                iter_source_masks(
                    torch.from_numpy(result["mask_logits"]),
                    result["ids"],
                    *image.size,
                ),
            ):
                if score > 0.1:  # scores lower than this are unreliable
                    scores.append(score)
                    masks.append(
                        np.pad(
                            np.array(mask),
                            [(y1, image_height - y2), (x1, image_width - x2)],
                        )
                    )

            predictions = self.get_results(
                masks=masks,
                probs=scores,
                width=image_width,
                height=image_height,
                from_name=from_name,
                to_name=to_name,
                labels=context["labels"],
                extra=extra,
            )

            return ModelResponse(predictions=predictions)

    app = init_app(model_class=GeCo3)

    def encode(pil_img):
        buff = BytesIO()
        pil_img.save(buff, format="WebP")
        return base64.b64encode(buff.getvalue()).decode("utf-8")

    @app.route("/infer", methods=["POST"])
    def index():
        if "image" not in request.files or "boxes" not in request.form:
            return {"boxes": [], "masks": [], "scores": []}

        image = load(request.files["image"])
        image_width, image_height = image.size

        exemplars = [
            [
                x * image_width,
                y * image_height,
                (x + box_width) * image_width,
                (y + box_height) * image_height,
            ]
            for (x, y, box_width, box_height) in json.loads(request.form["boxes"])
        ]

        result = predict(model, image, "", exemplars)

        boxes = []
        masks = []
        image = result["image"].copy()
        for _, bounds, mask in iter_source_masks(
            torch.from_numpy(result["mask_logits"]),
            result["ids"],
            *image.size,
        ):
            x1, y1, x2, y2 = map(int, bounds)
            boxes.append(
                [
                    x1 / image_width,
                    y1 / image_height,
                    (x2 - x1) / image_width,
                    (y2 - y1) / image_height,
                ]
            )
            masks.append(mask.convert("L"))

        return {
            "boxes": boxes,
            "masks": list(map(encode, masks)),
            "scores": result["scores"].tolist()[: len(masks)],
        }
