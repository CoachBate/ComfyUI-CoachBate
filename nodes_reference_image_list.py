from comfy_api.latest import io
from comfy_extras.nodes_edit_model import ReferenceMultiLatent


class CoachBateReferenceMultiLatentList(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        schema = ReferenceMultiLatent.define_schema()
        schema.node_id = "CoachBateReferenceMultiLatentList"
        schema.display_name = "CoachBate Set Reference Multi Latent (Image List)"
        schema.category = "CoachBate/conditioning"
        schema.description = (
            "Uses every image from each connected list or batch as a separate reference "
            "in one generation. References follow socket order, then list order. "
            "Connect the main image to image0 and the folder selection to image1."
        )
        schema.is_input_list = True
        return schema

    @classmethod
    def execute(cls, positive, resolution, negative=None, vae=None, images=None):
        references = {}
        for name in sorted(images or {}, key=lambda name: int(name.removeprefix("image"))):
            for image in images[name] or []:
                if image is None:
                    continue
                for index in range(image.shape[0]):
                    references[f"image{len(references)}"] = image[index:index + 1]

        return ReferenceMultiLatent.execute(
            positive=positive[0],
            resolution={name: value[0] for name, value in resolution.items()},
            negative=negative[0] if negative else None,
            vae=vae[0] if vae else None,
            images=references,
        )
