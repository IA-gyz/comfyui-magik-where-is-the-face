"""
Synthetic-detector tests for Magik Where Is The Face.

These tests exercise the node without ComfyUI or real YOLO models by
substituting detectors that mimic the Impact Subpack BBOX_DETECTOR contract:

    detect(image, threshold, dilation, crop_factor, drop_size=1, detailer_hook=None)
        -> ((height, width), [SEG-like items exposing .bbox (XYXY pixel
            coordinates in the image handed to detect) and .confidence])

Run from the pack directory with the Python standard library only:

    python -m unittest discover -s tests -v

(`python -m pytest tests` also works where pytest is installed.)
Requires torch, which every ComfyUI environment provides.
"""

import importlib.util
import json
import sys
import unittest
from collections import namedtuple
from pathlib import Path

import torch

PACK_ROOT = Path(__file__).resolve().parents[1]


def _load_module(name, filename, package_dir=None):
    spec = importlib.util.spec_from_file_location(
        name, str(PACK_ROOT / filename),
        submodule_search_locations=[str(package_dir)] if package_dir else None)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


impl = _load_module("witz_impl_under_test", "magik_where_is_the_face.py")
pkg = _load_module("witz_pkg_under_test", "__init__.py", package_dir=PACK_ROOT)

MagikWhereIsTheFace = pkg.NODE_CLASS_MAPPINGS["MagikWhereIsTheFace"]

# Mirrors Impact Subpack's SEG namedtuple field order (subcore.py).
FakeSEG = namedtuple(
    "FakeSEG",
    ["cropped_image", "cropped_mask", "confidence", "crop_region",
     "bbox", "label", "control_net_wrapper"])


class FakeDetector:
    """Stand-in for Impact Subpack's UltraBBoxDetector.

    boxes_fn(shape, call_index) returns [(bbox, confidence), ...] where bbox
    is XYXY in the coordinate system of the image passed to detect().
    Every call is recorded so tests can assert wiring (thresholds, dilation,
    crop factor, drop_size, crop shapes).
    """

    def __init__(self, boxes_fn):
        self.boxes_fn = boxes_fn
        self.calls = []

    def detect(self, image, threshold, dilation, crop_factor, drop_size=1,
               detailer_hook=None):
        self.calls.append({
            "shape": tuple(int(v) for v in image.shape),
            "threshold": threshold,
            "dilation": dilation,
            "crop_factor": crop_factor,
            "drop_size": drop_size,
        })
        height, width = int(image.shape[1]), int(image.shape[2])
        items = [FakeSEG(None, None, float(conf), None, tuple(bbox), 0, None)
                 for bbox, conf in self.boxes_fn((height, width), len(self.calls) - 1)]
        return (height, width), items


def image_of(height=100, width=100, value=0.5, batch=1, channels=3):
    return torch.full((batch, height, width, channels), value, dtype=torch.float32)


class TestPureHelpers(unittest.TestCase):

    def test_clipped_box_passes_through_inside_bounds(self):
        self.assertEqual(impl.clipped_box((10, 20, 30, 40), 100, 100),
                         (10, 20, 30, 40))

    def test_clipped_box_clips_to_bounds(self):
        self.assertEqual(impl.clipped_box((-20, -10, 150, 250), 200, 200),
                         (0, 0, 150, 200))

    def test_clipped_box_degenerate_returns_none(self):
        self.assertIsNone(impl.clipped_box((50, 50, 50, 60), 100, 100))
        self.assertIsNone(impl.clipped_box((50, 50, 60, 50), 100, 100))

    def test_clipped_box_out_of_frame_returns_none(self):
        # Boxes entirely outside the frame collapse after clipping.
        self.assertIsNone(impl.clipped_box((150, 10, 300, 40), 100, 100))
        self.assertIsNone(impl.clipped_box((-300, -40, -150, -10), 100, 100))

    def test_clipped_box_rejects_invalid_values(self):
        for bad in [(float("nan"), 0, 10, 10), (0, float("inf"), 10, 10),
                    (0, 0, 10), (0, 0, 10, 10, 10)]:
            with self.assertRaises(ValueError):
                impl.clipped_box(bad, 100, 100)

    def test_quadrants_one_per_region(self):
        self.assertEqual(impl.quadrants_for_box((10, 10, 30, 30), 100, 100), [1])
        self.assertEqual(impl.quadrants_for_box((60, 10, 90, 40), 100, 100), [2])
        self.assertEqual(impl.quadrants_for_box((60, 60, 90, 90), 100, 100), [3])
        self.assertEqual(impl.quadrants_for_box((10, 60, 40, 90), 100, 100), [4])

    def test_quadrants_center_crossing_hits_all_four(self):
        self.assertEqual(impl.quadrants_for_box((40, 40, 60, 60), 100, 100),
                         [1, 2, 3, 4])

    def test_quadrants_midline_touch_does_not_count_other_side(self):
        self.assertEqual(impl.quadrants_for_box((0, 0, 50, 50), 100, 100), [1])
        self.assertEqual(impl.quadrants_for_box((50, 0, 100, 50), 100, 100), [2])
        self.assertEqual(impl.quadrants_for_box((0, 50, 50, 100), 100, 100), [4])

    def test_quadrants_odd_dimensions(self):
        # 101x101: midlines at 50.5; a box straddling both hits all four.
        self.assertEqual(impl.quadrants_for_box((40, 40, 61, 61), 101, 101),
                         [1, 2, 3, 4])
        # A box ending at 50 stays left of the 50.5 midline.
        self.assertEqual(impl.quadrants_for_box((0, 0, 50, 50), 101, 101), [1])

    def test_quadrants_zero_area_and_outside(self):
        self.assertEqual(impl.quadrants_for_box((50, 10, 50, 40), 100, 100), [])
        self.assertEqual(impl.quadrants_for_box((200, 200, 300, 300), 100, 100), [])


class TestRegistrationAndContract(unittest.TestCase):

    def test_package_exports_single_node(self):
        self.assertEqual(list(pkg.NODE_CLASS_MAPPINGS), ["MagikWhereIsTheFace"])
        self.assertEqual(pkg.NODE_DISPLAY_NAME_MAPPINGS["MagikWhereIsTheFace"],
                         "Magik Where Is The Face")
        self.assertIs(pkg.NODE_CLASS_MAPPINGS["MagikWhereIsTheFace"],
                      MagikWhereIsTheFace)

    def test_metadata(self):
        self.assertEqual(MagikWhereIsTheFace.RETURN_TYPES,
                         ("INT", "STRING", "IMAGE"))
        self.assertEqual(MagikWhereIsTheFace.RETURN_NAMES,
                         ("quadrants", "details_json", "preview"))
        self.assertEqual(MagikWhereIsTheFace.OUTPUT_IS_LIST, (True, False, False))
        self.assertEqual(MagikWhereIsTheFace.FUNCTION, "locate")
        self.assertEqual(MagikWhereIsTheFace.CATEGORY, "Magik/Detection")

    def test_input_types(self):
        spec = MagikWhereIsTheFace.INPUT_TYPES()
        self.assertEqual(set(spec), {"required"})
        required = spec["required"]
        self.assertEqual(set(required), {"image", "female_body_detector",
                                         "face_detector", "body_threshold",
                                         "face_threshold", "body_min_size",
                                         "face_min_size"})
        self.assertEqual(required["image"][0], "IMAGE")
        self.assertEqual(required["female_body_detector"][0], "BBOX_DETECTOR")
        self.assertEqual(required["face_detector"][0], "BBOX_DETECTOR")
        for name, default in (("body_threshold", 0.5), ("face_threshold", 0.5)):
            options = required[name][1]
            self.assertEqual((options["default"], options["min"], options["max"]),
                             (default, 0.0, 1.0))
        self.assertEqual(required["body_min_size"][1]["default"], 10)
        self.assertEqual(required["face_min_size"][1]["default"], 2)


class TestLocateSynthetic(unittest.TestCase):

    def setUp(self):
        self.node = MagikWhereIsTheFace()

    def test_single_face_coordinate_translation(self):
        body = FakeDetector(lambda shape, i: [((50, 50, 150, 150), 0.9)])
        face = FakeDetector(lambda shape, i: [((10, 10, 30, 30), 0.8)])
        quadrants, details_json, preview = self.node.locate(
            image_of(200, 200), body, face)
        # Face at local (10,10,30,30) inside crop at (50,50) -> global
        # (60,60,80,80); on a 200x200 image that is top-left only.
        self.assertEqual(quadrants, [1])
        self.assertIsInstance(quadrants, list)
        self.assertTrue(all(isinstance(q, int) for q in quadrants))
        details = json.loads(details_json)
        self.assertEqual(details["quadrants"], [1])
        record = details["images"][0]
        self.assertEqual(record["image_index"], 0)
        self.assertEqual(record["quadrants"], [1])
        self.assertEqual(record["female_body_boxes"], [[50, 50, 150, 150]])
        self.assertEqual(len(record["faces"]), 1)
        face_record = record["faces"][0]
        self.assertEqual(face_record["bbox"], [60.0, 60.0, 80.0, 80.0])
        self.assertAlmostEqual(face_record["confidence"], 0.8)
        self.assertEqual(face_record["body_index"], 0)
        self.assertEqual(face_record["quadrants"], [1])
        # Detector wiring: full frame for the person pass, exact crop for faces.
        self.assertEqual(body.calls[0]["shape"], (1, 200, 200, 3))
        self.assertEqual(face.calls[0]["shape"], (1, 100, 100, 3))
        self.assertEqual(preview.shape, (1, 200, 200, 3))

    def test_detector_parameter_wiring(self):
        body = FakeDetector(lambda shape, i: [])
        face = FakeDetector(lambda shape, i: [])
        self.node.locate(image_of(64, 64), body, face,
                         body_threshold=0.25, face_threshold=0.75,
                         body_min_size=32, face_min_size=4)
        call = body.calls[0]
        self.assertEqual(call["threshold"], 0.25)
        self.assertEqual(call["dilation"], 0)
        self.assertEqual(call["crop_factor"], 1.0)
        self.assertEqual(call["drop_size"], 32)
        self.assertEqual(face.calls, [])  # no bodies -> face pass skipped

    def test_outward_rounding_of_person_box(self):
        body = FakeDetector(lambda shape, i: [((50.2, 50.7, 150.9, 149.3), 0.9)])
        face = FakeDetector(lambda shape, i: [((0, 0, 5, 5), 0.7)])
        quadrants, details_json, preview = self.node.locate(
            image_of(200, 200), body, face)
        record = json.loads(details_json)["images"][0]
        # floor/ceil keeps the whole detected person.
        self.assertEqual(record["female_body_boxes"], [[50, 50, 151, 150]])
        self.assertEqual(face.calls[0]["shape"], (1, 100, 101, 3))
        self.assertEqual(record["faces"][0]["bbox"], [50.0, 50.0, 55.0, 55.0])
        self.assertEqual(quadrants, [1])

    def test_person_box_clipped_to_image(self):
        body = FakeDetector(lambda shape, i: [((-20, -10, 150, 250), 0.9)])
        face = FakeDetector(lambda shape, i: [((10, 20, 30, 40), 0.8)])
        quadrants, details_json, preview = self.node.locate(
            image_of(200, 200), body, face)
        record = json.loads(details_json)["images"][0]
        self.assertEqual(record["female_body_boxes"], [[0, 0, 150, 200]])
        self.assertEqual(face.calls[0]["shape"], (1, 200, 150, 3))
        self.assertEqual(record["faces"][0]["bbox"], [10.0, 20.0, 30.0, 40.0])
        self.assertEqual(quadrants, [1])

    def test_face_box_clipped_to_crop(self):
        body = FakeDetector(lambda shape, i: [((50, 50, 150, 150), 0.9)])
        face = FakeDetector(lambda shape, i: [((90, 90, 200, 200), 0.8)])
        quadrants, details_json, preview = self.node.locate(
            image_of(200, 200), body, face)
        record = json.loads(details_json)["images"][0]
        self.assertEqual(record["faces"][0]["bbox"],
                         [140.0, 140.0, 150.0, 150.0])
        self.assertEqual(record["faces"][0]["quadrants"], [3])
        self.assertEqual(quadrants, [3])

    def test_degenerate_face_dropped(self):
        body = FakeDetector(lambda shape, i: [((50, 50, 150, 150), 0.9)])
        face = FakeDetector(lambda shape, i: [((10, 10, 10, 50), 0.8)])
        quadrants, details_json, preview = self.node.locate(
            image_of(200, 200), body, face)
        record = json.loads(details_json)["images"][0]
        self.assertEqual(record["faces"], [])
        self.assertEqual(quadrants, [])

    def test_invalid_detector_bbox_raises(self):
        body = FakeDetector(lambda shape, i: [((50, 50, 150, 150), 0.9)])
        face = FakeDetector(lambda shape, i: [((float("nan"), 0, 10, 10), 0.8)])
        with self.assertRaises(ValueError):
            self.node.locate(image_of(200, 200), body, face)

    def test_multiple_bodies(self):
        body = FakeDetector(lambda shape, i: [((10, 10, 60, 60), 0.9),
                                              ((140, 140, 190, 190), 0.8)])
        face = FakeDetector(lambda shape, i: [((10, 10, 30, 30), 0.7)])
        quadrants, details_json, preview = self.node.locate(
            image_of(200, 200), body, face)
        record = json.loads(details_json)["images"][0]
        self.assertEqual(record["female_body_boxes"],
                         [[10, 10, 60, 60], [140, 140, 190, 190]])
        self.assertEqual([f["body_index"] for f in record["faces"]], [0, 1])
        self.assertEqual(record["faces"][0]["bbox"], [20.0, 20.0, 40.0, 40.0])
        self.assertEqual(record["faces"][1]["bbox"], [150.0, 150.0, 170.0, 170.0])
        self.assertEqual(quadrants, [1, 3])
        self.assertEqual(len(face.calls), 2)
        self.assertEqual(face.calls[0]["shape"], (1, 50, 50, 3))
        self.assertEqual(face.calls[1]["shape"], (1, 50, 50, 3))

    def test_no_detections(self):
        body = FakeDetector(lambda shape, i: [])
        face = FakeDetector(lambda shape, i: [((0, 0, 5, 5), 0.9)])
        quadrants, details_json, preview = self.node.locate(
            image_of(64, 64), body, face)
        self.assertEqual(quadrants, [])
        details = json.loads(details_json)
        self.assertEqual(details["quadrants"], [])
        self.assertEqual(details["images"],
                         [{"image_index": 0, "quadrants": [],
                           "female_body_boxes": [], "faces": []}])
        self.assertEqual(face.calls, [])
        self.assertEqual(preview.shape, (1, 64, 64, 3))

    def test_duplicate_faces_stay_unique_in_quadrants(self):
        # Documented behavior: with overlapping/identical person boxes a face
        # can be detected more than once; quadrants remain unique.
        body = FakeDetector(lambda shape, i: [((10, 10, 120, 120), 0.9),
                                              ((10, 10, 120, 120), 0.9)])
        face = FakeDetector(lambda shape, i: [((30, 30, 50, 50), 0.8)])
        quadrants, details_json, preview = self.node.locate(
            image_of(200, 200), body, face)
        record = json.loads(details_json)["images"][0]
        self.assertEqual(len(record["faces"]), 2)
        self.assertEqual([f["body_index"] for f in record["faces"]], [0, 1])
        self.assertEqual(record["faces"][0]["bbox"], record["faces"][1]["bbox"])
        self.assertEqual(record["quadrants"], [1])
        self.assertEqual(quadrants, [1])

    def test_batch_union_and_per_image_records(self):
        body = FakeDetector(
            lambda shape, i: ([((5, 5, 40, 40), 0.9)] if i == 0
                              else [((30, 30, 60, 60), 0.9)]))
        face = FakeDetector(lambda shape, i: [((5, 5, 25, 25), 0.8)])
        red = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
        red[..., 0] = 0.9
        blue = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
        blue[..., 2] = 0.9
        images = torch.cat([red, blue], dim=0)
        quadrants, details_json, preview = self.node.locate(images, body, face)
        # Image 0: face global (10,10,30,30) -> top left.
        # Image 1: face global (35,35,60,60) -> bottom right.
        self.assertEqual(quadrants, [1, 3])
        details = json.loads(details_json)
        self.assertEqual(details["quadrants"], [1, 3])
        self.assertEqual([r["image_index"] for r in details["images"]], [0, 1])
        self.assertEqual([r["quadrants"] for r in details["images"]], [[1], [3]])
        self.assertEqual(len(body.calls), 2)
        self.assertEqual(body.calls[0]["shape"], (1, 64, 64, 3))
        self.assertEqual(face.calls[0]["shape"], (1, 35, 35, 3))
        self.assertEqual(face.calls[1]["shape"], (1, 30, 30, 3))
        self.assertEqual(preview.shape, (2, 64, 64, 3))
        self.assertEqual(preview.dtype, images.dtype)
        self.assertEqual(preview.device, images.device)
        self.assertGreaterEqual(preview.min().item(), 0.0)
        self.assertLessEqual(preview.max().item(), 1.0)
        # Batch order preserved: each slot keeps its own color dominance.
        self.assertGreater(preview[0, :, :, 0].mean().item(),
                           preview[0, :, :, 2].mean().item())
        self.assertGreater(preview[1, :, :, 2].mean().item(),
                           preview[1, :, :, 0].mean().item())

    def test_input_not_mutated(self):
        body = FakeDetector(lambda shape, i: [((10, 10, 50, 50), 0.9)])
        face = FakeDetector(lambda shape, i: [((5, 5, 20, 20), 0.8)])
        images = image_of(64, 64)
        clone = images.clone()
        self.node.locate(images, body, face)
        self.assertTrue(torch.equal(images, clone))

    def test_json_numbering_and_structure(self):
        body = FakeDetector(lambda shape, i: [((10, 10, 50, 50), 0.9)])
        face = FakeDetector(lambda shape, i: [((5, 5, 20, 20), 0.8)])
        _, details_json, _ = self.node.locate(image_of(64, 64), body, face)
        details = json.loads(details_json)
        self.assertEqual(set(details), {"quadrants", "images", "numbering"})
        self.assertEqual(details["numbering"],
                         {"1": "top left", "2": "top right",
                          "3": "bottom right", "4": "bottom left"})
        record = details["images"][0]
        self.assertEqual(set(record), {"image_index", "quadrants",
                                       "female_body_boxes", "faces"})
        self.assertEqual(set(record["faces"][0]),
                         {"bbox", "confidence", "body_index", "quadrants"})

    def test_invalid_inputs(self):
        body = FakeDetector(lambda shape, i: [])
        face = FakeDetector(lambda shape, i: [])
        with self.assertRaises(ValueError):
            self.node.locate(torch.zeros((0, 8, 8, 3)), body, face)
        with self.assertRaises(ValueError):
            self.node.locate(torch.zeros((1, 8, 8, 2)), body, face)
        with self.assertRaises(ValueError):
            self.node.locate(torch.zeros((1, 0, 8, 3)), body, face)
        self.assertEqual(body.calls, [])
        self.assertEqual(face.calls, [])


if __name__ == "__main__":
    unittest.main()