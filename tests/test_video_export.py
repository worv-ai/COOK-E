"""The shared renderer's export settings and actual H.264 output contract."""

from pathlib import Path
import tempfile
import unittest

from scripts.run.replay_grid import draw_line, font, output_size, video_settings, video_writer


class VideoExportTest(unittest.TestCase):
    def test_cached_glyphs_match_original_pixels(self):
        import numpy as np
        from PIL import Image, ImageDraw

        for value in ("PERSON · Swiss cheese?", "함께 샌드위치 만들기", "", "   "):
            original = Image.new("RGB", (600, 80), "#eaf6f2")
            cached = original.copy()
            ImageDraw.Draw(original).text((7, 9), value, font=font(24), fill="#192331")
            draw_line(ImageDraw.Draw(cached), value, (7, 9), 24, "#192331")
            np.testing.assert_array_equal(np.asarray(original), np.asarray(cached))

    def test_profiles_and_overrides(self):
        standard, share = video_settings(), video_settings("share")
        self.assertEqual((standard["height"], standard["fps"], standard["crf"]), (1080, 30, 20))
        self.assertEqual(output_size(1920, 1080, share["height"]), (1280, 720))
        self.assertEqual(video_settings("share", crf=25)["crf"], 25)
        self.assertIsNone(video_settings(mode="grid")["fps"])
        for values in ({"fps": 0}, {"height": 721}, {"crf": 52}, {"camera_size": 0}):
            with self.assertRaises(ValueError):
                video_settings(**values)

    def test_writer_encodes_selected_size_rate_and_every_frame(self):
        import cv2
        import numpy as np

        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "video.mp4"
            settings = video_settings("share", height=240)
            with video_writer(out, 640, 480, settings["fps"], video=settings) as stream:
                for i in range(15):
                    stream.write(np.full((480, 640, 3), i * 10, np.uint8).tobytes())
            capture = cv2.VideoCapture(str(out))
            try:
                self.assertEqual(capture.get(cv2.CAP_PROP_FRAME_WIDTH), 320)
                self.assertEqual(capture.get(cv2.CAP_PROP_FRAME_HEIGHT), 240)
                self.assertEqual(capture.get(cv2.CAP_PROP_FPS), 15)
                self.assertEqual(capture.get(cv2.CAP_PROP_FRAME_COUNT), 15)
                self.assertTrue(capture.read()[0])
            finally:
                capture.release()


if __name__ == "__main__":
    unittest.main()
