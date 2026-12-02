import unittest

from brain.engine import BrainEngine
from core.memory import humanize_activity_name
from core.sensors import SystemMonitor
from main import ReactionWorker


class BrowserTitleTests(unittest.TestCase):
    def test_supported_browser_suffixes_are_removed_from_page_titles(self) -> None:
        cases = (
            ("Helium", "helium.exe"),
            ("Brave", "brave.exe"),
            ("Opera", "opera.exe"),
            ("Vivaldi", "vivaldi.exe"),
            ("Arc", "arc.exe"),
            ("Tor Browser", "tor browser.exe"),
            ("Waterfox", "waterfox.exe"),
            ("Floorp", "floorp.exe"),
        )
        for index, (browser, executable) in enumerate(cases):
            with self.subTest(browser=browser):
                separator = " — " if index % 2 else " - "
                state = SystemMonitor._make_window_state(
                    f"Pinterest{separator}{browser}",
                    1,
                    1,
                    executable,
                    False,
                )
                self.assertEqual(state.activity, "pinterest")
                self.assertEqual(state.detail, "Pinterest")
                self.assertEqual(
                    BrainEngine._display_app(
                        {
                            "activity": "browsing",
                            "process_name": executable,
                        }
                    ),
                    browser,
                )

    def test_new_tab_title_is_empty_idle_browsing(self) -> None:
        state = SystemMonitor._make_window_state(
            "New Tab - Helium",
            1,
            1,
            "helium.exe",
            False,
        )
        self.assertEqual(state.activity, "idle_browsing")
        self.assertEqual(state.detail, "")
        self.assertEqual(humanize_activity_name("helium"), "Helium")

    def test_search_engine_suffix_takes_precedence_over_ai_provider_detection(self) -> None:
        for suffix, browser, executable in (
            ("Google Search", "Helium", "helium.exe"),
            ("DuckDuckGo", "Brave", "brave.exe"),
            ("Bing", "Arc", "arc.exe"),
        ):
            with self.subTest(search_engine=suffix):
                state = SystemMonitor._make_window_state(
                    f"chatgpt - {suffix} - {browser}",
                    1,
                    1,
                    executable,
                    False,
                )
                self.assertEqual(state.activity, "web_search")
                self.assertEqual(state.detail, "chatgpt")

    def test_ecommerce_seo_titles_are_replaced_with_brand_or_product(self) -> None:
        flipkart = SystemMonitor._make_window_state(
            "Online Shopping Site for Mobiles, Electronics, Furniture, Grocery - Helium",
            1,
            1,
            "helium.exe",
            False,
        )
        amazon_seo = SystemMonitor._make_window_state(
            "Amazon.com: Online Shopping for Electronics, Apparel, Computers, Books - Chrome",
            1,
            1,
            "chrome.exe",
            False,
        )
        amazon_product = SystemMonitor._make_window_state(
            "Wireless headphones - Amazon.com - Chrome",
            1,
            1,
            "chrome.exe",
            False,
        )
        self.assertEqual((flipkart.activity, flipkart.detail), ("shopping", "Flipkart"))
        self.assertEqual((amazon_seo.activity, amazon_seo.detail), ("shopping", "Amazon"))
        self.assertEqual(amazon_product.detail, "Wireless headphones")

    def test_recap_humanizes_browser_keys_and_truncates_track_at_safe_boundary(self) -> None:
        reaction = BrainEngine(seed=2).daily_recap_reaction(
            {
                "category_seconds": {},
                "top_apps": [{"app": "zen_browser"}],
                "top_songs": [
                    {
                        "song": "A Very Long Track Name With Many Words (Live Version Recorded at the Festival)"
                    }
                ],
            }
        )
        combined = (
            f'{reaction["message"]} | '
            f'{ReactionWorker._format_recap_stats({"hunger": 12, "energy": 34, "happiness": 56})}'
        )
        self.assertIn("Zen Browser", reaction["message"])
        self.assertNotIn("zen_browser", reaction["message"])
        self.assertIn("...", reaction["message"])
        self.assertNotIn("(Live", reaction["message"])
        self.assertIn("...” | Hunger 12%", combined)
        self.assertEqual(humanize_activity_name("web_search"), "web searching")


if __name__ == "__main__":
    unittest.main()
