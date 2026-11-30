import unittest

from app.api import app


class ApiServiceTests(unittest.TestCase):
    def test_health_route_is_registered(self):
        routes = {route.path for route in app.routes}
        self.assertIn("/health", routes)
        self.assertIn("/api/analyze", routes)


if __name__ == "__main__":
    unittest.main()
