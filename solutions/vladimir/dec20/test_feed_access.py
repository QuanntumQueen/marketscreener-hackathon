"""Изоляция локального демо и учётных данных источника."""
import os
import unittest
from unittest.mock import patch, Mock

from ms_feed import FeedAccessError, fetch, URL


class FeedTest(unittest.TestCase):
    @patch('ms_feed.requests.get')
    def test_missing_auth_stays_offline(self, get):
        for value in ('', 'bad', ':a', 'name:'):
            with self.subTest(value=value), patch.dict(os.environ, MS_AUTH=value):
                with self.assertRaises(FeedAccessError):
                    fetch(URL)
        get.assert_not_called()

    @patch.dict(os.environ, MS_AUTH='user:local:fixture')
    @patch('ms_feed.requests.get')
    def test_refused_no_retry(self, get):
        for status in (401,403):
            get.reset_mock()
            get.return_value=Mock(status_code=status)
            with self.assertRaises(FeedAccessError) as err:
                fetch(URL)
            self.assertNotIn('fixture', str(err.exception))
            get.assert_called_once_with(URL,auth=('user','local:fixture'),timeout=8,allow_redirects=False)

    @patch.dict(os.environ, MS_AUTH='user:fixture')
    @patch('ms_feed.requests.get')
    def test_url_scope(self, get):
        with self.assertRaises(ValueError):
            fetch("https://example.org/")
        get.assert_not_called()

    @patch.dict(os.environ, MS_AUTH='user:fixture')
    @patch('ms_feed.requests.get')
    @patch('ms_feed.time.sleep')
    def test_retry_5xx(self, sleep, get):
        get.side_effect=[Mock(status_code=503),Mock(status_code=200,content=b"ok")]
        self.assertEqual(fetch(URL), b"ok")
        sleep.assert_called_once_with(1)
        self.assertEqual(get.call_count,2)
