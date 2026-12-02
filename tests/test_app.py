import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import HTTPError
from http.server import ThreadingHTTPServer

from model import train_model, predict, load_dataset
from app import make_handler


class SpamAppTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.tmp.name) / 'messages.tsv'
        rows = []
        for day in ('Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday', 'today', 'tomorrow', 'tonight'):
            rows.append(f'ham\tMeet me at college for lunch {day}')
            rows.append(f'spam\tClaim your free cash prize now {day}')
        cls.path.write_text('\n'.join(rows) + '\n' + rows[0], encoding='utf-8')
        cls.model, cls.stats = train_model(cls.path)
        cls.server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(cls.model, cls.stats))
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f'http://127.0.0.1:{cls.server.server_port}'

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()
        cls.tmp.cleanup()

    def test_deduplication_and_metrics(self):
        self.assertEqual(len(load_dataset(self.path)[0]), 20)
        self.assertEqual(self.stats['test'], 4)
        self.assertEqual(sum(map(sum, self.stats['matrix'])), 4)

    def test_predictions(self):
        self.assertEqual(predict(self.model, 'claim free cash prize')['label'], 'spam')
        self.assertEqual(predict(self.model, 'meet me at college for lunch')['label'], 'ham')
        with self.assertRaises(ValueError):
            predict(self.model, '  ')

    def test_page_and_metrics(self):
        with urlopen(self.url) as r:
            self.assertIn(b'SMS Spam Detection', r.read())
        with urlopen(self.url + '/api/metrics') as r:
            self.assertEqual(json.load(r)['total'], 20)

    def test_api(self):
        req = Request(self.url + '/api/predict', data=json.dumps({'message':'claim your free prize'}).encode(), headers={'Content-Type':'application/json'})
        with urlopen(req) as r:
            data = json.load(r)
        self.assertEqual(data['label'], 'spam')
        self.assertTrue(0 <= data['confidence'] <= 1)
        req = Request(self.url + '/api/predict', data=b'{"message":""}', headers={'Content-Type':'application/json'})
        with self.assertRaises(HTTPError) as caught:
            urlopen(req)
        self.assertEqual(caught.exception.code, 400)


if __name__ == '__main__':
    unittest.main()
