import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import webbrowser

from model import DATA, download_dataset, train_model, predict

PAGE = Path(__file__).with_name('index.html')


def make_handler(model, stats):
    class Handler(BaseHTTPRequestHandler):
        def send_content(self, status, body, content_type):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, status, data):
            self.send_content(status, json.dumps(data).encode(), 'application/json; charset=utf-8')

        def do_GET(self):
            if self.path == '/':
                self.send_content(200, PAGE.read_bytes(), 'text/html; charset=utf-8')
            elif self.path == '/api/metrics':
                self.send_json(200, stats)
            else:
                self.send_json(404, {'error': 'Not found'})

        def do_POST(self):
            if self.path != '/api/predict':
                self.send_json(404, {'error': 'Not found'})
                return
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 40000:
                    raise ValueError('Invalid request size.')
                data = json.loads(self.rfile.read(size))
                if not isinstance(data, dict) or not isinstance(data.get('message'), str):
                    raise ValueError('Enter a text message.')
                self.send_json(200, predict(model, data['message']))
            except (ValueError, UnicodeError) as exc:
                self.send_json(400, {'error': str(exc)})

    return Handler


def main():
    parser = argparse.ArgumentParser(description='Local SMS spam detection web app')
    parser.add_argument('--port', type=int, default=8501)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    download_dataset(DATA)
    print('Training model...', flush=True)
    model, stats = train_model(DATA)
    print(f"Held-out test accuracy: {stats['accuracy']:.2%}", flush=True)
    with ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(model, stats)) as server:
        url = f'http://127.0.0.1:{args.port}'
        print(f'Open {url} | Ctrl+C to stop', flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print('\nServer stopped.')


if __name__ == '__main__':
    main()
