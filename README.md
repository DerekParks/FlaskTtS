# FlaskTtS
Simple Flask App for running Text-to-speech as a service

Currently supports the following TTS engines:
- [Style2TTS](https://github.com/yl4579/StyleTTS2)
- [Kokoro](https://github.com/hexgrad/kokoro) (82M parameters, multiple voices)
- [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) (0.6B parameters, voice cloning), on the GPU or on the CPU (`qwen3-cpu`)

## AI Disclosure

Parts of this codebase were written with AI assistance (Claude). I use this project daily and review all AI-generated code before merging. I strive to keep the codebase clean, understandable, and something I can fully stand behind.

## API Endpoints

### API Documentation

Once the service is running, you can access the Swagger UI documentation at:
`http://localhost:5001/api/docs`

### Text-to-Speech Operations

- `POST /tts/synthesize` - Create a new TTS job
- `GET /tts/jobs/{job_id}` - Get job status
- `GET /tts/jobs/{job_id}/download` - Download completed audio file
- `DELETE /tts/jobs/{job_id}` - Delete a specific job
- `GET /tts/jobs` - List all jobs
- `DELETE /tts/jobs` - Delete all jobs

### Usage Examples

#### Style2TTS (default)
```bash
curl -X POST http://localhost:5001/tts/synthesize \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello, world!", "model": "style2tts"}'
```

#### Kokoro
```bash
curl -X POST http://localhost:5001/tts/synthesize \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello, world!", "model": "kokoro", "voice": "af_heart"}'
```

#### Kokoro with a second voice for quotes
Quoted speech is read in `quote_voice`; narration, scare quotes and quoted titles stay in `voice`.
```bash
curl -X POST http://localhost:5001/tts/synthesize \
  -H "Content-Type: application/json" \
  -d '{"text": "\"We got it wrong,\" she said.", "model": "kokoro", "voice": "af_heart", "quote_voice": "bm_george"}'
```

#### Qwen3-TTS (voice cloned from Kokoro reference)
```bash
curl -X POST http://localhost:5001/tts/synthesize \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello, world!", "model": "qwen3"}'
```

#### Qwen3-TTS on the CPU
Same cloned voice, no GPU. A job's chunks are generated together in one batch, and decoding runs in separate processes alongside generation. The batched engine comes from [fpga-tts](https://github.com/DerekParks/fpga-tts) (`phase6/CPU_OPT_PRIMER.md` there).
- **Speed:** AVX-512 CPUs run bf16 + int8. Others use fp32 + int8 with AVX2, which is faster with AVX-VNNI.
- **Load time:** the first job loads and compiles the runtime, which takes minutes. After that it stays loaded. Compiled code is cached in `~/.cache/flasktts`, so later restarts are faster if that directory persists.
- **CPU-only host:** `docker compose -f docker-compose.cpu.yaml up -d` (no NVIDIA reservation; mounts `./flasktts-cache` for the compile cache).
- **Measured** (0.6B, ~110 s of audio per job, warm): 16-core Zen 5 with AVX-512, 3.6–7.1x real time; 4 Zen 5 cores limited to AVX2, about 1.4x. An older 4-core AVX2 CPU (Haswell) will be slower.
```bash
curl -X POST http://localhost:5001/tts/synthesize \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello, world!", "model": "qwen3-cpu"}'
```

| env | default | |
|---|---|---|
| `QWEN3_CPU_MODEL` | `Qwen/Qwen3-TTS-12Hz-0.6B-Base` | the 1.7B Base also works (better quality, ~2.5x slower) |
| `QWEN3_CPU_BATCH` | `32` | max chunks generated together |
| `QWEN3_CPU_ENGINE_CPUS` / `QWEN3_CPU_DEC_CPUS` | automatic | e.g. `0-7` / `8-15`. Automatic: one CPU per physical core; with 12 or more cores, half for the engine and half for two decoder workers, otherwise all shared |
| `QWEN3_CPU_DEC_WORKERS` | automatic | decoder processes |
| `QWEN3_CPU_CHUNK_CHARS` | `200` | target chunk length; shorter chunks batch better on the CPU |
| `QWEN3_CPU_KEEP_LOADED` | `true` | `false` unloads after every job |
| `QWEN3_CPU_DEBUG` | off | `1` logs every chunk as it moves engine → decoder → client |

#### Polling for results (Python)
```python
import requests
import time

# Create a new TTS job
response = requests.post('http://localhost:5001/tts/synthesize',
                        json={'text': 'Hello, world!', 'model': 'qwen3'})
job_id = response.json()['job_id']

# Poll for completion
while True:
    status = requests.get(f'http://localhost:5001/tts/jobs/{job_id}')
    if status.json()['status'] == 'COMPLETED':
        break
    time.sleep(1)

# Download the audio file
audio = requests.get(f'http://localhost:5001/tts/jobs/{job_id}/download')
with open('output.mp3', 'wb') as f:
    f.write(audio.content)
```

## Docker installation (recommended)

### Prerequisites
- Docker
- NVIDIA GPU with CUDA support (recommended)
- NVIDIA Container Toolkit installed

### Installation & Setup

1. Get the compose file:
```bash
mkdir FlaskTtS && cd FlaskTtS
wget https://raw.githubusercontent.com/DerekParks/FlaskTtS/refs/heads/main/docker-compose.yaml
```

2. Start the Docker container:
```bash
docker compose up
```

3. The service will be available at `http://localhost:5001`

## Development

To run tests:
```bash
pytest
```

To run the web service locally:
```bash
pip install -r requirements.txt # create a virtual environment first if you want
FLASK_ENV=dev python run.py
```

To run the worker
```bash
huey_consumer.py flasktts.tasks.tasks.huey -w 1
```

### Quote detection

`flasktts/text/quotes.py` splits text into narration and quote segments; Kokoro jobs with a
`quote_voice` use it to read quoted speech in that voice. `split_quotes(text)` returns
segments that concatenate back to the input; quotation marks stay in the narration.
Scare quotes, titles and short terms are not treated as speech. The module docstring
lists the rules. It is standard library only, so its tests run without the model
dependencies:

```bash
uv run --no-project --with pytest python -m pytest tests/text -q --confcutdir tests/text
```

`--confcutdir` skips `tests/conftest.py`, which imports the Flask app. To score the rules
against the gold set in `tests/text/quote_cases.jsonl` (precision/recall/F1, per tag, the
scare-quote false-positive rate, and every failing case), and optionally spot-check
inbox2pod's `.eml` fixtures:

```bash
python -m flasktts.text.quote_eval
python -m flasktts.text.quote_eval --real ~/projects/inbox2pod/tests/fixtures
```

## Configuration

The service can be configured through environment variables:
- `FLASK_ENV`: Set to 'development' for debug mode
- `PORT`: Server port (default: 5001)

## License

All my code is licensed under the MIT license. See the LICENSE file for more information.
Style2TTS is also permissively licensed but depends on `espeak-ng`, which is GPL-licensed.
Qwen3-TTS is Apache 2.0 licensed. Kokoro is Apache 2.0 licensed.

## Roadmap (Todo)

1. Replace `espeak-ng` with [OpenPhonomizer](https://github.com/NeuralVox/OpenPhonemizer)
2. ~~Add support for more TTS engines~~ Added Kokoro and Qwen3-TTS
3. Give up on Huey and rewrite the whole thing with Celery?
4. ~~CI/CD pipeline~~
5. Add more tests
6. SSE and/or websockets for job status updates
7. Some type of UI other than Swagger, possible alpline.js.

See companion project [Hoarder2Pod](https://github.com/DerekParks/HoarderToPod)

## Hints for Building espeak-ng on OSX

```bash
git clone https://github.com/espeak-ng/espeak-ng
cd espeak-ng
brew install gcc@13
CC=gcc-13 CXX=g++-13 ./configure CXXFLAGS="-std=c++11"
make
sudo make install # optional (maybe install to a virtualenv instead)
```
